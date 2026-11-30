"""One MoorDyn-C for a whole farm: the shared mooring of several rigid platforms (OF-0011 F4a; FAWE.Farm's farm-level
MoorDyn; opt-in, used by nothing by default).

The input is a farm-level MoorDyn file in the format FAST.Farm reads (``Mod_SharedMooring = 3``): points attached to
``TurbineN`` are fixed to platform N, their coordinates relative to that platform's reference point in its own axes.
For MoorDyn-C (which has no ``TurbineN``) those points become ``Coupled`` points; our coupling layer places them at
``p_N + R_N^T b`` for platform N at pose (p_N, R_N), R_N the DCM from the global axes to the platform's, and moves them
along a straight line inside each coupling step (MoorDyn-C moves coupled points with constant velocity in a step), as
``moordyn_mooring.MoorDynCPlatform`` does for one platform. Gravity, water density and depth are given as FAST.Farm
gives them to its farm-level MoorDyn-F (``FAST_Farm_Subs.f90``: g 9.81, rho 1025, the file's depth); the output
channels are dropped, the tensions are read through MoorDyn-C's interface (line end nodes' net forces, as MoorDyn-F's
FairTen / AnchTen).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .moordyn_mooring import _next_section, _section

_TURBINE = re.compile(r"^turbine(\d+)$", re.I)


def farm_moordyn_for_c(text, *, g=9.81, rho=1025.0, depth=None, ic_dynamic=None):
    """``(text with TurbineN points as Coupled, {platform: [(point id, b)]}, [(line id, a, b)], depth)``.

    The coupled points keep their file coordinates (their positions are given at ``init``); ``depth`` None keeps the
    file's ``WtrDpth`` (FAST.Farm requires it in a farm-level file)."""
    lines = text.splitlines()
    p = _section(lines, "POINTS", "CONNECTION", "NODE")
    attached = {}
    for k in range(p + 3, _next_section(lines, p)):
        f = lines[k].split()
        if len(f) >= 5:
            m = _TURBINE.match(f[1])
            if m:
                attached.setdefault(int(m.group(1)), []).append((int(f[0]), np.array([float(f[2]), float(f[3]), float(f[4])])))
                lines[k] = lines[k].replace(f[1], "Coupled", 1)
    s = _section(lines, "LINES")
    line_rows = []
    for row in lines[s + 3:_next_section(lines, s)]:
        f = row.split()
        if len(f) >= 4 and f[0].lstrip("-").isdigit():
            line_rows.append((int(f[0]), int(f[2]), int(f[3])))
    o = _section(lines, "OPTIONS")
    end_o = _next_section(lines, o)
    file_depth = None
    keep = []
    for r in lines[o + 1:end_o]:
        f = r.split()
        if len(f) >= 2 and f[1].lower() == "wtrdpth":
            file_depth = float(f[0])
            continue
        if len(f) >= 2 and f[1].lower() in ("g", "gravity", "rho", "wtrdnsty", "icgendynamic", "gendynamicic"):
            continue
        keep.append(r)
    depth = file_depth if depth is None else float(depth)
    if depth is None:
        raise ValueError("a farm-level MoorDyn file must give WtrDpth")
    opts = [f"{float(g)!r} g", f"{float(rho)!r} rho", f"{float(depth)!r} WtrDpth"]
    if ic_dynamic is not None:
        opts.append(f"{int(bool(ic_dynamic))} ICgenDynamic")
    out = _section(lines, "OUTPUT")
    new = lines[:o + 1] + keep + opts + lines[end_o:out] + ["-" * 79]
    return "\n".join(new) + "\n", attached, line_rows, depth


class MoorDynCFarm:
    """``init(poses)``, ``step(t, dt, poses)``, ``loads(n)``, ``line_end_tensions()``, ``close()``; ``poses`` a mapping
    platform number -> (p, R).

    The initial condition is MoorDyn-C's dynamic relaxation with the file's dtIC, TmaxIC, CdScaleIC, threshIC
    (``ic_dynamic=True``, the default here; FAST.Farm's MoorDyn-F does the same). MoorDyn-C's stationary solve, the
    single-platform default (``moordyn_mooring``, revision 6 addendum 30), did not converge on r-test's ``MD_Shared``:
    its two free clump weights stayed where the file puts them (addendum 47)."""

    def __init__(self, input_file, work_dir, *, g=9.81, rho=1025.0, depth=None, ic_dynamic=True, verbosity=None):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.text, self.attached, self.line_rows, self.depth = farm_moordyn_for_c(
            Path(input_file).read_text(), g=g, rho=rho, depth=depth, ic_dynamic=ic_dynamic)
        # MoorDyn-C orders the coupled degrees of freedom by point id
        self.order = sorted((pid, n, b) for n, pts in self.attached.items() for pid, b in pts)
        self.verbosity = verbosity
        self.system = None
        self.x = None
        self.forces = None

    def positions(self, poses):
        return np.array([np.asarray(poses[n][0], float) + np.asarray(poses[n][1], float).T @ b for _, n, b in self.order])

    def init(self, poses):
        import moordyn
        x = self.positions(poses)
        md = self.work_dir / "farm_moordyn_c.dat"
        md.write_text(self.text)
        cwd = os.getcwd()
        os.chdir(self.work_dir)
        try:
            from .openfast_libs import library_file_name   # OF-0018 W3-a: str(md) when the path is plain ASCII
            self.system = moordyn.Create(str(md) if str(md).isascii() else library_file_name(md, self.work_dir))
            moordyn.SetVerbosity(self.system, moordyn.LEVEL_WRN if self.verbosity is None else self.verbosity)
            moordyn.Init(self.system, list(x.ravel()), [0.0] * x.size)
            self.lines = {k: moordyn.GetLine(self.system, k) for k, _, _ in self.line_rows}
            self.points = [moordyn.GetPoint(self.system, pid) for pid, _, _ in self.order]
            self.forces = np.array([moordyn.GetPointForce(pt) for pt in self.points], float)
        finally:
            os.chdir(cwd)
        self.x = x
        return self.forces

    def step(self, t, dt, poses):
        import moordyn
        x1 = self.positions(poses)
        v = (x1 - self.x) / dt
        f = moordyn.Step(self.system, list(self.x.ravel()), list(v.ravel()), t, dt)
        self.forces = np.array(f, float).reshape(-1, 3)
        self.x = x1
        return self.forces

    def loads(self, n, p):
        """Total force and moment about the point ``p`` on platform ``n`` from its coupled points."""
        rows = [i for i, (_, m, _) in enumerate(self.order) if m == n]
        r = self.x[rows] - np.asarray(p, float)[None, :]
        return self.forces[rows].sum(axis=0), np.cross(r, self.forces[rows]).sum(axis=0)

    def line_end_tensions(self):
        """{line id: (|Fnet| at node 0 (end A), |Fnet| at node N (end B))} - MoorDyn-F's AnchTen, FairTen."""
        import moordyn
        out = {}
        for k, line in self.lines.items():
            n = moordyn.GetLineN(line)
            out[k] = (float(np.linalg.norm(moordyn.GetLineNodeForce(line, 0))),
                      float(np.linalg.norm(moordyn.GetLineNodeForce(line, n))))
        return out

    def point_positions(self, ids):
        import moordyn
        return {i: np.array(moordyn.GetPointPos(moordyn.GetPoint(self.system, i)), float) for i in ids}

    def close(self):
        import moordyn
        if self.system is not None:
            moordyn.Close(self.system)
            self.system = None
