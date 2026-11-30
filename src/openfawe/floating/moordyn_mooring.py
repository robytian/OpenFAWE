"""MoorDyn-C (the pip package ``moordyn``) as the mooring of a rigid floating body (OF-0011 F1c).

The fairleads are coupled points of MoorDyn. Their positions follow the body: for a body pose (platform reference
point ``p`` and DCM ``R`` global-to-body, OpenFAST's inertial frame, z up, origin at the still-water level) fairlead k
is at ``p + R^T b_k`` with ``b_k`` fixed in the body axes. Over a coupling step [t, t + dt] the fairleads move along
the straight line from their positions at t to those at t + dt (MoorDyn-C moves coupled points with constant velocity
inside a step); the loads returned are those at the end of the step.

The coupling with the body is explicit and staggered (revision 4 addendum 15): the body is advanced over [t, t + dt]
with the mooring loads of time t held constant; MoorDyn is then advanced over the same step with the fairlead path
from the two body poses. The lag is one step (0.01 s), against mooring periods of tens to hundreds of seconds.
"""
import os
from pathlib import Path

import numpy as np

from . import kitefast_mooring as KM


class MoorDynMooring:
    """``body_points``: (3, 3) array, the fairleads in the body axes relative to the reference point, in the order of
    ``kitefast_mooring.FAIRLEADS``; ``work_dir``: where the input file and MoorDyn-C's own output go."""

    def __init__(self, body_points, work_dir, input_lines=KM.moordyn_v2_lines, verbosity=None):
        self.b = np.array(body_points, float)
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.input_lines = input_lines
        self.verbosity = verbosity
        self.system = None
        self.forces = None                       # (3, 3) global forces on the fairleads at the current time
        self.x = None

    def fairleads(self, p, R):
        return np.asarray(p, float)[None, :] + (np.asarray(R, float).T @ self.b.T).T

    def init(self, p, R):
        import moordyn
        x = self.fairleads(p, R)
        md = self.work_dir / "mooring.dat"
        md.write_text("\n".join(self.input_lines(fairleads={k: x[i] for i, k in enumerate(KM.FAIRLEADS)})) + "\n")
        cwd = os.getcwd()
        os.chdir(self.work_dir)
        try:
            from .openfast_libs import library_file_name   # OF-0018 W3-a: str(md) when the path is plain ASCII
            self.system = moordyn.Create(str(md) if str(md).isascii() else library_file_name(md, self.work_dir))
            moordyn.SetVerbosity(self.system, moordyn.LEVEL_WRN if self.verbosity is None else self.verbosity)
            moordyn.Init(self.system, list(x.ravel()), [0.0] * x.size)
            self.lines = [moordyn.GetLine(self.system, k) for k in range(1, 7)]
            self.points = [moordyn.GetPoint(self.system, k) for k in KM.FAIRLEADS]
            self.forces = np.array([moordyn.GetPointForce(pt) for pt in self.points], float)
        finally:
            os.chdir(cwd)
        self.x = x
        return self.forces

    def step(self, t, dt, p1, R1):
        """Advance from t to t + dt; the fairleads go from their current positions to those of the pose (p1, R1)."""
        import moordyn
        x1 = self.fairleads(p1, R1)
        v = (x1 - self.x) / dt
        f = moordyn.Step(self.system, list(self.x.ravel()), list(v.ravel()), t, dt)
        self.forces = np.array(f, float).reshape(3, 3)
        self.x = x1
        return self.forces

    def loads(self, p):
        """Total force and moment about the point p, global frame, from the current fairlead forces."""
        r = self.x - np.asarray(p, float)[None, :]
        return self.forces.sum(axis=0), np.cross(r, self.forces).sum(axis=0)

    def line_end_tensions(self):
        import moordyn
        fair = [float(np.linalg.norm(moordyn.GetLineNodeForce(l, moordyn.GetLineN(l)))) for l in self.lines]
        anch = [float(np.linalg.norm(moordyn.GetLineNodeForce(l, 0))) for l in self.lines]
        return fair, anch

    def close(self):
        import moordyn
        if self.system is not None:
            moordyn.Close(self.system)
            self.system = None


_COUPLED = ("VESSEL", "VES", "COUPLED", "CPLD")


def _section(lines, *names):
    """Index of the dashed header line of the first section whose name is one of ``names`` (upper case)."""
    for i, line in enumerate(lines):
        if line.lstrip().startswith("--") and any(n in line.upper() for n in names):
            return i
    raise ValueError(f"no {names[0]} section in the MoorDyn file")


def _next_section(lines, start):
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith("--"):
            return i
    return len(lines)


def openfast_moordyn_for_c(text, g, rho, depth, ic_dynamic=None):
    """An OpenFAST-format (v2) MoorDyn file made ready for MoorDyn-C, and its coupled points.

    Returns (text, coupled, lines): ``coupled`` the (id, body coordinates) of the vessel points in the order of the file
    (their positions at zero displacement of the platform reference point, which is at the file's origin); ``lines`` the
    (id, attach_a, attach_b) of the lines. Changes, nothing else: the gravity, water density and depth, which OpenFAST
    passes to MoorDyn-F from its own inputs, are added to the options (``g``, ``rho``, ``WtrDpth``; a value already in
    the file is replaced); the output channels are dropped - MoorDyn-F's channel names are not all MoorDyn-C's, and the
    tensions are read through MoorDyn-C's interface.

    ``ic_dynamic``: None keeps MoorDyn-C's default initial condition, a stationary solve for the static equilibrium
    (False asks for it explicitly); True MoorDyn-C's dynamic relaxation with the file's dtIC, TmaxIC, CdScaleIC and
    threshIC. Addendum 30: MoorDyn-F's dynamic relaxation leaves the OC3 lines about 0.3 % of the fairlead tension
    short of rest, settling over the first 200 s, where the stationary solve starts at rest; MoorDyn-C's own dynamic
    relaxation is not MoorDyn-F's (on the small test mooring it leaves 2-3 % oscillations that MoorDyn-F's does not)."""
    lines = text.splitlines()
    p = _section(lines, "POINTS", "CONNECTION", "NODE")
    coupled = []
    for row in lines[p + 3:_next_section(lines, p)]:
        f = row.split()
        if len(f) >= 5 and f[1].upper() in _COUPLED:
            coupled.append((int(f[0]), np.array([float(f[2]), float(f[3]), float(f[4])])))
    s = _section(lines, "LINES")
    line_rows = []
    for row in lines[s + 3:_next_section(lines, s)]:
        f = row.split()
        if len(f) >= 4:
            line_rows.append((int(f[0]), int(f[2]), int(f[3])))
    o = _section(lines, "OPTIONS")
    end_o = _next_section(lines, o)
    keep = [r for r in lines[o + 1:end_o]
            if not (len(r.split()) >= 2 and r.split()[1].lower() in ("g", "gravity", "rho", "wtrdnsty", "wtrdpth",
                                                                     "icgendynamic", "gendynamicic"))]
    opts = [f"{float(g)!r} g", f"{float(rho)!r} rho", f"{float(depth)!r} WtrDpth"]
    if ic_dynamic is not None:
        opts.append(f"{int(bool(ic_dynamic))} ICgenDynamic")
    out = _section(lines, "OUTPUT")
    new = lines[:o + 1] + keep + opts + lines[end_o:out] + ["-" * 79]       # no OUTPUTS section (nor its END)
    return "\n".join(new) + "\n", coupled, line_rows


class MoorDynCPlatform:
    """MoorDyn-C (the pip package ``moordyn``) as the mooring of one rigid platform described by an OpenFAST-format
    MoorDyn file (OF-0011 revision 6 addendum 30: our default mooring code for our own coupling; MoorDyn-F stays the
    reference against OpenFAST and FAST.Farm).

    The interface and the coupling are those of ``moordyn_f.MoorDynFMooring``: ``init(p, R)``, ``step(t, dt, p1, R1)``,
    ``loads(p)``, ``line_end_tensions()``, ``close()``; explicit and staggered, the fairleads moving along the straight
    line between the poses at t and t + dt (MoorDyn-C moves coupled points with constant velocity inside a step, as
    ``MoorDynMooring``). The vessel points of the file are MoorDyn-C coupled points at p + R^T b_k, b_k their file
    coordinates (the platform reference point at the file's origin at zero displacement, as for MoorDyn-F).

    Line end tensions are the norms of the end nodes' net forces, node N (end B) and node 0 (end A), as MoorDyn-F's
    FairTen / AnchTen (``Line_GetNodeTen``, MoorDyn_IO.f90) - not MoorDyn-C's ``GetLineFairTen``, which is the end
    segment's tension alone."""

    def __init__(self, input_file, work_dir, dt=None, g=9.80665, rho=1025.0, depth=320.0, verbosity=None,
                 ic_dynamic=None):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.text, coupled, self.line_rows = openfast_moordyn_for_c(Path(input_file).read_text(), g, rho, depth,
                                                                    ic_dynamic)
        self.ids = [k for k, _ in coupled]
        self.b = np.array([b for _, b in coupled], float)
        self.verbosity = verbosity
        self.system = None
        self.forces = None
        self.x = None

    def fairleads(self, p, R):
        return np.asarray(p, float)[None, :] + (np.asarray(R, float).T @ self.b.T).T

    def init(self, p, R):
        import moordyn
        x = self.fairleads(p, R)
        md = self.work_dir / "moordyn_c.dat"
        md.write_text(self.text)
        cwd = os.getcwd()
        os.chdir(self.work_dir)
        try:
            from .openfast_libs import library_file_name   # OF-0018 W3-a: str(md) when the path is plain ASCII
            self.system = moordyn.Create(str(md) if str(md).isascii() else library_file_name(md, self.work_dir))
            moordyn.SetVerbosity(self.system, moordyn.LEVEL_WRN if self.verbosity is None else self.verbosity)
            moordyn.Init(self.system, list(x.ravel()), [0.0] * x.size)
            self.lines = [moordyn.GetLine(self.system, k) for k, _, _ in self.line_rows]
            self.points = [moordyn.GetPoint(self.system, k) for k in self.ids]
            self.forces = np.array([moordyn.GetPointForce(pt) for pt in self.points], float)
        finally:
            os.chdir(cwd)
        self.x = x
        return self.loads(p)

    def step(self, t, dt, p1, R1):
        import moordyn
        x1 = self.fairleads(p1, R1)
        v = (x1 - self.x) / dt
        f = moordyn.Step(self.system, list(self.x.ravel()), list(v.ravel()), t, dt)
        self.forces = np.array(f, float).reshape(-1, 3)
        self.x = x1
        return self.loads(p1)

    def loads(self, p):
        """Total force and moment about the point p, global frame, from the current coupled-point forces."""
        r = self.x - np.asarray(p, float)[None, :]
        return self.forces.sum(axis=0), np.cross(r, self.forces).sum(axis=0)

    def line_end_tensions(self):
        import moordyn
        fair = [float(np.linalg.norm(moordyn.GetLineNodeForce(l, moordyn.GetLineN(l)))) for l in self.lines]
        anch = [float(np.linalg.norm(moordyn.GetLineNodeForce(l, 0))) for l in self.lines]
        return fair, anch

    def close(self):
        import moordyn
        if self.system is not None:
            moordyn.Close(self.system)
            self.system = None
