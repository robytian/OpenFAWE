"""OF-0011 revision 6 section 6.3 and addendum 16, O-2: OpenFAST itself (platform 6 DOFs only, the turbine rigid, no
aerodynamics, no control; HydroDyn + SeaState; MoorDyn) against our rigid platform (``platform_body.RigidPlatform``)
with the same HydroDyn, SeaState and MoorDyn files through our wrappers - r-test's OC3 Hywind spar.

  o2.py mass   RTEST_OPENFAST_DIR WORK_DIR                 (OpenFAST linearization -> the rigid body's mass matrix)
  o2.py of     RTEST_OPENFAST_DIR WORK_DIR CASE            (OpenFAST)
  o2.py ours   RTEST_OPENFAST_DIR WORK_DIR CASE [MODE]     (ours; one HydroDyn and one MoorDyn per process;
                                                             MODE step (judged, addendum 17) or stage)
  o2.py judge  WORK_DIR OUT_DIR

RTEST_OPENFAST_DIR: r-test ``glue-codes/openfast`` (``5MW_OC3Spar_DLL_WTurb_WavesIrr`` and ``5MW_Baseline``).

Model (addendum 16, written before any O-2 run):
* OpenFAST: the r-test files; .fst: CompInflow, CompAero, CompServo 0, CompMooring 3 (MoorDyn, r-test's OC3 MoorDyn
  file), text output ES15.7E2 every step; ElastoDyn: every DOF off except the platform's six, RotSpeed 0 (no
  gyroscopic rotor), the case's initial platform displacement; SeaState: WaveMod 0 (decay) or 1 (regular waves).
* the rigid body's mass properties are OpenFAST's own: ElastoDyn's linearization at t = 0 (platform DOFs only,
  LinInputs = 2, LinOutMod) gives d(qdd)/d(platform force, moment) = M^-1 at the PRP; mass, centre of mass and inertia
  follow from M = [[m I, -m [r]x], [m [r]x, I_O]].
* ElastoDyn's platform orientation is ``SmllRotTrans(roll, pitch, yaw)`` of its DOFs (NWTC_Num.f90, ``SmllRotTransD``,
  Apache-2.0): cos(phi) = 1 - |theta|^2/2, i.e. the rotation by phi = 2 asin(|theta|/2) about theta's direction.
  Our initial pose is that matrix; OpenFAST's outputs are turned into it and both compared as ZYX Euler angles.
* ours: RK4 at the .fst's DT; HydroDyn (``hydrodyn_files``, reference pose at the origin as OpenFAST's) evaluated at
  every stage with its added mass on the left-hand side - the matrix taken at the step's start and held over the
  stages (``RigidPlatform(added_mass="step")``, addendum 17; "stage" takes it at every stage, reported for the pitch
  decay) - and its states advanced after each step with the end-of-step inputs; MoorDyn-F (``moordyn_f``, double-precision interface) initialised at the initial pose, its loads held over
  the step (staggered coupling) and stepped after it.

Cases: free decay from surge 10 m, heave 2 m, pitch 2 deg, yaw 2 deg (ElastoDyn DOF values); fixed-start regular waves
(H = 2 m, heading 0) of periods 10, 15, 20, 25, 30 s.
Judged (revision 6 section 6.3): decay - the mean of the first three periods (upward crossings of the excited DOF
through its mean over the last third of OpenFAST's run, the same centre for both) |dT/T| <= 0.5 %, the largest
difference of the excited DOF from release to three of OpenFAST's periods <= 2 % of the initial offset; waves - surge, heave and pitch RAOs (first harmonic over the whole periods of the last 600 s, per metre of
wave amplitude) |RAO_ours / RAO_OF - 1| <= 2 % where RAO_OF >= 10 % of its largest over the five periods; fairlead
tensions max |dT| <= 2 % of max T over each run. Past a bound: both codes again at DT / 2, reported.
"""
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from openfawe.floating import openfast_text as OT  # noqa: E402
from openfawe.floating.coupled_buoy import euler_zyx_from_dcm  # noqa: E402

OPENFAST = str(REPO.parent/"build-openfast-v5/glue-codes/openfast/openfast")   # the development machine's build
CASE_DIR = "5MW_OC3Spar_DLL_WTurb_WavesIrr"
FST, ED = "5MW_OC3Spar_DLL_WTurb_WavesIrr.fst", "NRELOffshrBsline5MW_OC3Hywind_ElastoDyn.dat"
HD, SS, MD = "NRELOffshrBsline5MW_OC3Hywind_HydroDyn.dat", "SeaState.dat", "NRELOffshrBsline5MW_OC3Hywind_MoorDyn.dat"
DOFS = ("PtfmSgDOF", "PtfmSwDOF", "PtfmHvDOF", "PtfmRDOF", "PtfmPDOF", "PtfmYDOF")
OTHER_DOFS = ("FlapDOF1", "FlapDOF2", "EdgeDOF", "DrTrDOF", "GenDOF", "YawDOF", "TwFADOF1", "TwFADOF2", "TwSSDOF1",
              "TwSSDOF2")
MOTION = ("PtfmSurge", "PtfmSway", "PtfmHeave", "PtfmRoll", "PtfmPitch", "PtfmYaw")
FAIR = ("FAIRTEN1", "FAIRTEN2", "FAIRTEN3")
CASES = {"decay-surge": dict(kind="decay", dof=0, value=10.0, tmax=600.0),
         "decay-heave": dict(kind="decay", dof=2, value=2.0, tmax=300.0),
         "decay-pitch": dict(kind="decay", dof=4, value=2.0, tmax=300.0),
         "decay-yaw": dict(kind="decay", dof=5, value=2.0, tmax=120.0)}
for _T in (10, 15, 20, 25, 30):
    CASES[f"waves-T{_T}"] = dict(kind="waves", period=float(_T), height=2.0, tmax=1200.0)
B_PERIOD, B_MOTION, B_RAO, B_TENSION = 0.005, 0.02, 0.02, 0.02


# ------------------------------------------------------------------------------------------------ geometry helpers
def smll_rot_trans(t1, t2, t3):
    """OpenFAST's ``SmllRotTransD`` (NWTC_Num.f90): the matrix from the global axes to the rotated ones."""
    h1, h2, h3 = 0.5 * t1, 0.5 * t2, 0.5 * t3
    w = math.sqrt(1.0 - h1 * h1 - h2 * h2 - h3 * h3)
    return np.array([[1.0 - (t2 * t2 + t3 * t3) * 0.5, t1 * h2 + t3 * w, t1 * h3 - t2 * w],
                     [t1 * h2 - t3 * w, 1.0 - (t1 * t1 + t3 * t3) * 0.5, t2 * h3 + t1 * w],
                     [t1 * h3 + t2 * w, t2 * h3 - t1 * w, 1.0 - (t1 * t1 + t2 * t2) * 0.5]])


def openfast_angles(roll, pitch, yaw):
    """ZYX Euler angles (rad) of ElastoDyn's platform orientation for DOF values in rad."""
    return euler_zyx_from_dcm(smll_rot_trans(roll, pitch, yaw))


# ------------------------------------------------------------------------------------------------ files
def copy_model(src, dst):
    """r-test's OC3 case and the blade file, at the same relative places."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    (dst / CASE_DIR).mkdir(parents=True)
    (dst / "5MW_Baseline").mkdir()
    for f in (src / CASE_DIR).iterdir():
        if f.suffix in (".dat", ".fst"):
            shutil.copy(f, dst / CASE_DIR / f.name)
    shutil.copy(src / "5MW_Baseline" / "NRELOffshrBsline5MW_Blade.dat", dst / "5MW_Baseline")
    shutil.copytree(src / "5MW_Baseline" / "HydroData", dst / "5MW_Baseline" / "HydroData")
    return dst / CASE_DIR


def write_model(case_dir, case, dt, linearize=False):
    ed = OT.OpenFASTText.read(case_dir / ED)
    for k in OTHER_DOFS:
        ed.set_scalar(k, "False")
    for k in DOFS:
        ed.set_scalar(k, "True")
    ed.set_scalar("RotSpeed", "0")
    for k in MOTION:
        ed.set_scalar(k, "0")
    if case is not None and case["kind"] == "decay":
        ed.set_scalar(MOTION[case["dof"]], repr(case["value"]))
    ed.write(case_dir / "o2_ElastoDyn.dat")
    f = OT.OpenFASTText.read(case_dir / FST)
    edits = dict(CompInflow="0", CompAero="0", CompServo="0", EDFile='"o2_ElastoDyn.dat"', DT=repr(dt),
                 DT_Out=repr(dt), OutFileFmt="1", OutFmt='"ES15.7E2"')
    if linearize:
        edits.update(CompSeaSt="0", CompHydro="0", CompMooring="0", TMax=repr(2 * dt), Linearize="True",
                     NLinTimes="1", LinInputs="2", LinOutMod="True")
    else:
        edits.update(CompMooring="3", MooringFile=f'"{MD}"', TMax=repr(case["tmax"]))
    for k, v in edits.items():
        f.set_scalar(k, v)
    text = f.text()
    if linearize:
        text = "\n".join("          0    LinTimes        - linearize at t = 0 (O-2)" if l.split()[-1:] != [] and
                         "LinTimes" in l.split()[:3] and l.split()[0].rstrip(",").replace(".", "").isdigit()
                         else l for l in text.splitlines()) + "\n"
    (case_dir / "o2.fst").write_text(text)
    ss = OT.OpenFASTText.read(case_dir / SS)
    if case is not None and case["kind"] == "waves":
        ss.set_scalar("WaveMod", "1")
        ss.set_scalar("WaveHs", repr(case["height"]))
        ss.set_scalar("WaveTp", repr(case["period"]))
        ss.set_scalar("WaveDir", "0")
    else:
        ss.set_scalar("WaveMod", "0")
    ss.write(case_dir / SS)                                    # the .fst and HydroDyn name SeaState.dat


def fst_dt(case_dir):
    return OT.OpenFASTText.read(case_dir / FST).number("DT")


# ------------------------------------------------------------------------------------------------ mass
def mass(src, work):
    work = Path(work)
    case_dir = copy_model(src, work / "mass")
    write_model(case_dir, None, fst_dt(case_dir), linearize=True)
    done = subprocess.run([OPENFAST, "o2.fst"], cwd=case_dir, capture_output=True, text=True)
    (case_dir / "openfast.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        raise RuntimeError("linearization run failed")
    lines = (case_dir / "o2.1.ED.lin").read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("Order of inputs"))
    cols = {}
    for l in lines[k + 3:]:
        if not l.strip():
            break
        parts = l.split()
        cols[" ".join(parts[4:])] = int(parts[0]) - 1
    names = [f"Platform {a} {q}, node 1, {u}" for q, u in (("force", "N"), ("moment", "Nm")) for a in "XYZ"]
    idx = [cols[n] for n in names]
    b = next(i for i, l in enumerate(lines) if l.startswith("B:"))
    nx = int(lines[b].split()[1])
    B = np.array([[float(v) for v in lines[b + 1 + r].split()] for r in range(nx)])
    M = np.linalg.inv(B[nx // 2:nx, idx])
    M = 0.5 * (M + M.T)
    m = M[0, 0]
    S = M[3:6, 0:3] / m
    r = np.array([S[2, 1], S[0, 2], S[1, 0]])
    I_O = M[3:6, 3:6]
    I_cm = I_O - m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    summary = (case_dir / "o2.ED.sum").read_text()
    total = float(next(l for l in summary.splitlines() if "Mass Incl. Platform" in l).split()[-1])
    out = dict(M=M.tolist(), mass=m, cm=r.tolist(), inertia_cm=I_cm.tolist(), ed_sum_total_mass=total,
               mass_check=abs(m - total) / total)
    (work / "mass.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(mass=m, ed_sum=total, cm=r.tolist())))


# ------------------------------------------------------------------------------------------------ OpenFAST
def run_openfast(src, work, name):
    case = CASES[name]
    case_dir = copy_model(src, Path(work) / name / "openfast")
    write_model(case_dir, case, fst_dt(case_dir))
    tick = time.time()
    done = subprocess.run([OPENFAST, "o2.fst"], cwd=case_dir, capture_output=True, text=True)
    (case_dir / "openfast.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        raise RuntimeError(f"{name}: openfast returned {done.returncode}")
    print(json.dumps(dict(case=name, seconds=time.time() - tick)))


def read_openfast(path):
    lines = Path(path).read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if l.split()[:1] == ["Time"])
    names = [n.upper() for n in lines[k].split()]
    data = np.array([[float(v) for v in l.split()] for l in lines[k + 2:] if l.strip()])
    return names, data


# ------------------------------------------------------------------------------------------------ ours
def run_ours(src, work, name, mode="step"):
    from openfawe.floating import hydrodyn_files as HF
    from openfawe.floating import moordyn_f as MF
    from openfawe.floating.platform_body import RigidPlatform
    case = CASES[name]
    work = Path(work)
    sub, npy = ("ours", "ours.npy") if mode == "stage" else (f"ours-{mode}", f"ours-{mode}.npy")
    case_dir = copy_model(src, work / name / sub)
    dt = fst_dt(case_dir)
    write_model(case_dir, case, dt)                            # the same SeaState file as OpenFAST's run
    env = HF.read_fst_environment(case_dir / FST)
    mp = json.loads((work / "mass.json").read_text())
    hd = HF.HydroDynFiles(str(case_dir / SS), str(case_dir / HD), prp=(0.0,) * 6, dt=dt, t_max=case["tmax"],
                          gravity=env["gravity"], rho=env["rho"], depth=env["depth"], msl2swl=env["msl2swl"],
                          out_root=str(case_dir / "ours_hd"))
    moor = MF.MoorDynFMooring(str(case_dir / MD), str(case_dir / "md"), dt, g=env["gravity"], rho=env["rho"],
                              depth=env["depth"])
    plat = RigidPlatform(mass=mp["mass"], inertia_cm=np.array(mp["inertia_cm"]), cm=np.array(mp["cm"]),
                         g=env["gravity"], hydro=hd, added_mass=mode)
    plat.external = [lambda t, p, R, v, w: moor.loads(p)]
    q0 = np.zeros(6)
    if case["kind"] == "decay":
        q0[case["dof"]] = case["value"] if case["dof"] < 3 else math.radians(case["value"])
    p0, R0 = q0[0:3], smll_rot_trans(*q0[3:6])
    x = RigidPlatform.state(p0, R0)
    moor.init(p0, R0)
    n = int(round(case["tmax"] / dt))
    rows = []
    tick = time.time()
    for k in range(n + 1):
        t = k * dt
        p, R, v, w = RigidPlatform.pose(x)
        fair, _ = moor.line_end_tensions()
        rows.append([t, *p, *euler_zyx_from_dcm(R), *v, *w, *fair])
        if k == n:
            break
        x1 = plat.rk4(t, x, dt)
        d1 = plat.derivative(t + dt, x1)                        # accelerations at the step end, for HydroDyn's update
        pos1, vel1 = plat.openfast_motion(x1)
        acc1 = np.concatenate([d1[7:10], d1[10:13]])
        hd.update(t, t + dt, list(pos1), list(vel1), list(acc1))
        p1, R1, v1, w1 = RigidPlatform.pose(x1)
        moor.step(t, dt, p1, R1)
        x = x1
    hd.end()
    moor.close()
    np.save(work / name / npy, np.array(rows))
    print(json.dumps(dict(case=name, mode=mode, seconds=time.time() - tick, steps=n)))


# ------------------------------------------------------------------------------------------------ judge
def crossings(t, y, centre):
    """Times of upward crossings of y through centre (linear interpolation)."""
    z = y - centre
    return np.array([t[i] - z[i] * (t[i + 1] - t[i]) / (z[i + 1] - z[i]) for i in range(len(z) - 1)
                     if z[i] < 0.0 <= z[i + 1]])


def harmonic(t, y, period, window=600.0):
    w = 2.0 * math.pi / period
    n = int(math.floor(window / period + 1e-9))
    keep = t >= t[-1] - n * period - 1e-9
    X = np.column_stack([np.ones(keep.sum()), np.cos(w * t[keep]), np.sin(w * t[keep])])
    c = np.linalg.lstsq(X, y[keep], rcond=None)[0]
    return float(math.hypot(c[1], c[2]))


def series(work, name):
    names, data = read_openfast(Path(work) / name / "openfast" / CASE_DIR / "o2.out")
    t = data[:, 0]
    q = np.column_stack([data[:, names.index(m.upper())] for m in MOTION])
    q[:, 3:6] = np.radians(q[:, 3:6])
    ang = np.array([openfast_angles(*row) for row in q[:, 3:6]])
    of = dict(t=t, x=np.column_stack([q[:, 0:3], ang]), fair=np.column_stack([data[:, names.index(f)] for f in FAIR]))
    o = np.load(Path(work) / name / "ours-step.npy")
    ours = dict(t=o[:, 0], x=o[:, 1:7], fair=o[:, 13:16])
    if len(ours["t"]) != len(t) or np.abs(ours["t"] - t).max() > 1e-6:
        raise ValueError(f"{name}: time grids differ")
    return of, ours


def judge(work, out):
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(what="OF-0011 O-2: OpenFAST (platform DOFs, rigid turbine) vs our rigid platform, OC3 Hywind",
                  mass=json.loads((work / "mass.json").read_text()), cases={})
    raos = {}
    for name, case in CASES.items():
        of, ours = series(work, name)
        t = of["t"]
        row = {}
        dT = np.abs(ours["fair"] - of["fair"]).max(axis=0) / of["fair"].max(axis=0)
        row["fairlead"] = dict(rel=dT.tolist(), passed=bool(np.all(dT <= B_TENSION)))
        if case["kind"] == "decay":
            j = case["dof"]
            x0 = case["value"] if j < 3 else math.radians(case["value"])
            centre = float(of["x"][t >= t[-1] * 2.0 / 3.0, j].mean())
            up_of, up_us = crossings(t, of["x"][:, j], centre), crossings(t, ours["x"][:, j], centre)
            T_of = (up_of[3] - up_of[0]) / 3.0
            T_us = (up_us[3] - up_us[0]) / 3.0
            sel = t <= 3.0 * T_of
            dx = float(np.abs(ours["x"][sel, j] - of["x"][sel, j]).max() / abs(x0))
            row.update(centre=centre, period_of=float(T_of), period_ours=float(T_us), period_rel=float(abs(T_us / T_of - 1.0)),
                       motion_rel=dx, passed=bool(abs(T_us / T_of - 1.0) <= B_PERIOD and dx <= B_MOTION
                                                  and row["fairlead"]["passed"]))
        else:
            a = case["height"] / 2.0
            for j, dof in ((0, "surge"), (2, "heave"), (4, "pitch")):
                raos.setdefault(dof, {})[name] = (harmonic(t, of["x"][:, j], case["period"]) / a,
                                                  harmonic(t, ours["x"][:, j], case["period"]) / a)
            row["passed"] = row["fairlead"]["passed"]
        report["cases"][name] = row
    report["rao"] = {}
    for dof, d in raos.items():
        top = max(v[0] for v in d.values())
        rows = {}
        for name, (r_of, r_us) in d.items():
            judged = r_of >= 0.1 * top
            rel = abs(r_us / r_of - 1.0)
            rows[name] = dict(rao_of=r_of, rao_ours=r_us, rel=rel, judged=judged,
                              passed=(rel <= B_RAO) if judged else None)
        report["rao"][dof] = rows
    stage = Path(work) / "decay-pitch" / "ours.npy"                 # reported: added mass per stage vs per step
    if stage.exists():
        a, b = np.load(stage), np.load(Path(work) / "decay-pitch" / "ours-step.npy")
        report["added_mass_stage_vs_step_pitch_decay"] = dict(
            max_pitch_diff_over_offset=float(np.abs(a[:, 5] - b[:, 5]).max() / math.radians(CASES["decay-pitch"]["value"])),
            max_fairlead_diff_over_max=float((np.abs(a[:, 13:16] - b[:, 13:16]).max(axis=0) / b[:, 13:16].max(axis=0)).max()))
    report["passed"] = bool(all(c["passed"] for c in report["cases"].values())
                            and all(r["passed"] for d in report["rao"].values() for r in d.values() if r["judged"]))
    (out / "o2.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=report["passed"],
                          decay={k: (round(v.get("period_rel", 0), 5), round(v.get("motion_rel", 0), 5))
                                 for k, v in report["cases"].items() if k.startswith("decay")},
                          rao={d: {k: round(r["rel"], 4) for k, r in v.items()} for d, v in report["rao"].items()},
                          fair={k: round(max(v["fairlead"]["rel"]), 4) for k, v in report["cases"].items()})))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "mass":
        mass(*sys.argv[2:4])
    elif cmd == "of":
        run_openfast(*sys.argv[2:5])
    elif cmd == "ours":
        run_ours(*sys.argv[2:6])
    elif cmd == "judge":
        judge(*sys.argv[2:4])
    else:
        raise SystemExit(__doc__)
