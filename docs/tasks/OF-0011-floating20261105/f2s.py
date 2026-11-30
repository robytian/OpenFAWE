"""OF-0011 revision 6 addendum 69, F2-S: the OC3 Hywind spar per the owner's option (a) - the turbine taken off, GS02
on the deck, ballast to keep the draft and an even keel - first the mass model and S-1 (static equilibrium).

  f2s.py mass    O2_JSON ED_FILE OUT.json [--gs-cg Z]          the mass model (no HydroDyn)
  f2s.py static  RTEST_OPENFAST_DIR WORK_DIR VARIANT OUT.json [--gs-cg Z]
  f2s.py run | run-frozen  CASE REF_SAMPLES OUT_SAMPLES RTEST_OPENFAST_DIR WORK_DIR [SUBSTEPS] [--gs-cg Z] [--events]
  f2s.py reference CASE REF_SAMPLES OUT_SAMPLES [--events]
                 VARIANT oc3 (r-test's platform with the rigid turbine: O-2's mass properties) or f2s (addendum 69)

Mass model (addendum 69 section 1), OpenFAST's frame (z up, the platform reference point PRP at the still-water level):
* OC3 with the turbine: O-2's mass properties (``o2.json`` "mass": ElastoDyn's linearization at t = 0);
* the platform alone: ElastoDyn's PtfmMass, PtfmCM*, PtfmRIner/PIner/YIner (about its CM);
* the turbine = OC3 with the turbine - the platform (mass, centre of mass and inertia by the parallel-axis theorem);
* GS02: 32 000 kg (Makani, The Energy Kite, Part II, "Ground Station: Major Component Weights and Dimensions", PDF
  p. 58), overall height 17.5 m, widths 12.8 m and 5.8 m; its base on the deck at TowerBsHt = 10 m; its centre of mass
  on the axis at the deck + 8.75 m (an assumption, ``--gs-cg`` changes the height above the deck); its inertia that of a
  solid homogeneous box 12.8 x 5.8 x 17.5 m;
* ballast: the turbine's mass - 32 000 kg, a point on the axis at the platform's CM depth.
Total mass = OC3 with the turbine (the draft is kept), every part on the axis (an even keel).

``--events`` (addendum 81, default off): event location of the tether's first active node within each RK4 sub-step
(``sub_step``); without it the sub-steps are as before (the node change takes effect between the stages).

Static equilibrium (S-1): heave, roll and pitch at which the rigid platform's accelerations vanish at rest, with
r-test's OC3 HydroDyn (still water, through ``hydrodyn_files``) and MoorDyn-C's stationary solve at each pose
(``moordyn_mooring.MoorDynCPlatform.init``); surge, sway and yaw held at zero. Newton with a finite-difference Jacobian,
as F1b's ``static_equilibrium``.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO/"src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

GS_MASS = 32000.0
GS_HEIGHT, GS_WIDTHS = 17.5, (12.8, 5.8)
DECK = 10.0
GS_CG_ABOVE_DECK = 8.75
RESULTS_S1 = "f2s-s1-c6f79564"
EVENT_BISECTIONS = 50            # addendum 81: the change time to 2^-50 of the remaining sub-step
EVENTS_PER_SUB_STEP = 100


def rk4_step(deriv, ts, x, h):
    """One classical RK4 step (the expressions and order of the runs before addendum 81)."""
    k1 = deriv(ts, x)
    k2 = deriv(ts + 0.5*h, x + 0.5*h*k1)
    k3 = deriv(ts + 0.5*h, x + 0.5*h*k2)
    k4 = deriv(ts + h, x + h*k3)
    return x + h/6.0*(k1 + 2.0*k2 + 2.0*k3 + k4)


def sub_step(rig, ts, x, h, first_node=None):
    """The sub-step [ts, ts + h]. ``first_node`` None: ``rk4_step`` as before. Otherwise (addendum 81)
    ``first_node(x)`` is the tether's first active node from the free length of state x; the stages are evaluated with
    the node of the step's start held (``rig.held_start``); if the node at the end differs, the change time is found by
    bisection (on the part integrated from the start with the node held; the later side kept), the step goes to it and
    the rest of the sub-step continues with the new node. Without a change the result is ``rk4_step``'s, bit for bit
    (``held_indices`` returns ``indices`` itself)."""
    if first_node is None:
        return rk4_step(rig.deriv, ts, x, h)
    done = 0.0
    try:
        for _ in range(EVENTS_PER_SUB_STEP):
            rest, t0 = h - done, ts + done
            s0 = first_node(x)
            rig.held_start = s0
            x1 = rk4_step(rig.deriv, t0, x, rest)
            if first_node(x1) == s0:
                return x1
            lo, hi = 0.0, rest
            for _ in range(EVENT_BISECTIONS):
                mid = 0.5*(lo + hi)
                if first_node(rk4_step(rig.deriv, t0, x, mid)) == s0:
                    lo = mid
                else:
                    hi = mid
            x = rk4_step(rig.deriv, t0, x, hi)
            done += hi
        raise RuntimeError("more than %d changes of the first active node in one sub-step" % EVENTS_PER_SUB_STEP)
    finally:
        rig.held_start = None


def parallel(I_cm, m, d):
    d = np.asarray(d, float)
    return np.asarray(I_cm, float) + m*(float(d @ d)*np.eye(3) - np.outer(d, d))


def combine(parts):
    """parts: (mass, cm from the PRP, inertia about its own cm) -> the same of the whole."""
    m = sum(p[0] for p in parts)
    c = sum(p[0]*np.asarray(p[1], float) for p in parts)/m
    I = sum(parallel(p[2], p[0], np.asarray(p[1], float) - c) for p in parts)
    return m, c, I


def platform_only(ed_file):
    from openfawe.floating import openfast_text as OT
    f = OT.OpenFASTText.read(ed_file)
    num = f.number
    m = num("PtfmMass")
    cm = np.array([0.0, 0.0, num("PtfmCMzt") - num("PtfmRefzt")])
    I = np.diag([num("PtfmRIner"), num("PtfmPIner"), num("PtfmYIner")])
    return m, cm, I


def turbine(o2_mass, platform):
    """OC3 with the turbine minus the platform."""
    M, C, I = o2_mass["mass"], np.array(o2_mass["cm"]), np.array(o2_mass["inertia_cm"])
    mp, cp, Ip = platform
    mt = M - mp
    ct = (M*C - mp*cp)/mt
    I_about_C = I - parallel(Ip, mp, cp - C)                 # the turbine's inertia about the whole CM
    It = I_about_C - mt*(float((ct - C) @ (ct - C))*np.eye(3) - np.outer(ct - C, ct - C))
    return mt, ct, It


def box_inertia(m, a, b, h):
    return np.diag([m*(b*b + h*h)/12.0, m*(a*a + h*h)/12.0, m*(a*a + b*b)/12.0])


def f2s_mass(o2_mass, ed_file, gs_cg_above_deck=GS_CG_ABOVE_DECK, gs_inertia=True):
    platform = platform_only(ed_file)
    mt, ct, It = turbine(o2_mass, platform)
    gs = (GS_MASS, np.array([0.0, 0.0, DECK + gs_cg_above_deck]),
          box_inertia(GS_MASS, GS_WIDTHS[0], GS_WIDTHS[1], GS_HEIGHT) if gs_inertia else np.zeros((3, 3)))
    ballast = (mt - GS_MASS, np.array([0.0, 0.0, platform[1][2]]), np.zeros((3, 3)))
    m, c, I = combine([platform, gs, ballast])
    return dict(mass=m, cm=c.tolist(), inertia_cm=I.tolist(),
                parts=dict(platform=dict(mass=platform[0], cm=platform[1].tolist()),
                           turbine_removed=dict(mass=mt, cm=ct.tolist(), inertia_cm=It.tolist()),
                           gs02=dict(mass=GS_MASS, cm=gs[1].tolist(), inertia_cm=gs[2].tolist(),
                                     source="Makani, The Energy Kite, Part II, PDF p. 58 (32 000 kg, 17.5 m high)",
                                     cg_height_above_deck=gs_cg_above_deck, cg_note="assumption (addendum 69)"),
                           ballast=dict(mass=ballast[0], cm=ballast[1].tolist())),
                oc3_with_turbine=dict(mass=o2_mass["mass"], cm=o2_mass["cm"]))


def static(rtest, work, variant, gs_cg_above_deck=GS_CG_ABOVE_DECK, tol=1e-9, iters=30):
    import o2
    from openfawe.floating import hydrodyn_files as HF
    from openfawe.floating import moordyn_mooring as MM
    from openfawe.floating.frames import euler_zyx_from_dcm
    from openfawe.floating.platform_body import RigidPlatform
    work = Path(work)
    case_dir = o2.copy_model(rtest, work/f"static-{variant}")
    dt = o2.fst_dt(case_dir)
    o2.write_model(case_dir, o2.CASES["decay-heave"], dt)          # still water (WaveMod 0); the ED DOF is not used
    env = HF.read_fst_environment(case_dir/o2.FST)
    o2_mass = json.loads((REPO/"docs/tasks/OF-0011-floating20261105/results/o2-c3703499/o2.json").read_text())["mass"]
    mp = o2_mass if variant == "oc3" else f2s_mass(o2_mass, case_dir/o2.ED, gs_cg_above_deck)
    hd = HF.HydroDynFiles(str(case_dir/o2.SS), str(case_dir/o2.HD), prp=(0.0,)*6, dt=dt, t_max=10.0,
                          gravity=env["gravity"], rho=env["rho"], depth=env["depth"], msl2swl=env["msl2swl"],
                          out_root=str(case_dir/"static_hd"))
    plat = RigidPlatform(mass=mp["mass"], inertia_cm=np.array(mp["inertia_cm"]), cm=np.array(mp["cm"]),
                         g=env["gravity"], hydro=hd)
    calls = dict(n=0)

    def resid(v):
        p = np.array([0.0, 0.0, v[0]])
        R = o2.smll_rot_trans(v[1], v[2], 0.0)
        moor = MM.MoorDynCPlatform(case_dir/o2.MD, case_dir/f"md{calls['n']:03d}", g=env["gravity"], rho=env["rho"],
                                   depth=env["depth"])
        loads = moor.init(p, R)
        moor.close()
        calls["n"] += 1
        plat.external = [lambda t, p_, R_, v_, w_: loads]
        d = plat.derivative(0.0, RigidPlatform.state(p, R))
        return np.array([d[9], d[10], d[11]]), R
    v = np.zeros(3)
    history = []
    for _ in range(iters):
        r, R = resid(v)
        history.append(dict(v=v.tolist(), residual=r.tolist()))
        if np.max(np.abs(r)) < tol:
            break
        J = np.zeros((3, 3))
        for j, h in enumerate((1e-4, 1e-6, 1e-6)):
            dv = np.zeros(3)
            dv[j] = h
            J[:, j] = (resid(v + dv)[0] - r)/h
        v = v - np.linalg.solve(J, r)
    r, R = resid(v)
    hd.end()
    roll, pitch, yaw = (float(a) for a in euler_zyx_from_dcm(R))
    return dict(variant=variant, heave_m=float(v[0]), roll_rad=roll, pitch_rad=pitch, dof_values=v.tolist(),
                residual=r.tolist(), newton=history, mooring_inits=calls["n"], mass=mp["mass"], cm=mp["cm"],
                gs_cg_above_deck=gs_cg_above_deck if variant == "f2s" else None)


# ----------------------------------------------------------------------------------------------- coupling (S-2..S-4)
P = np.diag([1.0, -1.0, -1.0])        # Makani's ground frame g (z down) <-> OpenFAST's global frame (z up), same origin
A0_MAKANI_C = np.array([0.5274, -1.6095, -4.3845])  # GS02's anchor at t = 0 on Makani's buoy (Ma-C cases, addendum 64)


def spar_model(rtest, work, dt, t_max, gs_cg_above_deck=GS_CG_ABOVE_DECK, rdtn_dt=None, seastate_edit=None,
               hydrodyn_station=None):
    """The F2-S platform: RigidPlatform (added mass held over a step) with r-test's OC3 HydroDyn in still water
    (RdtnDT set to the coupling step, addendum 71) and MoorDyn-C; returns (platform, hydrodyn, mooring, mass model).
    ``seastate_edit`` (OF-0011 revision 7 addendum 1, F3d; opt-in): a function given the case's SeaState file
    (``openfast_text.OpenFASTText``) after it is written, before HydroDyn reads it; the function edits it and the file is
    written again. Without it nothing changes. ``hydrodyn_station`` (revision 7 addendum 23; opt-in): ``((x, y),
    library)`` - the platform reference point's place in the farm (OpenFAST's x, y) and the HydroDyn C binding to load
    (the farm-wave build, which shifts the waves' phases to that place); without it HydroDyn is built as before."""
    import o2
    from openfawe.floating import hydrodyn_files as HF
    from openfawe.floating import moordyn_mooring as MM
    from openfawe.floating import openfast_text as OT
    from openfawe.floating.platform_body import RigidPlatform
    case_dir = o2.copy_model(rtest, Path(work)/"spar")
    o2.write_model(case_dir, o2.CASES["decay-heave"], o2.fst_dt(case_dir))
    if seastate_edit is not None:
        sea = OT.OpenFASTText.read(case_dir/o2.SS)
        seastate_edit(sea)
        sea.write(case_dir/o2.SS)
    hdf = OT.OpenFASTText.read(case_dir/o2.HD)
    hdf.set_scalar("RdtnDT", repr(float(rdtn_dt or dt)))
    hdf.write(case_dir/o2.HD)
    env = HF.read_fst_environment(case_dir/o2.FST)
    o2_mass = json.loads((REPO/"docs/tasks/OF-0011-floating20261105/results/o2-c3703499/o2.json").read_text())["mass"]
    mp = f2s_mass(o2_mass, case_dir/o2.ED, gs_cg_above_deck)
    located = {} if hydrodyn_station is None else dict(ptfm_ref_xy=tuple(float(v) for v in hydrodyn_station[0]),
                                                       library=str(hydrodyn_station[1]))      # revision 7 addendum 23
    hd = HF.HydroDynFiles(str(case_dir/o2.SS), str(case_dir/o2.HD), prp=(0.0,)*6, dt=dt, t_max=t_max,
                          gravity=env["gravity"], rho=env["rho"], depth=env["depth"], msl2swl=env["msl2swl"],
                          out_root=str(case_dir/"f2s_hd"), **located)
    moor = MM.MoorDynCPlatform(case_dir/o2.MD, case_dir/"md", g=env["gravity"], rho=env["rho"], depth=env["depth"])
    plat = RigidPlatform(mass=mp["mass"], inertia_cm=np.array(mp["inertia_cm"]), cm=np.array(mp["cm"]),
                         g=env["gravity"], hydro=hd, added_mass="step")
    return plat, hd, moor, mp


def deck_frame(xp):
    """GS02's parent frame (``gs02.Frame``, root = Makani's ground frame g): origin at the deck point (0, 0, DECK) of the
    platform's body, axes Makani's vessel axes P (body axes) - so the DCM g -> vessel is P R P (as ``coupled_buoy``)."""
    from openfawe.floating.platform_body import RigidPlatform
    from openfawe.ground import gs02 as G
    p, R, v, w = RigidPlatform.pose(np.asarray(xp, float))
    d = R.T @ np.array([0.0, 0.0, DECK])                 # deck point from the PRP, global
    return G.Frame(P @ R @ P, P @ (p + d), P @ (v + np.cross(w, d)), P @ w), P @ R @ P


class SparRig:
    """F2-Ma's CRig (``f2m_ma.CRig``: GS02, tether, connection order) with the buoy replaced by the F2-S platform.
    ``frozen``: the platform's derivative is zero (S-2)."""

    def __new__(cls, *args, **kwargs):
        import f2m_ma as MA

        class _Rig(MA.CRig):
            def __init__(self, case, header, plat, moor, frozen=False, library=None):
                super().__init__(case, header, library)
                self.plat, self.moor, self.frozen = plat, moor, frozen
                self.held_mooring = (np.zeros(3), np.zeros(3))
                self.applied = None

            def frame(self, xp):                                   # replaces buoy_frame (level 1)
                frame, R_gv = deck_frame(xp)
                self.gs.set_vessel_frame(frame)
                return [list(map(float, row)) for row in R_gv]

            def tether_load(self, c):
                f_g, _, a_g = c["tether"]
                F = P @ np.asarray(f_g, float)
                X = P @ np.asarray(a_g, float)
                return F, X

            def deriv(self, t, x):
                c = self.connections(t, x)
                xp = np.asarray(x[:13], float)
                F, X = self.tether_load(c)
                if self.frozen:
                    dxp = np.zeros(13)
                else:
                    fm, mm = self.held_mooring
                    self.plat.external = [lambda t_, p, R, v, w: (fm, mm),
                                          lambda t_, p, R, v, w: (F, np.cross(X - p, F))]
                    dxp = self.plat.derivative(t, xp)
                self.applied = (F, X)
                dxg = self.gs.derivatives(np.array(c["xg"], dtype=float))
                return np.concatenate([dxp, np.asarray(dxg, dtype=float), self.state_vector(c["dx"], c["dv"])])

            def sample(self, k, t, x):
                row = super().sample(k, t, x)
                c = self.connections(t, x)
                F, X = self.tether_load(c)
                row.update(platform_tether_force_of=[float(v) for v in F], platform_tether_point_of=[float(v) for v in X])
                return row
        return _Rig(*args, **kwargs)


def run_spar(case_path, ref_path, out_path, rtest, work, frozen=False, substeps=None, gs_cg_above_deck=GS_CG_ABOVE_DECK,
             x_platform=None, events=False):
    """F2-S's coupled run (addendum 69 section 2): the Ma-C case (circle centres moved with GS02's anchor), the platform
    from its static equilibrium (S-1) unless ``x_platform`` is given."""
    import f2m_ma as MA
    from openfawe.floating.platform_body import RigidPlatform
    from openfawe.ground import gs02 as G
    case = MA.read_ccase(case_path)
    if case["waves"]:
        raise SystemExit("F2-S: still water only (addendum 69)")
    if substeps:
        case["g"]["substeps"] = int(substeps)
    header = json.loads(Path(ref_path).read_text().splitlines()[0])
    comp_path = Path(out_path).with_suffix(".components.json")
    comp_path.write_text(json.dumps({key: header[key] for key in ("w_i", "H_i", "c_i", "phi_i")}))
    header["_path"] = str(comp_path)
    g = case["g"]
    dt, m = g["dt"], g["substeps"]
    plat, hd, moor, mp = spar_model(rtest, work, dt, g["steps"]*dt + 10.0, gs_cg_above_deck)
    if x_platform is None:
        st = json.loads((REPO/"docs/tasks/OF-0011-floating20261105/results"/RESULTS_S1/"static-f2s-8.75.json").read_text())
        import o2
        x_platform = RigidPlatform.state(np.array([0.0, 0.0, st["dof_values"][0]]),
                                         o2.smll_rot_trans(st["dof_values"][1], st["dof_values"][2], 0.0))
    xp0 = np.asarray(x_platform, float)
    rig = SparRig(case, header, plat, moor, frozen)
    gs = rig.gs
    gs.init(*g["init"])
    xg0 = np.array(gs.x, dtype=float)
    rig.gsrig.command(0)
    rig.frame(xp0)
    a0, av0 = gs.anchor_pos_vel_ned(xg0)
    if case["t"]["circle"]:                               # the circle placed relative to GS02's anchor as in Ma-C
        e = case["t"]["end"]
        e[0:3] = list(np.asarray(e[0:3]) + (np.asarray(a0) - A0_MAKANI_C))
    L0 = gs.free_length(float(xg0[G.GroundStationV2.THETA]))
    e0, ev0 = rig.end(0.0, xg0, a0, av0)
    pos, vel, *_ = rig.line.init(a0*MA.NED, av0*MA.NED, lambda node_x, node_v: (e0*MA.NED, ev0*MA.NED), L0)
    x = np.concatenate([xp0, xg0, rig.state_vector(pos, vel)])
    p0, R0, _, _ = RigidPlatform.pose(xp0)
    rig.held_mooring = moor.init(p0, R0)
    lines = [dict(what="F2-S (OF-0011 rev 6 addenda 69, 71): OC3 spar per option (a) + GS02 + tether", frozen=bool(frozen),
                  substeps=m, gs_cg_above_deck=gs_cg_above_deck, anchor0_g=[float(v) for v in a0],
                  mass=mp["mass"], cm=mp["cm"])]
    if events:
        lines[0]["events"] = True
    theta = 13 + G.GroundStationV2.THETA
    first_node = (lambda x_: rig.line.indices(gs.free_length(float(x_[theta]))).start) if events else None
    lines.append(rig.sample(0, 0.0, x))
    h = dt/m
    tick = time.time()
    for k in range(g["steps"]):
        t = k*dt
        rig.gsrig.command(k)
        rig.connections(t, x)
        gs.discrete_update(t)
        if not frozen:
            plat.hold_added_mass(t, x[:13])
        for j in range(m):
            x = sub_step(rig, t + j*h, x, h, first_node)
        if not frozen:                                    # HydroDyn's states and the mooring over [t, t + dt]
            d1 = rig.deriv(t + dt, x)[:13]
            pos1, vel1 = plat.openfast_motion(x[:13])
            hd.update(t, t + dt, list(pos1), list(vel1), list(np.concatenate([d1[7:10], d1[10:13]])))
            p1, R1, _, _ = RigidPlatform.pose(x[:13])
            rig.held_mooring = moor.step(t, dt, p1, R1)
        lines.append(rig.sample(k + 1, (k + 1)*dt, x))
    hd.end()
    moor.close()
    lines[0]["seconds"] = time.time() - tick
    Path(out_path).write_text("".join(json.dumps(line_) + "\n" for line_ in lines))
    return lines


def run_fixed_reference(case_path, ref_path, out_path, x_platform=None, events=False):
    """S-2's reference: GS02 and the tether alone (no platform states in the integrated vector) under the fixed parent
    frame ``deck_frame`` of the platform's static equilibrium - f2m_ma's CRig code with the buoy taken out."""
    import f2m_ma as MA
    import o2
    from openfawe.floating.platform_body import RigidPlatform
    from openfawe.ground import gs02 as G
    case = MA.read_ccase(case_path)
    header = json.loads(Path(ref_path).read_text().splitlines()[0])
    comp_path = Path(out_path).with_suffix(".components.json")
    comp_path.write_text(json.dumps({key: header[key] for key in ("w_i", "H_i", "c_i", "phi_i")}))
    header["_path"] = str(comp_path)
    if x_platform is None:
        st = json.loads((REPO/"docs/tasks/OF-0011-floating20261105/results"/RESULTS_S1/"static-f2s-8.75.json").read_text())
        x_platform = RigidPlatform.state(np.array([0.0, 0.0, st["dof_values"][0]]),
                                         o2.smll_rot_trans(st["dof_values"][1], st["dof_values"][2], 0.0))
    frame, R_gv = deck_frame(np.asarray(x_platform, float))

    class FixedRig(MA.CRig):
        def frame(self, xb):
            self.gs.set_vessel_frame(frame)
            return [list(map(float, row)) for row in R_gv]

        def deriv(self, t, x):
            c = self.connections(t, pad(x))
            dxg = self.gs.derivatives(np.array(c["xg"], dtype=float))
            return np.concatenate([np.asarray(dxg, dtype=float), self.state_vector(c["dx"], c["dv"])])

        def sample(self, k, t, x):
            return super().sample(k, t, pad(x))

    def pad(x):                                           # the platform's (constant) states in front, as F2-S's vector
        return np.concatenate([np.asarray(x_platform, float), x])

    rig = FixedRig(case, header)
    gs = rig.gs
    gs.init(*case["g"]["init"])
    xg0 = np.array(gs.x, dtype=float)
    rig.gsrig.command(0)
    rig.frame(None)
    a0, av0 = gs.anchor_pos_vel_ned(xg0)
    if case["t"]["circle"]:
        e = case["t"]["end"]
        e[0:3] = list(np.asarray(e[0:3]) + (np.asarray(a0) - A0_MAKANI_C))
    L0 = gs.free_length(float(xg0[G.GroundStationV2.THETA]))
    e0, ev0 = rig.end(0.0, xg0, a0, av0)
    pos, vel, *_ = rig.line.init(a0*MA.NED, av0*MA.NED, lambda node_x, node_v: (e0*MA.NED, ev0*MA.NED), L0)
    x = np.concatenate([xg0, rig.state_vector(pos, vel)])
    lines = [dict(what="F2-S S-2 reference: GS02 + tether under the fixed deck frame (no platform states)")]
    if events:
        lines[0]["events"] = True
    first_node = (lambda x_: rig.line.indices(gs.free_length(float(x_[G.GroundStationV2.THETA]))).start) if events else None
    lines.append(rig.sample(0, 0.0, x))
    g = case["g"]
    dt, m = g["dt"], g["substeps"]
    h = dt/m
    for k in range(g["steps"]):
        t = k*dt
        rig.gsrig.command(k)
        rig.connections(t, pad(x))
        gs.discrete_update(t)
        for j in range(m):
            x = sub_step(rig, t + j*h, x, h, first_node)
        lines.append(rig.sample(k + 1, (k + 1)*dt, x))
    Path(out_path).write_text("".join(json.dumps(line_) + "\n" for line_ in lines))
    return lines


def judge_s2(frozen_path, reference_path):
    a = [json.loads(l) for l in Path(frozen_path).read_text().splitlines()[1:] if l.strip()]
    b = [json.loads(l) for l in Path(reference_path).read_text().splitlines()[1:] if l.strip()]
    same = len(a) == len(b) and all(x["x"][13:] == y["x"][13:] and x["start_force"] == y["start_force"]
                                    and x["free_length"] == y["free_length"] and x["mode"] == y["mode"]
                                    and x["transform_stage"] == y["transform_stage"] for x, y in zip(a, b))
    first = next((x["k"] for x, y in zip(a, b) if x["x"][13:] != y["x"][13:]), None)
    return dict(samples=[len(a), len(b)], bitwise=same, first_difference=first, passed=same)


def judge_s3(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()[1:] if l.strip()]
    force_same = all(list(P @ np.array(r["platform_tether_force_of"])) == r["start_force"] for r in rows)
    worst = 0.0
    from openfawe.floating.platform_body import RigidPlatform
    for r in rows:
        p, _, _, _ = RigidPlatform.pose(np.array(r["x"][:13]))
        F, X = np.array(r["platform_tether_force_of"]), np.array(r["platform_tether_point_of"])
        a = P @ np.array(r["anchor_pos_ned"])
        M1, M2 = np.cross(X - p, F), np.cross(a - p, F)
        worst = max(worst, float(np.abs(M1 - M2).max()/max(np.linalg.norm(M2), 1.0)))
    return dict(samples=len(rows), force_bitwise=force_same, moment_worst_relative=worst,
                passed=bool(force_same and worst <= 1e-12))


def judge_s4(coarse_path, fine_path):
    """S-4 (addendum 69): C-3 with 10 and with 20 sub-steps, every common sample: the platform's position difference
    (m), the angle between the two attitudes (rad), the tether start force difference relative to the run's largest start
    force (the reading of "relative" written in addendum 79 before the runs); the worst over the run of each."""
    from openfawe.floating.platform_body import RigidPlatform
    a = [json.loads(l) for l in Path(coarse_path).read_text().splitlines()[1:] if l.strip()]
    b = [json.loads(l) for l in Path(fine_path).read_text().splitlines()[1:] if l.strip()]
    scale = max(max(float(np.linalg.norm(r["start_force"])) for r in b), 1e-300)
    worst = dict(position_m=0.0, angle_rad=0.0, force_relative=0.0)
    for x, y in zip(a, b):
        p1, R1, _, _ = RigidPlatform.pose(np.array(x["x"][:13]))
        p2, R2, _, _ = RigidPlatform.pose(np.array(y["x"][:13]))
        cos = float(np.clip((np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0)/2.0, -1.0, 1.0))
        worst["position_m"] = max(worst["position_m"], float(np.linalg.norm(np.asarray(p1) - np.asarray(p2))))
        worst["angle_rad"] = max(worst["angle_rad"], float(np.arccos(cos)))
        worst["force_relative"] = max(worst["force_relative"],
                                      float(np.linalg.norm(np.subtract(x["start_force"], y["start_force"])))/scale)
    same_k = [r["k"] for r in a] == [r["k"] for r in b]
    return dict(samples=[len(a), len(b)], same_samples=same_k, largest_start_force_N=scale, worst=worst,
                passed=bool(same_k and worst["position_m"] <= 1e-3 and worst["angle_rad"] <= 1e-5
                            and worst["force_relative"] <= 1e-3))


def _option(argv, name, default):
    if name in argv:
        i = argv.index(name)
        value = float(argv[i + 1])
        del argv[i:i + 2]
        return value
    return default


if __name__ == "__main__":
    args = sys.argv[1:]
    gs_cg = _option(args, "--gs-cg", GS_CG_ABOVE_DECK)
    events = "--events" in args
    if events:
        args.remove("--events")
    if len(args) == 4 and args[0] == "mass":
        o2_mass = json.loads(Path(args[1]).read_text())["mass"]
        out = f2s_mass(o2_mass, args[2], gs_cg)
        Path(args[3]).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(dict(mass=out["mass"], cm=out["cm"], turbine=out["parts"]["turbine_removed"]["mass"],
                              ballast=out["parts"]["ballast"]["mass"])))
    elif len(args) in (6, 7) and args[0] in ("run", "run-frozen"):   # run CASE REF OUT RTEST WORK [SUBSTEPS]
        run_spar(args[1], args[2], args[3], args[4], args[5], frozen=args[0] == "run-frozen",
                 substeps=int(args[6]) if len(args) == 7 else None, gs_cg_above_deck=gs_cg, events=events)
    elif len(args) == 4 and args[0] == "reference":                # reference CASE REF OUT  (S-2)
        run_fixed_reference(args[1], args[2], args[3], events=events)
    elif len(args) == 3 and args[0] == "judge-s2":
        print(json.dumps(judge_s2(args[1], args[2])))
    elif len(args) == 3 and args[0] == "judge-s4":
        print(json.dumps(judge_s4(args[1], args[2])))
    elif len(args) == 2 and args[0] == "judge-s3":
        print(json.dumps(judge_s3(args[1])))
    elif len(args) == 5 and args[0] == "static":
        out = static(args[1], args[2], args[3], gs_cg)
        Path(args[4]).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: out[k] for k in ("variant", "heave_m", "roll_rad", "pitch_rad", "residual", "mooring_inits")}))
    else:
        raise SystemExit(__doc__)
