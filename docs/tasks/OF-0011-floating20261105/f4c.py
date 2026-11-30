"""OF-0011 revision 6 addendum 90 (and its revision 1): F4c, two units side by side - each a turnkey system (GS02, tether,
M600, Makani's controller) in a process of its own, in lockstep under ``openfawe.ground.turnkey_units``.

  f4c.py l1 OUT [PERIODS]   F4c-L1: on land, table loads, nothing coupled - two equal units (10 m/s) and a pair at 8 and
                            12 m/s, each unit's records (without the timing keys) against its unit flown alone; the 10 m/s
                            unit also against F3a's plain child (the standard path). PERIODS default 2000.
  f4c.py m0 OUT             F4c-M0 (revision 2): the shared line's halves and its clump by the design rule (its force at
                            each fairlead at rest = one OC3 line's, horizontal and vertical, within 0.1 %), and the two
                            spars' offsets at rest from the force differences (<= 0.5 m).

Reads no field or flight data.
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO/"src", HERE, REPO/"tests", REPO/"docs/tasks/OF-0006-accel20261001/hub/node3",
          REPO/"docs/tasks/OF-0008-g5control20261006", REPO/"docs/tasks/OF-0010-platform20261022"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

L1_PERIODS = 2000

# F4c's layout (addendum 90; owner 13:4x): two OC3 spars across the wind, 400 m apart; the farm origin between them, x
# downwind; OC3's line type, depth, anchor and fairlead radii and line length (r-test's OC3 MoorDyn file)
OC3_MD = REPO/"third_party/openfast-v5-hydrodyn-linux/rtest-oc3/5MW_OC3Spar_DLL_WTurb_WavesIrr/NRELOffshrBsline5MW_OC3Hywind_MoorDyn.dat"
SPACING_M = 400.0
ANCHOR_R, FAIR_R, FAIR_Z, DEPTH_M, LINE_L, LINE_SEGS, SHARED_SEGS = 853.87, 5.2, -70.0, 320.0, 902.2, 20, 10
UNITS = {1: dict(y=-SPACING_M/2, anchors=(210.0, 330.0), shared=90.0),
         2: dict(y=+SPACING_M/2, anchors=(30.0, 150.0), shared=270.0)}
TMAXIC_S = 600.0          # the farm file's relaxation, run in full (threshIC 0; F4b's lesson; M0 trial: 0.001 stops at once)
NORWAY_BUILD = "third_party/makani-controller-linux-full-norway"
RTEST = next((p for p in (REPO.parent/"ext/rtest-dd5feaa/glue-codes/openfast",
                          REPO/"third_party/openfast-v5-hydrodyn-linux/rtest-oc3") if p.is_dir()), None)
M0_RECEIPT = HERE/"results/f4c/f4c-m0-r2.json"     # revision 2's design (written when M0 is judged)
DESIGN_TOL = 1.0e-3       # M0: shared line's horizontal tension within 0.1 % of one OC3 line's
OFFSET_BOUND_M = 0.5      # M0: each spar's offset at rest


def record_lines_sha(path):
    """SHA-256 of the records without the timing keys (``library_check.record_line``) and their count."""
    import library_check as LC
    digest, n = hashlib.sha256(), 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            digest.update((LC.record_line(json.loads(line)) + "\n").encode())
            n += 1
    return digest.hexdigest(), n


# ----- F4c-M0: the shared mooring ------------------------------------------------------------------------------------
def _line_type():
    for row in OC3_MD.read_text().splitlines():
        if row.split()[:1] == ["main"]:
            return row
    raise ValueError("no line type 'main' in the OC3 MoorDyn file")


STEEL_KG_M3 = 7850.0
WATERPLANE_D_M = 6.5       # OC3's column at the waterline (r-test's HydroDyn file: the top member, 6.5 m)


def clump_point(mass_kg):
    """Revision 2: the clump at the shared line's middle - steel; displaced volume mass/7 850; a cube's face for CdA
    (Cd 1.0) and Ca 1.0."""
    volume = float(mass_kg)/STEEL_KG_M3
    return float(mass_kg), volume, volume**(2.0/3.0), 1.0


def farm_text(shared=None, single=False, rotation_rad=0.0):
    """The farm-level MoorDyn file (FAST.Farm's format, ``TurbineN`` points; ``moordyn_farm`` reads it). ``shared`` =
    (half length m, clump mass kg): two halves from each spar's fairlead to the clump (revision 2). ``single``: one spar
    (Turbine1 at the farm origin) with OC3's own three lines at 0, 120 and 240 deg - the design reference.
    ``rotation_rad`` turns the whole layout about z (the farm's x downwind onto the wind in OpenFAST's axes, M1)."""
    import math
    points, lines = [], []
    c, s = math.cos(rotation_rad), math.sin(rotation_rad)

    def point(kind, x, y, z, extra="0  0  0  0"):
        x, y = c*x - s*y, s*x + c*y
        points.append(f"{len(points) + 1:<6d} {kind:<10s} {x:12.5f} {y:12.5f} {z:10.4f}  {extra}")
        return len(points)
    layout = {1: dict(y=0.0, anchors=(0.0, 120.0, 240.0), shared=None)} if single else UNITS
    fair = {}
    for n, u in layout.items():
        for az in u["anchors"]:
            a = math.radians(az)
            anchor = point("fixed", ANCHOR_R*math.cos(a), u["y"] + ANCHOR_R*math.sin(a), -DEPTH_M)
            lead = point(f"Turbine{n}", FAIR_R*math.cos(a), FAIR_R*math.sin(a), FAIR_Z)
            lines.append((anchor, lead, LINE_L, LINE_SEGS))
        if u["shared"] is not None:
            a = math.radians(u["shared"])
            fair[n] = point(f"Turbine{n}", FAIR_R*math.cos(a), FAIR_R*math.sin(a), FAIR_Z)
    if not single:
        half, mass = shared
        m, v, cda, ca = clump_point(mass)
        clump = point("free", 0.0, 0.0, FAIR_Z - 100.0, f"{m!r}  {v!r}  {cda!r}  {ca!r}")
        lines.append((fair[1], clump, float(half), SHARED_SEGS))
        lines.append((clump, fair[2], float(half), SHARED_SEGS))
    rows = ["--------------------- MoorDyn Input File ------------------------------------",
            "F4c: two OC3 spars across the wind with a shared line and a clump (OF-0011 revision 6 addendum 90)" if not single
            else "F4c-M0 reference: one OC3 spar with its own three lines",
            "----------------------- LINE TYPES ------------------------------------------",
            "Name     Diam      MassDen       EA    BA/-zeta    EI    Cd      Ca     CdAx   CaAx",
            "(-)       (m)      (kg/m)        (N)    (N-s/-)    (-)   (-)     (-)    (-)    (-)",
            _line_type(),
            "---------------------- POINTS --------------------------------",
            "ID     Attachment  X        Y         Z      M      V    CdA   CA",
            "(-)     (-)      (m)      (m)      (m)     (kg)  (m^3) (m^2)  (-)", *points,
            "---------------------- LINES --------------------------------------",
            "ID      LineType   AttachA   AttachB  UnstrLen  NumSegs   Outputs",
            "(-)       (-)        (-)       (-)       (m)       (-)      (-)",
            *[f"{i + 1:<8d} main      {a:<9d} {b:<8d} {L!r:<12} {s_:<8d} -" for i, (a, b, L, s_) in enumerate(lines)],
            "---------------------- OPTIONS ---------------------------------------",
            "0.001    dtM       - time step to use in mooring integration (s)",
            "3.0e6    kbot      - bottom stiffness (Pa/m)",
            "3.0e5    cbot      - bottom damping (Pa-s/m)",
            "1.0      dtIC      - time interval for analyzing convergence during IC gen (s)",
            f"{TMAXIC_S!r}    TmaxIC    - max time for ic gen (s)",
            "4.0      CdScaleIC - factor by which to scale drag coefficients during dynamic relaxation (-)",
            "0.0      threshIC  - threshold for IC convergence (-): 0, the relaxation runs the whole TmaxIC (F4c-M0 trial:"
            " with OC3's 0.001 it stopped at once, 1.4 % short of equilibrium)",
            f"{DEPTH_M!r}    WtrDpth   - water depth (m)",
            "------------------------ OUTPUTS --------------------------------------------",
            "END",
            "------------------------- need this line --------------------------------------"]
    return "\n".join(rows) + "\n"


def rest_poses(single=False, shift=None):
    """The spars at F2-S's static heave, upright; ``shift`` = (unit, dx, dy) moves one."""
    import f3b
    from openfawe.floating.platform_body import RigidPlatform
    p0, R0, _, _ = RigidPlatform.pose(np.asarray(f3b.static_state(), float))
    layout = {1: 0.0} if single else {n: u["y"] for n, u in UNITS.items()}
    poses = {n: (np.array([0.0, y, p0[2]]), R0) for n, y in layout.items()}
    if shift is not None:
        n, dx, dy = shift
        poses[n] = (poses[n][0] + np.array([dx, dy, 0.0]), R0)
    return poses


def farm_at_rest(work, text, poses, ic_dynamic=True):
    """MoorDyn-C's relaxed state for ``text`` at ``poses``: the line ends' force vectors and the platforms' loads.
    ``ic_dynamic=False``: MoorDyn-C's static solve (fast; revision 2's design iterations)."""
    import moordyn
    from openfawe.floating.moordyn_farm import MoorDynCFarm
    path = Path(work)/"farm.dat"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    farm = MoorDynCFarm(path, Path(work)/"md", g=9.80665, rho=1025.0, ic_dynamic=ic_dynamic)
    farm.init(poses)
    ends = {}
    for k, line in farm.lines.items():
        n = moordyn.GetLineN(line)
        ends[k] = (np.array(moordyn.GetLineNodeForce(line, 0), float), np.array(moordyn.GetLineNodeForce(line, n), float))
    loads = {n: farm.loads(n, poses[n][0]) for n in poses}
    farm.close()
    return ends, loads


def _fair_vectors(ends, k_a, k_b):
    """(H, V) at the shared line's two fairleads: line k_a's end A (spar 1) and line k_b's end B (spar 2)."""
    fa, fb = ends[k_a][0], ends[k_b][1]
    return [(float(np.hypot(*fa[:2])), float(fa[2])), (float(np.hypot(*fb[:2])), float(fb[2]))]


def first_guess(target):
    """Revision 2's starting point: each half a straight elastic line from the fairlead to the clump (half span
    ``a``), the line's own weight shared between its ends; V at the fairlead = clump/2 + the half's weight, H as given."""
    import math
    a = (SPACING_M - 2*FAIR_R)/2
    rows = _line_type().split()
    diameter, mass_per_m, ea = float(rows[1]), float(rows[2]), float(rows[3])
    w = (mass_per_m - 1025.0*math.pi*diameter**2/4)*9.80665           # wet weight per metre
    h, v = abs(target[0]), abs(target[1])
    half = a*1.1
    for _ in range(50):
        tan_t = (v - w*half/2)/h
        stretched = math.hypot(a, a*tan_t)
        half = stretched/(1.0 + math.hypot(h, v)/ea)
    clump_weight = 2*v - 2*w*half
    return half, clump_weight/(9.80665*(1.0 - 1025.0/STEEL_KG_M3))


def design_shared(work, target, log=None, tol=None):
    """Revision 2: (half length, clump mass) with the shared line's fairlead (H, V) = ``target``, by Newton's method on
    the two residuals from ``first_guess``; every evaluation is the relaxed farm (MoorDyn-C's dynamic relaxation for
    the whole TmaxIC - its static solve leaves a free point where it was put: code addendum 2)."""
    tol = DESIGN_TOL/10 if tol is None else tol
    poses = rest_poses()

    def residual(half, mass):
        ends, _ = farm_at_rest(work, farm_text((half, mass)), poses, ic_dynamic=True)
        k = max(ends)
        v = _fair_vectors(ends, k - 1, k)
        h, z = float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v]))
        if log is not None:
            log.append(dict(half_m=half, mass_kg=mass, fairlead_H_V=v))
        return np.array([h/target[0] - 1.0, z/target[1] - 1.0])
    x = np.array(first_guess(target), float)
    for _ in range(12):
        r = residual(*x)
        if np.abs(r).max() <= tol:
            return float(x[0]), float(x[1])
        steps = np.array([0.05, 200.0])
        J = np.column_stack([(residual(x[0] + steps[0], x[1]) - r)/steps[0], (residual(x[0], x[1] + steps[1]) - r)/steps[1]])
        x = x - np.linalg.solve(J, r)
    raise RuntimeError(f"Newton did not reach {tol}: last residual {r}")


def m0(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    single = {}
    for dyn in (False, True):
        ends, loads = farm_at_rest(out/f"single-{dyn}", farm_text(single=True), rest_poses(single=True), ic_dynamic=dyn)
        single[dyn] = dict(fairlead=[[float(np.hypot(*e[1][:2])), float(e[1][2])] for e in ends.values()],
                           loads=[v.tolist() for v in loads[1]])
    target_static = tuple(np.mean(single[False]["fairlead"], axis=0))
    trials = []
    target = tuple(np.mean(single[True]["fairlead"], axis=0))
    guess = first_guess(target)
    half, mass = design_shared(out/"iter", target, log=trials)
    ends, loads = farm_at_rest(out/"design", farm_text((half, mass)), rest_poses(), ic_dynamic=True)
    k = max(ends)
    shared = _fair_vectors(ends, k - 1, k)
    rel = max(max(abs(h/target[0] - 1.0), abs(v/target[1] - 1.0)) for h, v in shared)
    rho_g_a = 1025.0*9.80665*np.pi*(WATERPLANE_D_M/2)**2
    f_single = np.array(single[True]["loads"][0])
    offsets = {}
    for n in UNITS:
        f0 = loads[n][0]
        k_h = np.zeros((2, 2))
        for j, (dx, dy) in enumerate(((1.0, 0.0), (0.0, 1.0))):
            _, moved = farm_at_rest(out/f"stiff-{n}-{j}", farm_text((half, mass)), rest_poses(shift=(n, dx, dy)))
            k_h[:, j] = -(moved[n][0][:2] - f0[:2])
        d = f0 - f_single                                   # the spar's mooring force minus the single spar's
        offsets[n] = dict(mooring_force_N=f0.tolist(), single_force_N=f_single.tolist(), difference_N=d.tolist(),
                          moment_Nm=loads[n][1].tolist(), single_moment_Nm=single[True]["loads"][1],
                          horizontal_stiffness_N_m=k_h.tolist(), heave_stiffness_rho_g_a_N_m=rho_g_a,
                          offset_m=[*np.linalg.solve(k_h, d[:2]).tolist(), float(d[2]/rho_g_a)])
    result = dict(what="OF-0011 rev 6 add 90 revision 2 F4c-M0: the shared line with a clump, its design and the spars at rest",
                  single=single, target_static_solve=target_static, target_relaxed=target, first_guess=list(guess),
                  half_length_m=half,
                  shared_length_m=2*half, clump=dict(zip(("mass_kg", "volume_m3", "cda_m2", "ca"), clump_point(mass))),
                  chord_m=SPACING_M - 2*FAIR_R, shared_fairlead_H_V=shared, shared_rel=rel,
                  design_passed=bool(rel <= DESIGN_TOL), offsets=offsets,
                  offsets_passed=bool(all(np.abs(o["offset_m"]).max() <= OFFSET_BOUND_M for o in offsets.values())),
                  anchor_lines_fairlead_H_V={kk: [float(np.hypot(*ends[kk][1][:2])), float(ends[kk][1][2])]
                                             for kk in ends if kk < k - 1},
                  iterations=len(trials), trials=trials[-20:], farm_file=farm_text((half, mass)), wall_s=time.time() - tick)
    result["passed"] = result["design_passed"] and result["offsets_passed"]
    (out/"f4c-m0.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({kk: result[kk] for kk in ("target_relaxed", "shared_length_m", "clump", "shared_fairlead_H_V",
                                                "shared_rel", "passed")}, indent=1, default=float))
    for n, o in offsets.items():
        print(n, "force difference", np.round(o["difference_N"], 1).tolist(), "offset", np.round(o["offset_m"], 5).tolist())
    return result


# ----- builders (run in a unit's own process by turnkey_units) --------------------------------------------------------
def land_unit(sync, wind_speed, periods, out_file):
    """F3a's plain land flight (``f3a.child('plain')``) with ``phys_sim.wind_speed`` = ``wind_speed`` (as
    ``platform_flight --wind-speed``); synchronised after every period's record."""
    import f3a
    import turnkey_checks as TC
    from openfawe.flight.makani_full import load_full_api
    from openfawe.ground import gs02 as G
    from openfawe.ground import turnkey as T
    from platform_flight import wind_speed_change
    from test_turnkey import database, rotors
    api = load_full_api(f3a.LAND_FULL)
    discs, inertia = rotors()
    params = G.load_gs02_params(f3a.LAND)
    changed = wind_speed_change(params, wind_speed)
    kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia), keep_records=False,
              max_periods=int(periods))
    stream = gzip.open(out_file, "wt", encoding="utf-8", compresslevel=3)

    def on_record(r):
        stream.write(json.dumps(r, sort_keys=True) + "\n")
        sync(r["k"])
    tick = time.time()
    out = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
    stream.close()
    return dict(end=out["end"], wind_speed_change=changed, wall_s=time.time() - tick)


SEAS = (None, "jonswap")


def unit_base(mooring, rtest, work, t_max, sync=None, offset=None, sea=None):
    """``spar_unit``'s base and mass model. ``mooring='own'``: F3b's (``f3b.spar_base``); ``'shared'``: F2-S's platform
    whose mooring loads come from the coordinator's farm (``SharedMooringProxy``). ``sea`` (OF-0011 revision 7 addendum
    51 supplement 1; opt-in): None - still water, every call as before; 'jonswap' - Makani's sea as JONSWAP
    (``f3d.seastate_edit``, WaveTMax ceil(t_max), r-test's seed: the sea of the single-unit flight ``node3-h7-b``) and, on
    the shared mooring, shifted to the unit's station in the farm (``f3d.station_of``: the farm-wave HydroDyn build;
    nothing to shift at the farm's origin); with a sea the base also records the wave elevation at the platform's
    reference point (``record_waves``, revision 7 addendum 30 supplement 2)."""
    import f2s
    import f3b
    from openfawe.flight.residual import load_rigid_body
    from openfawe.floating.turnkey_base import SparBase
    if sea not in SEAS:
        raise ValueError(f"sea is one of {SEAS}")
    waves = {}
    if sea is not None:
        import f3d
        waves["seastate_edit"] = f3d.seastate_edit(sea, t_max)
    if mooring == "own":
        base, mp = f3b.spar_base(rtest, work, t_max, **waves)
        if sea is not None:
            base.record_waves = True
        return base, mp
    if mooring == "shared":
        if sea is not None:
            import f3d
            station = f3d.station_of(sea, [float(offset[0]), float(offset[1])])
            if station is not None:
                waves["hydrodyn_station"] = station
        plat, hd, own, mp = f2s.spar_model(rtest, work, 0.01, t_max, f2s.GS_CG_ABOVE_DECK, **waves)
        own.close()                                     # not used: the farm's mooring takes its place
        base = SparBase(plat, hd, SharedMooringProxy(sync, offset), f3b.static_state(), f2s.DECK,
                        body=load_rigid_body(f3b.SERIAL05))
        if sea is not None:
            base.record_waves = True
        return base, mp
    raise ValueError(mooring)


def spar_unit(sync, periods, out_dir, mooring="own", unit=None, offset=None, build=None, rtest=None, sea=None):
    """F3b's flight (``f3b.fly``: Norway controller, OC3 spar with GS02, serial 05, compiled power system) in a unit's own
    process. ``mooring='own'``: the spar's own OC3 MoorDyn-C (F3b), synchronised after every period's record (L2);
    ``'shared'``: the spar's mooring loads come from the coordinator's farm MoorDyn-C (``SharedMooringProxy``; M1), the
    spar placed at ``offset`` (OpenFAST axes, m) in the farm. ``sea``: ``unit_base``'s (default still water). Records to
    OUT_DIR/f3a-records.jsonl.gz (``f3a.judge_flight`` reads them)."""
    import f3a
    import f3b
    import turnkey_checks as TC
    from openfawe.flight.makani_full import load_full_api
    from openfawe.ground import gs02 as G
    from openfawe.ground import turnkey as T
    from test_turnkey import database, rotors
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = load_full_api(f3a.resolve(build or NORWAY_BUILD))
    discs, inertia = rotors()
    params = G.load_gs02_params(f3b.NORWAY)
    t_max = (periods or T.END_PERIODS)*T.PERIOD_S + 20.0
    base, mp = unit_base(mooring, rtest or RTEST, out/"work", t_max, sync=sync, offset=offset, sea=sea)
    ground_z = f3b.set_ground_z(api, base.ground_z_g_m)
    kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia, compiled=True), keep_records=False,
              floating=base)
    if periods:
        kw["max_periods"] = int(periods)
    stream = gzip.open(out/"f3a-records.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)

    def on_record(r):
        stream.write(json.dumps(r, sort_keys=True) + "\n")
        if r["k"] % 5000 == 0:
            stream.flush()
            print(f"unit {unit} period {r['k']} mode {r['flight_mode']} {time.strftime('%H:%M:%S')}", flush=True)
        if mooring == "own":
            sync(r["k"])
    tick = time.time()
    result = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
    stream.close()
    base.hd.end()
    base.moor.close()
    final = dict(end=result["end"], settings=result["settings"], init=result["init"], wall_s=time.time() - tick,
                 ground_z_g_m=base.ground_z_g_m, ground_z_set=ground_z, mooring=mooring, unit=unit,
                 offset_m=None if offset is None else list(offset), mass_model=mp,
                 **({} if sea is None else dict(sea=sea)))
    (out/"f3a-records.jsonl.gz.final.json").write_text(json.dumps(final, indent=1, default=str) + "\n", encoding="utf-8")
    return dict(end=result["end"], wall_s=final["wall_s"], mooring=mooring)


class SharedMooringProxy:
    """The spar's mooring as seen from its unit's process (M1): ``init``/``step`` send the spar's pose (shifted by the
    unit's ``offset`` into the farm) to the coordinator and return the farm's force and moment about the spar's
    reference point; the coordinator steps one farm MoorDyn-C for both spars (``SharedFarm``)."""

    def __init__(self, sync, offset):
        self.sync, self.offset, self.k = sync, np.asarray(offset, float), -1

    def init(self, p, R):
        answer = self.sync(-1, dict(p=(np.asarray(p, float) + self.offset).tolist(), R=np.asarray(R, float).tolist()))
        return np.array(answer[0], float), np.array(answer[1], float)

    def step(self, t, dt, p, R):
        self.k += 1
        answer = self.sync(self.k, dict(t=float(t), dt=float(dt), p=(np.asarray(p, float) + self.offset).tolist(),
                                        R=np.asarray(R, float).tolist()))
        return np.array(answer[0], float), np.array(answer[1], float)

    def close(self):
        pass


class SharedFarm:
    """The coordinator's side of M1: one farm MoorDyn-C (``moordyn_farm.MoorDynCFarm``) for the spars; unit names '1',
    '2' are the file's Turbine1, Turbine2. A unit whose flight has ended keeps its last pose (its platform is held there;
    reported). Every ``every`` periods the line end tensions and the clump's position go to ``log`` (a gzip JSON-lines
    file)."""

    def __init__(self, text, work, log_path, every=10):
        from openfawe.floating.moordyn_farm import MoorDynCFarm
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        (work/"farm.dat").write_text(text)
        self.farm = MoorDynCFarm(work/"farm.dat", work/"md", g=9.80665, rho=1025.0, ic_dynamic=True)
        self.poses, self.every = {}, every
        self.log = gzip.open(log_path, "wt", encoding="utf-8", compresslevel=3)
        self.held_after_end = {}

    def __call__(self, k, payloads):
        for name, pay in payloads.items():
            self.poses[int(name)] = (np.array(pay["p"], float), np.array(pay["R"], float))
        for n in self.poses:
            if str(n) not in payloads:
                self.held_after_end.setdefault(n, k)
        if k == -1:
            self.farm.init(self.poses)
        else:
            ts = {(pay["t"], pay["dt"]) for pay in payloads.values()}
            if len(ts) != 1:
                raise RuntimeError(f"units at different times: {ts}")
            t, dt = ts.pop()
            self.farm.step(t, dt, self.poses)
            if k % self.every == 0:
                self.log.write(json.dumps(dict(k=k, t=t, tensions=self.farm.line_end_tensions(),
                                               clump=self.farm_clump(), held_after_end=self.held_after_end)) + "\n")
        out = {}
        for name in payloads:
            f, m = self.farm.loads(int(name), self.poses[int(name)][0])
            out[name] = (f.tolist(), m.tolist())
        return out

    def farm_clump(self):
        import moordyn
        try:
            n = moordyn.GetNumberPoints(self.farm.system) if hasattr(moordyn, "GetNumberPoints") else None
        except Exception:                               # noqa: BLE001
            n = None
        ids = [i for i in range(1, (n or 0) + 1)] if n else []
        free = [i for i in ids if i not in {pid for pid, _, _ in self.farm.order}]
        return {i: v.tolist() for i, v in self.farm.point_positions(free).items()} if free else None

    def close(self):
        self.log.close()
        self.farm.close()


def wind_rotation():
    """The angle (rad, about OpenFAST's z) of the downwind direction: Makani's mean wind in g is U(-cos d, -sin d, 0)
    (``ground.perch.makani_wind_g``), OpenFAST's axes are G_TO_WORLD g = (x, -y, -z), so downwind is (-cos d, sin d)."""
    import math
    import f3b
    from openfawe.ground import gs02 as G
    d = float(G.load_gs02_params(f3b.NORWAY).raw["phys_sim"]["wind_direction"])
    return math.atan2(math.sin(d), -math.cos(d))


def unit_offsets(rotation):
    import math
    c, s = math.cos(rotation), math.sin(rotation)
    return {str(n): [-s*u["y"], c*u["y"], 0.0] for n, u in UNITS.items()}


# ----- F4c-L2 and F4c-M1 ------------------------------------------------------------------------------------------------
def l2(out, periods=L1_PERIODS):
    """Two spars with their own OC3 mooring side by side, each against the cloud's F3b-T (2 000 periods, record lines
    without the timing keys; ``results/f3b-5995c975/t-record-lines.json``)."""
    from openfawe.ground.turnkey_units import run_units
    out = Path(out)
    me = str(Path(__file__).resolve()) + ":spar_unit"
    run = run_units({n: (me, dict(periods=periods, out_dir=str(out/f"unit-{n}"), mooring="own", unit=n)) for n in ("1", "2")})
    reference = json.loads((HERE/"results/f3b-5995c975/t-record-lines.json").read_text())
    lines = {n: record_lines_sha(out/f"unit-{n}"/"f3a-records.jsonl.gz") for n in ("1", "2")}
    checks = {n: dict(identical=lines[n][0] == reference["whole"], records=lines[n][1]) for n in lines}
    result = dict(what="OF-0011 rev 6 add 90 F4c-L2: two spars, own moorings, against F3b-T", periods=periods, run=run,
                  reference_whole=reference["whole"], checks=checks,
                  passed=bool(periods == 2000 and all(c["identical"] and c["records"] == periods for c in checks.values())
                              and all(u["status"] == "done" for u in run["units"].values())))
    (out/"f4c-l2.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=result["passed"], checks=checks), indent=1))
    return result


def m1(out, periods=0, design=None):
    """F4c-M1: the two spars on the shared mooring (revision 2's design from DESIGN, M0's receipt), table loads, the
    whole flight (PERIODS 0) or PERIODS periods; P1 and E3 per unit (``f3a.judge_flight``), the rest reported."""
    import f3a
    from openfawe.ground.turnkey_units import run_units
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m0r = json.loads(Path(design or M0_RECEIPT).read_text())
    rotation = wind_rotation()
    offsets = unit_offsets(rotation)
    text = farm_text((m0r["half_length_m"], m0r["clump"]["mass_kg"]), rotation_rad=rotation)
    farm = SharedFarm(text, out/"farm", out/"farm-tensions.jsonl.gz")
    me = str(Path(__file__).resolve()) + ":spar_unit"
    tick = time.time()
    try:
        run = run_units({n: (me, dict(periods=periods, out_dir=str(out/f"unit-{n}"), mooring="shared", unit=n,
                                      offset=offsets[n])) for n in ("1", "2")}, farm)
    finally:
        farm.close()
    judged = {}
    for n in ("1", "2"):
        final_path = out/f"unit-{n}"/"f3a-records.jsonl.gz.final.json"
        final = json.loads(final_path.read_text()) if final_path.exists() else None
        judged[n] = f3a.judge_flight(out/f"unit-{n}", dict(returncode=0 if run["units"][n]["status"] == "done" else 1,
                                                           final=final)) if final else dict(judged_passed=False)
    result = dict(what="OF-0011 rev 6 add 90 F4c-M1: two spars on the shared mooring, table loads", periods=periods,
                  rotation_rad=rotation, offsets_m=offsets, design=m0r.get("clump"), shared_length_m=m0r["shared_length_m"],
                  run=run, judged=judged, held_after_end=farm.held_after_end, wall_s=time.time() - tick, farm_file=text,
                  passed=bool(all(j.get("judged_passed") for j in judged.values())))
    (out/"f4c-m1.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=result["passed"], **{n: dict(P1=j.get("P1", {}).get("passed"), E3=j.get("E3", {}).get("passed"))
                                                       for n, j in judged.items()}), default=str))
    return result


def main(out_dir, argv):
    """The runner's entry (``run_history.py NAME --script docs/tasks/OF-0011-floating20261105/f4c.py MODE [PERIODS]``):
    MODE l2 or m1; writes OUT/history.json."""
    import os
    mode = argv[0] if argv else ""
    periods = int(argv[1]) if len(argv) > 1 else (L1_PERIODS if mode == "l2" else 0)
    package = REPO/"third_party/openfast-v5-hydrodyn-linux"              # node 3: the package of addenda 84-85, as
    from openfawe.floating import openfast_libs as OL                     # node3_f3b.env() gives it (the unit
    if not Path(OL.HYDRODYN_LIBRARY).is_file() and (package/"lib/libhydrodyn_c_binding.so").is_file():   # processes
        os.environ["OPENFAWE_HYDRODYN_LIB"] = str(package/"lib/libhydrodyn_c_binding.so")            # inherit it)
        os.environ["OPENFAWE_PYOPENFAST"] = str(package)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    result = dict(l2=l2, m1=m1)[mode](out, periods)
    history = dict(what=f"OF-0011 rev 6 add 90 F4c-{mode.upper()}", mode=mode, periods=periods, seconds=time.time() - tick,
                   passed=result["passed"], status="complete" if result["passed"] is not None else "failed")
    (out/"history.json").write_text(json.dumps(history, indent=1, default=str) + "\n", encoding="utf-8")
    return history


# ----- F4c-L1 ---------------------------------------------------------------------------------------------------------
def l1(out, periods=L1_PERIODS):
    import f3a
    from openfawe.ground.turnkey_units import run_units
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    builder = me + ":land_unit"

    def unit(tag, speed):
        return (builder, dict(wind_speed=speed, periods=periods, out_file=str(out/f"{tag}.jsonl.gz")))
    runs = {}
    tick = time.time()
    plain = f3a.run_child("plain", out/"f3a-plain.jsonl.gz", f3a.LAND_FULL, periods)
    runs["f3a-plain"] = dict(returncode=plain["returncode"], end=(plain["final"] or {}).get("end"),
                             seconds=plain["seconds"])
    for tag, speed in (("alone-10", 10.0), ("alone-8", 8.0), ("alone-12", 12.0)):
        runs[tag] = run_units({tag: unit(tag, speed)})
    runs["pair-10-10"] = run_units({"pair-10a": unit("pair-10a", 10.0), "pair-10b": unit("pair-10b", 10.0)})
    runs["pair-8-12"] = run_units({"pair-8": unit("pair-8", 8.0), "pair-12": unit("pair-12", 12.0)})
    sha = {p.name.replace(".jsonl.gz", ""): record_lines_sha(p) for p in sorted(out.glob("*.jsonl.gz"))}
    pairs = [("pair-10a", "alone-10"), ("pair-10b", "alone-10"), ("alone-10", "f3a-plain"), ("pair-8", "alone-8"),
             ("pair-12", "alone-12")]
    checks = {f"{a} = {b}": dict(identical=sha[a] == sha[b], records=[sha[a][1], sha[b][1]]) for a, b in pairs}
    ends = {t: (r["units"][u].get("summary") or {}).get("end") for t, r in runs.items() if "units" in r for u in r["units"]}
    complete = all(r["units"][u]["status"] == "done" for r in runs.values() if "units" in r for u in r["units"]) \
        and plain["returncode"] == 0
    distinct = sha["alone-8"][0] != sha["alone-12"][0] != sha["alone-10"][0]
    result = dict(what="OF-0011 rev 6 add 90 F4c-L1: two land units in lockstep, each against its unit alone",
                  periods=periods, records_sha256={k: v[0] for k, v in sha.items()}, checks=checks, ends=ends,
                  runs=runs, wind_speeds_give_distinct_records=distinct, wall_s=time.time() - tick,
                  passed=bool(complete and all(c["identical"] and c["records"][0] == periods for c in checks.values())))
    (out/"f4c-l1.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=result["passed"], checks=checks, distinct=distinct), indent=1))
    return result


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["l1"]:
        l1(a[1], int(a[2]) if len(a) > 2 else L1_PERIODS)
    elif a[:1] == ["m0"]:
        m0(a[1])
    elif a[:1] in (["l2"], ["m1"]):
        dict(l2=l2, m1=m1)[a[0]](a[1], int(a[2]) if len(a) > 2 else (L1_PERIODS if a[0] == "l2" else 0))
    else:
        raise SystemExit(__doc__)
