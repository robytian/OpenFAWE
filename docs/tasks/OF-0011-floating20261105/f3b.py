"""OF-0011 revision 6 addendum 83, F3b: the offshore controller with the OC3 spar of F2-S (``turnkey_base.SparBase``) and
the aircraft, tables, still water.

  f3b.py e OUT_DIR RTEST_OPENFAST_DIR [REFERENCE_SAMPLES]
      F3b-E: F2-S's C-3 run (20 sub-steps, event location) with the platform's arithmetic done by ``SparBase``
      (``run_spar_via_base``: ``f2s.run_spar``'s loop, line for line, with the platform terms through the base); the
      samples are compared bit for bit with addendum 82's ``c3-20.jsonl`` (01cca99b, ``--events``).
  f3b.py t OUT_DIR BUILD RTEST_OPENFAST_DIR [--periods N]
      F3b-T: the whole system for N periods (default 2 000) - Norway parameters, wing serial 05, E4's settings, the
      compiled power system - records, the final summary and the checks of addendum 83 (OUT/f3b-t.json).
  f3b.py flight OUT_DIR BUILD RTEST_OPENFAST_DIR
      F3b-1: the whole flight in one process (the base cannot be resumed), then ``f3a.judge_flight`` (P1, E3, reports);
      OUT/f3b-1.json.

BUILD is the offshore controller library folder (``third_party/makani-controller-linux-full-norway``); a relative path
is taken from the repository. RTEST_OPENFAST_DIR is r-test's ``glue-codes/openfast`` (OC3's input files).
"""
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
G5 = REPO/"docs/tasks/OF-0008-g5control20261006"
for p in (REPO/"src", HERE, G5, REPO/"tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

NORWAY = REPO/"cases/ground/makani_gs02_norway.json"
SERIAL05 = REPO/"cases/aircraft/m600_makani_rigid_body_serial05.json"
E_REFERENCE = REPO.parent/"f2s-01cca99b/c3-20.jsonl"     # addendum 82 result 1 (01cca99b, --events)
CASE_C3 = HERE/"f2m_reference/cases/ma-c-3.txt"
REF_C3 = Path(os.environ.get("OPENFAWE_F3B_REF_C3", str(REPO.parent/"ref-c-3.jsonl")))   # OF-0018 addendum 15


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def static_state():
    """The platform at S-1's static equilibrium (as ``f2s.run_spar``)."""
    import f2s
    import o2
    from openfawe.floating.platform_body import RigidPlatform
    st = json.loads((REPO/"docs/tasks/OF-0011-floating20261105/results"/f2s.RESULTS_S1/"static-f2s-8.75.json").read_text())
    return RigidPlatform.state(np.array([0.0, 0.0, st["dof_values"][0]]),
                               o2.smll_rot_trans(st["dof_values"][1], st["dof_values"][2], 0.0))


# ----- F3b-E ------------------------------------------------------------------------------------------------------------
def run_spar_via_base(case_path, ref_path, out_path, rtest, work, substeps, events=True):
    """``f2s.run_spar`` (not frozen, still water) with the platform's frame, derivative and per-sample work done by a
    ``SparBase`` whose g origin is F2-S's (0, 0, 0)."""
    import f2m_ma as MA
    import f2s
    from openfawe.floating.turnkey_base import SparBase
    from openfawe.ground import gs02 as G
    case = MA.read_ccase(case_path)
    case["g"]["substeps"] = int(substeps)
    header = json.loads(Path(ref_path).read_text().splitlines()[0])
    comp_path = Path(out_path).with_suffix(".components.json")
    comp_path.write_text(json.dumps({key: header[key] for key in ("w_i", "H_i", "c_i", "phi_i")}))
    header["_path"] = str(comp_path)
    g = case["g"]
    dt, m = g["dt"], g["substeps"]
    plat, hd, moor, mp = f2s.spar_model(rtest, work, dt, g["steps"]*dt + 10.0, f2s.GS_CG_ABOVE_DECK)
    xp0 = np.asarray(static_state(), float)
    base = SparBase(plat, hd, moor, xp0, f2s.DECK, origin=np.zeros(3))

    class Rig(MA.CRig):
        def frame(self, xp):
            parts = base.frame_parts(xp)
            self.gs.set_vessel_frame(G.Frame(*parts))
            return [list(map(float, row)) for row in parts[0]]

        def deriv(self, t, x):
            c = self.connections(t, x)
            f_g, _, a_g = c["tether"]
            dxp = base.rates_g(t, np.asarray(x[:13], float), f_g, a_g)
            dxg = self.gs.derivatives(np.array(c["xg"], dtype=float))
            return np.concatenate([dxp, np.asarray(dxg, dtype=float), self.state_vector(c["dx"], c["dv"])])

        def sample(self, k, t, x):
            row = super().sample(k, t, x)
            c = self.connections(t, x)
            f_g, _, a_g = c["tether"]
            F = f2s.P@np.asarray(f_g, float)
            X = f2s.P@np.asarray(a_g, float)
            row.update(platform_tether_force_of=[float(v) for v in F], platform_tether_point_of=[float(v) for v in X])
            return row

    rig = Rig(case, header)
    gs = rig.gs
    gs.init(*g["init"])
    xg0 = np.array(gs.x, dtype=float)
    rig.gsrig.command(0)
    rig.frame(xp0)
    a0, av0 = gs.anchor_pos_vel_ned(xg0)
    if case["t"]["circle"]:
        e = case["t"]["end"]
        e[0:3] = list(np.asarray(e[0:3]) + (np.asarray(a0) - f2s.A0_MAKANI_C))
    L0 = gs.free_length(float(xg0[G.GroundStationV2.THETA]))
    e0, ev0 = rig.end(0.0, xg0, a0, av0)
    pos, vel, *_ = rig.line.init(a0*MA.NED, av0*MA.NED, lambda node_x, node_v: (e0*MA.NED, ev0*MA.NED), L0)
    x = np.concatenate([xp0, xg0, rig.state_vector(pos, vel)])
    lines = [dict(what="F3b-E (OF-0011 rev 6 add 83): F2-S's run with the platform through SparBase", substeps=m,
                  events=bool(events), gs_cg_above_deck=f2s.GS_CG_ABOVE_DECK, anchor0_g=[float(v) for v in a0],
                  mass=mp["mass"], cm=mp["cm"])]
    lines.append(rig.sample(0, 0.0, x))
    h = dt/m
    theta = 13 + G.GroundStationV2.THETA
    first_node = (lambda x_: rig.line.indices(gs.free_length(float(x_[theta]))).start) if events else None
    tick = time.time()
    for k in range(g["steps"]):
        t = k*dt
        rig.gsrig.command(k)
        rig.connections(t, x)
        gs.discrete_update(t)
        base.period_start(t, x[:13])
        for j in range(m):
            x = f2s.sub_step(rig, t + j*h, x, h, first_node)
        d1 = rig.deriv(t + dt, x)[:13]
        base.period_end(t, dt, x[:13], d1)
        lines.append(rig.sample(k + 1, (k + 1)*dt, x))
    hd.end()
    moor.close()
    lines[0]["seconds"] = time.time() - tick
    Path(out_path).write_text("".join(json.dumps(line_) + "\n" for line_ in lines))
    return lines


def judge_e(path, reference=E_REFERENCE):
    a = [json.loads(line) for line in open(path)][1:]
    b = [json.loads(line) for line in open(reference)][1:]
    first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
    same = len(a) == len(b) and first is None
    return dict(check="F3b-E", samples=[len(a), len(b)], bitwise=same, first_difference=first,
                reference=str(reference), reference_sha256=sha(reference), passed=same)


# ----- F3b-T and F3b-1 ----------------------------------------------------------------------------------------------------
def spar_base(rtest, work, t_max, seastate_edit=None, dt=0.01, hold_loads=False, balance=False, hydrodyn_station=None):
    """The F3b base: F2-S's platform at S-1's equilibrium, g origin at its deck point (addendum 83). ``seastate_edit``:
    ``f2s.spar_model``'s option (revision 7 addendum 1, F3d); ``dt``: HydroDyn's step and RdtnDT (revision 7 addendum 4,
    the coupling step; default the period, as before); ``hold_loads``: addendum 9 (G-4), HydroDyn's loads held per period;
    ``hydrodyn_station``: ``f2s.spar_model``'s option (revision 7 addendum 23: the unit's station in the farm)."""
    import f2s
    from openfawe.flight.residual import load_rigid_body
    from openfawe.floating.turnkey_base import SparBase
    plat, hd, moor, mp = f2s.spar_model(rtest, work, dt, t_max, f2s.GS_CG_ABOVE_DECK, seastate_edit=seastate_edit,
                                        **({} if hydrodyn_station is None else dict(hydrodyn_station=hydrodyn_station)))
    return SparBase(plat, hd, moor, static_state(), f2s.DECK, body=load_rigid_body(SERIAL05),
                    **({} if not hold_loads else dict(hold_loads=True)), **({} if not balance else dict(balance=True))), mp


def set_ground_z(api, ground_z):
    """Result 1 of addendum 83: the controller's ``ground_frame.ground_z`` set to the base's through Makani's own
    ``GetSystemParamsUnsafe()`` (Makani's rule: ground_z is the platform model's msl_pos_z_g); the block may differ from
    before only in those 8 bytes, otherwise it raises. The control code does not read it."""
    import ctypes
    whole = ctypes.sizeof(api.SystemParams)
    start = api.SystemParams.ground_frame.offset + api.GroundFrameParams.ground_z.offset
    params = api.GetSystemParamsUnsafe().contents
    address = ctypes.addressof(params)
    before_bytes = ctypes.string_at(address, whole)
    before = float(params.ground_frame.ground_z)
    params.ground_frame.ground_z = float(ground_z)
    after_bytes = ctypes.string_at(address, whole)
    outside = after_bytes[:start] == before_bytes[:start] and after_bytes[start + 8:] == before_bytes[start + 8:]
    value = float(api.GetSystemParams().contents.ground_frame.ground_z)
    if not (outside and value == float(ground_z)):
        raise RuntimeError("addendum 83: setting ground_z changed more than ground_z")
    return dict(offset=start, before=before, after=value, outside_unchanged=outside)


def fly(out, build, rtest, periods):
    """The whole system with the spar for ``periods`` periods (0: to its end); records to OUT/f3a-records.jsonl.gz."""
    import f3a
    import turnkey_checks as TC
    from openfawe.flight.makani_full import load_full_api
    from openfawe.ground import gs02 as G
    from openfawe.ground import turnkey as T
    from test_turnkey import database, rotors
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    build = f3a.resolve(build)
    api = load_full_api(build)
    discs, inertia = rotors()
    params = G.load_gs02_params(NORWAY)
    t_max = (periods or T.END_PERIODS)*T.PERIOD_S + 20.0
    base, mp = spar_base(rtest, out/"work", t_max)
    ground_z = set_ground_z(api, base.ground_z_g_m)
    print("ground_z set: " + json.dumps(ground_z), flush=True)
    messages = []
    original = base.message

    def message(api_, x, sensors):                      # F3b-T: what the controller gets, kept for the check
        msg = original(api_, x, sensors)
        messages.append([float(msg.Xg.x), float(msg.Xg.y), float(msg.Xg.z)])
        return msg
    base.message = message
    kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia, compiled=True), keep_records=False,
              floating=base)
    if periods:
        kw["max_periods"] = int(periods)
    stream = gzip.open(out/"f3a-records.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)
    state = dict(n=0, xg_same=True, first_xg_diff=None)

    def on_record(r):
        if r["k"] < len(messages) and messages[r["k"]] != r["vessel_Xg_m"] and state["first_xg_diff"] is None:
            state["xg_same"], state["first_xg_diff"] = False, r["k"]
        stream.write(json.dumps(r, sort_keys=True) + "\n")
        state["n"] += 1
        if r["k"] % 1000 == 0:
            stream.flush()
            print(f"period {r['k']} mode {r['flight_mode']} {time.strftime('%H:%M:%S')}", flush=True)
    tick = time.time()
    result = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
    stream.close()
    base.hd.end()
    base.moor.close()
    final = dict(end=result["end"], settings=result["settings"], init=result["init"], wall_s=time.time() - tick,
                 records=state["n"], messages=len(messages), message_xg_equals_record=state["xg_same"],
                 first_message_xg_difference=state["first_xg_diff"], ground_z_g_m=base.ground_z_g_m, ground_z_set=ground_z,
                 g_origin_openfast_m=[float(v) for v in base.origin], mass_model=mp)
    (out/"f3a-records.jsonl.gz.final.json").write_text(json.dumps(final, indent=1, default=str) + "\n", encoding="utf-8")
    return final


def displacement(out):
    """Report only: the platform's departure from S-1's state per mode (position m, angles rad from the vessel DCM)."""
    from openfawe.floating.platform_body import RigidPlatform
    x0 = np.asarray(static_state(), float)
    p0, R0, _, _ = RigidPlatform.pose(x0)
    final = json.loads((Path(out)/"f3a-records.jsonl.gz.final.json").read_text())
    names = {int(k): v for k, v in final["settings"]["mode_names"].items()}
    by = {}
    with gzip.open(Path(out)/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            p, R, _, _ = RigidPlatform.pose(np.asarray(r["base_x"], float))
            dp = np.linalg.norm(p - p0)
            dR = R@R0.T
            angle = float(np.arccos(max(-1.0, min(1.0, (np.trace(dR) - 1.0)/2.0))))
            m = names.get(r["flight_mode"], str(r["flight_mode"]))
            row = by.setdefault(m, dict(periods=0, max_position_m=0.0, max_angle_rad=0.0, max_mooring_N=0.0))
            row["periods"] += 1
            row["max_position_m"] = max(row["max_position_m"], float(dp))
            row["max_angle_rad"] = max(row["max_angle_rad"], angle)
            row["max_mooring_N"] = max(row["max_mooring_N"], float(np.linalg.norm(r["mooring_force_N"])))
    return by


def main_t(out, build, rtest, periods=2000):
    import f3a
    start = f3a.commit()
    final = fly(out, build, rtest, periods)
    receipt = dict(what="OF-0011 rev 6 add 83 F3b-T: the spar under the whole system, short window",
                   periods=periods, end=final["end"], records=final["records"], wall_s=final["wall_s"],
                   message_xg_equals_record=final["message_xg_equals_record"],
                   first_message_xg_difference=final["first_message_xg_difference"],
                   ground_z_g_m=final["ground_z_g_m"], ground_z_set=final["ground_z_set"],
                   g_origin_openfast_m=final["g_origin_openfast_m"],
                   platform_by_mode_report_only=displacement(out),
                   library_sha256=sha(f3a.library(f3a.resolve(build))),
                   records_sha256=sha(Path(out)/"f3a-records.jsonl.gz"),
                   inputs_sha256={str(p.relative_to(REPO)): sha(p) for p in (NORWAY, SERIAL05)},
                   code_start=start, code_end=f3a.commit())
    (Path(out)/"f3b-t.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("end", "records", "wall_s", "message_xg_equals_record", "ground_z_g_m")},
                     default=str))
    return receipt


def main_flight(out, build, rtest):
    import f3a
    start = f3a.commit()
    final = fly(out, build, rtest, 0)
    run = dict(returncode=0, final=final)
    judgement = f3a.judge_flight(Path(out), run)
    receipt = dict(what="OF-0011 rev 6 add 83 F3b-1: Norway controller, OC3 spar (F2-S, still water), serial 05, E4's "
                        "settings, compiled power system", end=final["end"], records=final["records"], wall_s=final["wall_s"],
                   judgement=judgement, platform_by_mode_report_only=displacement(out),
                   library_sha256=sha(f3a.library(f3a.resolve(build))), records_sha256=sha(Path(out)/"f3a-records.jsonl.gz"),
                   code_start=start, code_end=f3a.commit())
    (Path(out)/"f3b-1.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(end=final["end"], P1=judgement["P1"]["passed"], E3=judgement["E3"]["passed"]), default=str))
    return receipt


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) in (3, 4) and args[0] == "e":
        out = Path(args[1])
        out.mkdir(parents=True, exist_ok=True)
        run_spar_via_base(CASE_C3, REF_C3, out/"f3b-e.jsonl", args[2], out/"work", 20, events=True)
        verdict = judge_e(out/"f3b-e.jsonl", Path(args[3]) if len(args) == 4 else E_REFERENCE)
        (out/"f3b-e.json").write_text(json.dumps(verdict, indent=1) + "\n")
        print(json.dumps(verdict))
    elif len(args) in (4, 6) and args[0] == "t":
        n = int(args[5]) if len(args) == 6 and args[4] == "--periods" else 2000
        main_t(args[1], args[2], args[3], n)
    elif len(args) == 4 and args[0] == "flight":
        main_flight(args[1], args[2], args[3])
    else:
        raise SystemExit(__doc__)
