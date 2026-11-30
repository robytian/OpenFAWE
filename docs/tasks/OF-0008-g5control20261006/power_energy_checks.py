"""Power-energy contract (plan 3.9a), E1-E4 and the energy account R4 (revision 1 with addenda 1-4; decision 0047): TurnKey with
Makani's stacked power system and the rotors' equation of motion, plant 丙 (blown wing on, no ground contact, uniform
wind), on the cloud's Linux build-a.

usage: power_energy_checks.py OUT --build FULL_BUILD [--parts unit,suite,p5off,p5,flight,judge] [--trial-periods N]
                              [--suite-before CHECKOUT] [--compare-records 丙_RECORDS] [--e2a E2A_HISTORY] [--e2bd E2BD_HISTORY]

  unit    E1: tests.test_turnkey (16) and tests.test_turnkey_vortex (16, plan 3.8a) with the library (unit.json,
          unitv.json); tests.test_makani_power_sys (13) and tests.test_makani_motors (5) (unitp_power.json,
          unitp_motors.json)
  suite   E1: every unit test in ``--suite-before`` (the main line before 3.9a: commit BEFORE_COMMIT) and in this
          checkout, compared test by test (power_unit_compare.py; suite.json)
  p5off   E1: the power system off - the first 4000 periods twice, blown wing off: the records' hash 168e4fbf (part 3's P5)
  p5      E4: the power system on, blown wing on - the first 4000 periods twice: bit-identical records, first node
          activated, the power system in both runs' settings
  flight  E4: the whole flight with the power system on, blown wing on (run-pw.json)
  judge   E2c first (1000 periods re-integrated at h and h/16, bounds of addendum 4, and the recorded next start
          reproduced; E4 is not judged when it fails); E4's P1-P4, P6 (turnkey_checks.criteria) and the power
          read-back (addendum 3 item 7); E3 (per period, from the auxiliaries), E3a, E3b, the exempt periods; the
          interpolated-freestream report, the stiff-branch reruns, the energy account R4, Makani's power scores,
          the side-by-side with 丙's judged flight (``--compare-records``; report, required), the crosswind loops of
          this flight one by one (report); the E2 receipts (``--e2a``, ``--e2bd``: E2a's and E2b/E2d's history.json,
          passed, not a trial, this commit, clean; addendum 3 item 9, review P39D-01) -> judgement-power.json

``--trial-periods`` shortens the flights (development; judged as nothing). The receipts' provenance is turnkey_checks'.
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parent
REPO = TASK.parents[2]
sys.path.insert(0, str(REPO/"src"))
sys.path.insert(0, str(TASK))

import turnkey_checks as tk  # noqa: E402

UNIT_TESTS_POWER, UNIT_TESTS_MOTORS, UNIT_TESTS_VORTEX = 13, 5, 16   # test_makani_power_sys, test_makani_motors, test_turnkey_vortex
# The main line's commit that plan 3.9a's code was written on (bfb59ab's parent): E1's "before" (addendum 3 item 6, P39D-07).
BEFORE_COMMIT = "93d996f829df0d372bc6dc55aa5c5dd1742f82ea"
MAKANI_COMMIT = "1d66923243f73a69cddda52082fd5415907afc99"      # the snapshot the transcriptions follow (addendum 8 item 3)
P5_OFF_REFERENCE = "168e4fbf37343b9f4147d62fdf5ce36b935a425214c294d27da6e2ad08699dc1"
E2C_SAMPLES, E2C_DIVISOR = 1000, 16
E2C_BOUND_SPEED, E2C_BOUND_VOLTAGE, E2C_BOUND_ENERGY_REL, E2C_BOUND_ENERGY_ABS = 2e-4, 1e-3, 1e-6, 1e-6   # addendum 4 (decision 0047)
E3_REL, E3_ABS, E3A_REL, E3B_REL, E3B_ABS = 1e-9, 1e-9, 1e-12, 1e-6, 1e-6
PERIOD_S = 0.01


def same_bits(a, b):
    """Bit for bit (+0 and -0 differ, a NaN equals the same NaN): the "bit-identical" of the contract (review P39D-06)."""
    a, b = list(a), list(b)
    return len(a) == len(b) and all(struct.pack("<d", float(x)) == struct.pack("<d", float(y)) for x, y in zip(a, b))


def lf_sha256(path):
    digest = hashlib.sha256()
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if line:
                digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


def stream(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


# ------------------------------------------------------------------------------------------------------------- parts
def unit_parts(out, build):
    a = tk.unit_part(out, build, "tests.test_turnkey", "unit", tk.UNIT_TESTS)
    v = tk.unit_part(out, build, "tests.test_turnkey_vortex", "unitv", UNIT_TESTS_VORTEX)
    b_power = tk.unit_part(out, build, "tests.test_makani_power_sys", "unitp_power", UNIT_TESTS_POWER)
    b_motor = tk.unit_part(out, build, "tests.test_makani_motors", "unitp_motors", UNIT_TESTS_MOTORS)
    return dict(unit=a["passed"], unitv=v["passed"], unitp=bool(b_power["passed"] and b_motor["passed"]))


def suite_part(out, build, before):
    import power_unit_compare as uc
    return uc.main([str(out/"suite.json"), "--before", str(before), "--after", str(REPO), "--build", str(build)])


def p5_pair(out, build, tag, *, blown, power):
    runs = [tk.run_flight(out, f"{tag}{s}", build, blown=blown, max_periods=tk.P5_PERIODS, trial=False, power=power) for s in "ab"]
    paths = [out/f"{tag}{s}-records.jsonl" for s in "ab"]
    hashes = [lf_sha256(p) if p.exists() else None for p in paths]
    lines = [p.read_text(encoding="utf-8").splitlines() if p.exists() else [] for p in paths]
    ended = all(r["final"] is not None and r["final"]["end"]["reason"] == "max_periods" and r["returncode"] == 0 for r in runs)
    with_power = [bool(r["final"] is not None and "power_system" in r["final"]["settings"]) for r in runs]
    first_node = next((json.loads(x)["k"] for x in lines[0] if json.loads(x)["start_index_end"] < 19), None)
    receipt = dict(tag=tag, blown_wing=blown, power_system=power, records_lf_sha256=hashes, periods=[len(x) for x in lines],
                   both_ended=ended, first_node_activation_period=first_node, power_system_in_settings=with_power,
                   provenance_start=runs[0]["provenance_start"], provenance=runs[1]["provenance"])
    receipt["same"] = bool(ended and hashes[0] == hashes[1] and hashes[0] is not None and len(lines[0]) == tk.P5_PERIODS
                           and all(w == power for w in with_power))
    (out/f"{tag}.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


# --------------------------------------------------------------------------------------------------------- judgement
def power_config():
    from openfawe.rotor.actuator_disc import load_rotor_inertia, load_rotor_set
    from openfawe.rotor.table import RotorTable
    discs = load_rotor_set(tk.ROTOR_SET, RotorTable.from_makani_json(tk.ROTOR_TABLE))
    return tk.power_system_config(discs, load_rotor_inertia(tk.ROTOR_SET)), discs


def e3_period(r):
    """E3 (auxiliaries), E3b (states) for one record; returns (e3 residual, e3 scale, e3b residual)."""
    losses = r["power_resistive_J"] + r["power_speed_loss_J"] + r["power_hysteresis_J"] + r["power_controller_J"]
    aero = 0.0
    for v in r["power_aero_applied_J"]:
        aero += v
    flows = aero + losses - r["power_ground_energy_J"] - r["power_tether_loss_J"]
    scale = (abs(r["power_resistive_J"]) + abs(r["power_speed_loss_J"]) + abs(r["power_hysteresis_J"]) + abs(r["power_controller_J"])
             + sum(abs(v) for v in r["power_aero_applied_J"]) + abs(r["power_ground_energy_J"]) + abs(r["power_tether_loss_J"])
             + abs(r["power_storage_integral_J"]))
    e3 = r["power_storage_integral_J"] - flows
    e3b = (r["power_stored_energy_end_J"] - r["power_stored_energy_start_J"]) - r["power_storage_integral_J"]
    return e3, scale, e3b


def replay(cfg, discs, density, r, sub_step_s, *, next_freestream=None):
    """E2c: one recorded period integrated again from its recorded start and inputs (no rerun: the sub-step given)."""
    from openfawe.power import makani_power_sys as mps
    system = mps.StackedPowerSystem(cfg)
    system.x = list(r["power_state_start"])
    system.rl_upper, system.rl_lower = list(r["power_rate_limited_upper_rad_s"]), list(r["power_rate_limited_lower_rad_s"])
    v0 = r["power_freestream_m_s"]
    tables = [d.table for d in discs]
    if next_freestream is None:
        fn = lambda i, s: tables[i].power_W(s, v0[i], density)
        return mps.integrate_period(system, r["t"], r["power_torque_cmd_Nm"], fn, sub_step_s=sub_step_s, allow_rerun=False)
    v1 = next_freestream
    fn = lambda i, s, tau: tables[i].power_W(s, v0[i] + (v1[i] - v0[i])*(tau/PERIOD_S), density)
    return mps.integrate_period(system, r["t"], r["power_torque_cmd_Nm"], fn, sub_step_s=sub_step_s, allow_rerun=False,
                                time_aware=True)


def power_scores(rows):
    """Makani's power scoring functions (lib/python/batch_sim/scoring_functions/power.py), on the period-start values;
    a report (E4): consumed and generated maxima, the 1 s rate of change, the 30-minute breaker current, the crosswind
    mean ground and kite power over whole loops (and without the first four)."""
    import numpy as np
    vg = np.array([r["power_ground_voltage_V"] for r in rows])
    current = np.array([r["power_tether_current_A"] for r in rows])
    power = vg*current/1e3
    window = int(1.0/PERIOD_S)
    slope = np.abs(power[:-window] - power[window:])/(window*PERIOD_S) if len(power) > window else np.array([float("nan")])
    try:
        from scipy import signal
        b, a = signal.butter(1, 1.0/(30.0*60.0)/50.0)
        breaker = float(np.max(np.sqrt(signal.lfilter(b, a, np.square(vg*current/(480.0*np.sqrt(3)*6.0))))))
    except ImportError:
        breaker = None
    cw = [r for r in rows if r.get("controller_flight_mode") == 7]          # kFlightModeCrosswindNormal
    out = dict(power_consumed_max_kW=float(-np.min(power)), power_generated_max_kW=float(np.max(power)),
               power_slope_max_kW_s=float(np.max(slope)), current_breaker_max_A=breaker)
    if cw:
        kite = np.array([sum(r["power_block_voltage_V"])*r["power_tether_current_A"] for r in cw])
        ground = np.array([r["power_ground_voltage_V"]*r["power_tether_current_A"] for r in cw])
        loops = loop_starts(cw)
        out.update(crosswind_loops=len(loops))
        if len(loops) >= 2:
            out.update(crosswind_ground_power_mean_W=float(np.mean(ground[loops[0]:loops[-1]])),
                       crosswind_kite_power_mean_W=float(np.mean(kite[loops[0]:loops[-1]])))
        if len(loops) >= 6:
            out.update(crosswind_stable_ground_power_mean_W=float(np.mean(ground[loops[4]:loops[-1]])),
                       crosswind_stable_kite_power_mean_W=float(np.mean(kite[loops[4]:loops[-1]])))
    return out


def loop_starts(cw):
    """The indices in ``cw`` (crosswind records in order) where a loop starts: the loop angle wraps from below 0.5 rad
    to above 2 pi - 0.5, at least 5 s after the last start (as Makani's power scores count loops)."""
    angle, t = [r["power_cw_loop_angle"] for r in cw], [r["t"] for r in cw]
    loops, last = [], None
    for i in range(1, len(angle)):
        if angle[i] > 2*math.pi - 0.5 and angle[i - 1] < 0.5:
            if not last or t[i] - last > 5.0:
                loops.append(i)
                last = t[i]
    return loops


def per_loop(rows):
    """Report (R3 "per loop", review P39D-09): each whole crosswind loop of this flight - duration, bridle tension (mean,
    max), the table's shaft power, the ground and kite electrical power (means). 丙's flight without the power system
    records no loop angle, so the per-loop values are this flight's only; per mode both stand side by side."""
    cw = [r for r in rows if r.get("controller_flight_mode") == 7]
    starts = loop_starts(cw) if cw else []
    out = []
    for a, b in zip(starts, starts[1:]):
        part = cw[a:b]
        n = len(part)
        out.append(dict(start_t=part[0]["t"], duration_s=n*PERIOD_S, tension_mean_kN=sum(r["tension_bridle_N"] for r in part)/n/1e3,
                        tension_max_kN=max(r["tension_bridle_N"] for r in part)/1e3,
                        shaft_power_mean_kW=sum(r["shaft_power_W"] for r in part)/n/1e3,
                        ground_power_mean_kW=sum(r["power_ground_voltage_V"]*r["power_tether_current_A"] for r in part)/n/1e3,
                        kite_power_mean_kW=sum(sum(r["power_block_voltage_V"])*r["power_tether_current_A"] for r in part)/n/1e3))
    return out


def crash_files_match(out, tag, receipt):
    """``turnkey_checks.flight_files_match`` for a flight that left no final file (addendum 9 item 1): the records file is
    the receipt's; a tail file that was never written (a crash before the first tail, period 100) is consistent with a
    receipt that has no tail hash."""
    problems = []
    records = out/f"{tag}-records.jsonl"
    if receipt.get("records_sha256") is None or not records.exists() or tk.sha(records) != receipt["records_sha256"]:
        problems.append(f"{tag}: the records file is not the one of its receipt")
    tail, stored = out/f"{tag}-tail.json", receipt.get("tail_sha256")
    if not (stored is None and not tail.exists()) and (stored is None or not tail.exists() or tk.sha(tail) != stored):
        problems.append(f"{tag}: the tail file is not the one of its receipt")
    return problems


def e2_receipt(path, own, kind):
    """An E2 history.json (addendum 3 item 9, review P39D-01): it must exist, have passed, not be a trial, and come from
    this commit with a clean tree. Returns (summary, reasons)."""
    reasons = []
    if path is None or not Path(path).exists():
        return None, [f"missing receipt: {kind} (--{kind.lower()})"]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    repo = data.get("repository") or {}
    if data.get("trial"):
        reasons.append(f"{kind} is a trial")
    if repo.get("git_commit") != own.get("git_commit"):
        reasons.append(f"{kind} is from another commit ({repo.get('git_commit')})")
    if not repo.get("tree_clean"):
        reasons.append(f"{kind}: tree not clean")
    summary = dict(path=str(path), sha256=tk.sha(path), passed=data.get("passed"), trial=bool(data.get("trial")),
                   git_commit=repo.get("git_commit"), tree_clean=repo.get("tree_clean"), makani_commit=data.get("makani_commit"))
    if kind == "E2bd":
        summary.update(E2b=(data.get("E2b") or {}).get("passed"), E2d=(data.get("E2d") or {}).get("passed"))
    return summary, reasons


def judge(out, build, args):
    own = tk.provenance(build)
    files = dict(unit=out/"unit.json", unitv=out/"unitv.json", unitp_power=out/"unitp_power.json", unitp_motors=out/"unitp_motors.json",
                 p5off=out/"p5off.json", p5=out/"p5.json", flight=out/"run-pw.json")
    receipts = {k: json.loads(f.read_text(encoding="utf-8")) for k, f in files.items() if f.exists()}
    suite = json.loads((out/"suite.json").read_text(encoding="utf-8")) if (out/"suite.json").exists() else None
    reasons = [f"missing receipt: {k}" for k in files if k not in receipts] + ([] if suite else ["missing receipt: suite"])
    reasons += tk.judgeable({k: v for k, v in receipts.items()}, own)
    if suite is not None:                                # its own two checkouts; the later one must be this one
        later = (suite.get("runs") or {}).get("after") or {}
        earlier = (suite.get("runs") or {}).get("before") or {}
        for key in ("provenance_start", "provenance"):
            if (later.get(key) or {}).get("git_commit") != own.get("git_commit"):
                reasons.append(f"suite: the later checkout's {key} is not this commit")
            if (earlier.get(key) or {}).get("git_commit") != BEFORE_COMMIT:                   # review P39D-07
                reasons.append(f"suite: the earlier checkout's {key} is not {BEFORE_COMMIT[:12]}")
        if suite.get("library_sha256") != own.get("library_sha256"):
            reasons.append("suite: another library")
    e2 = {}
    for kind, path in (("E2a", getattr(args, "e2a", None)), ("E2bd", getattr(args, "e2bd", None))):
        e2[kind], more = e2_receipt(path, own, kind)
        reasons += more
    if not getattr(args, "compare_records", None) or not Path(args.compare_records).exists():
        reasons.append("missing --compare-records or its file (R3's side-by-side report with 丙; addendum 9 item 2)")
    for kind, summary in e2.items():                     # addendum 8 item 3: Makani's snapshot
        if summary and summary.get("makani_commit") != MAKANI_COMMIT:
            reasons.append(f"{kind}: Makani commit {summary.get('makani_commit')} is not {MAKANI_COMMIT[:7]}")
    j = dict(what="power-energy contract E1-E4 and R4 (power_energy_checks.py; revision 1 with addenda 1-4, 6, 8 and 9)", provenance=own,
             inputs={k: tk.sha(f) for k, f in list(files.items()) + [("suite", out/"suite.json")] if f.exists()})
    j["inputs"].update({k: v["sha256"] for k, v in e2.items() if v})
    if getattr(args, "compare_records", None) and Path(args.compare_records).exists():
        j["inputs"]["compare_records"] = tk.sha(Path(args.compare_records))
    j["E2"] = dict(e2, passed=bool(all(v and v["passed"] is True for v in e2.values())))
    p5off = receipts.get("p5off") or {}
    j["E1"] = dict(unit=bool((receipts.get("unit") or {}).get("passed")), unitv=bool((receipts.get("unitv") or {}).get("passed")),
                   suite=dict(passed=bool((suite or {}).get("passed")), tests=(suite or {}).get("tests"),
                              differing=(suite or {}).get("differing"), missing=(suite or {}).get("missing"),
                              new_not_ok=(suite or {}).get("new_not_ok")),
                   p5off=dict(hashes=p5off.get("records_lf_sha256"), reference=P5_OFF_REFERENCE,
                              passed=bool(p5off.get("same") and (p5off.get("records_lf_sha256") or [None])[0] == P5_OFF_REFERENCE)))
    j["E1"]["passed"] = bool(j["E1"]["unit"] and j["E1"]["unitv"] and j["E1"]["suite"]["passed"] and j["E1"]["p5off"]["passed"])
    j["unitp"] = bool((receipts.get("unitp_power") or {}).get("passed") and (receipts.get("unitp_motors") or {}).get("passed"))
    p5 = receipts.get("p5") or {}
    j["E4_determinism"] = dict(p5, passed=bool(p5.get("same") and p5.get("power_system") and p5.get("first_node_activation_period") is not None
                                               and p5.get("power_system_in_settings") == [True, True]))
    flight = receipts.get("flight")
    if flight is None:
        reasons.append("the flight left no receipt")
    elif flight.get("final") is None:                    # addendum 8 item 1: a crash is P1 not passing, still judgeable
        reasons += crash_files_match(out, "pw", flight)
        if not flight.get("power_system") or not flight.get("blown_wing") or flight.get("tether_ground_contact"):
            reasons.append("run-pw.json is not the power-system flight of plant 丙")
        records = tk.flight_records(out, "pw") if (out/"pw-records.jsonl").exists() else []
        crit = tk.criteria(flight, records, None)
        del records
        j["E4"] = dict(P1=(crit.get("P1") or {}).get("passed"), P2=None, P3=None, P4=None, P6=None, power_read_back=None)
        j["E4_detail"] = dict(P1=crit.get("P1"), P2_to_P7=crit.get("P2_to_P7"),
                              note="the flight ended without its final file: E2c, E3 and the energy account have no settings and are not computed")
    else:
        reasons += tk.flight_files_match(out, "pw", flight)
        if not flight.get("power_system") or not flight.get("blown_wing") or flight.get("tether_ground_contact"):
            reasons.append("run-pw.json is not the power-system flight of plant 丙")
        if "power_system" not in flight["final"]["settings"]:
            reasons.append("the flight's settings have no power system")
        settings = flight["final"]["settings"]
        j.update(check_power_records(out, settings, args))          # E2c first: E4 is judged only when it passes
        if j["E2c"]["passed"]:
            records = tk.flight_records(out, "pw")
            crit = tk.criteria(flight, records, settings)
            j["E4"] = {c: (crit.get(c) or {}).get("passed") for c in ("P1", "P2", "P3", "P4", "P6")}
            j["E4"]["power_read_back"] = j["power_read_back"]["passed"]
            j["E4_reports"] = dict(P7=crit.get("P7"), by_mode=(crit.get("reports") or {}).get("by_mode"), end=flight["final"]["end"],
                                   K3_read_back_note="turnkey_scoring.wiring_checks expects the rate-limited speeds as the rotor speeds, "
                                                     "which the power system replaces; its thrust-coefficient and flap checks are in the "
                                                     "power read-back")
            del records
        else:
            j["E4"] = "not judged: E2c did not pass (revision 1 addendum 1 item 5, addendum 3 item 2)"
        if getattr(args, "compare_records", None):
            try:                                         # report only (addendum 8 item 1)
                j["side_by_side_report"] = side_by_side(out/"pw-records.jsonl", Path(args.compare_records), settings)
            except Exception as error:                   # noqa: BLE001
                j["side_by_side_report"] = dict(error=f"{type(error).__name__}: {str(error)[:300]}")
    j["reasons"] = reasons
    j["judgeable"] = bool(not reasons)
    if j["judgeable"]:
        e4 = j.get("E4")
        j["passed"] = bool(j["E1"]["passed"] and j["E2"]["passed"] and j["unitp"] and j["E4_determinism"]["passed"] and isinstance(e4, dict)
                           and all(v is True for v in e4.values())
                           and all((j.get(k) or {}).get("passed") is True for k in ("E3", "E3a", "E3b", "exempt", "E2c")))
    else:
        j["passed"] = None
    (out/"judgement-power.json").write_text(json.dumps(j, indent=1, default=str) + "\n", encoding="utf-8")
    return j


def side_by_side(power_path, reference_path, settings):
    """Report (revision 1 R3, E4; addendum 3 item 8): per controller mode, this flight against 丙's judged flight without
    the power system - duration, bridle tension (mean, max), the table's shaft power (mean), the largest rotor speed."""
    names = {int(k): v for k, v in settings["mode_names"].items()}

    def summary(path):
        out = {}
        for r in stream(path):
            mode = names.get(r["controller_flight_mode"], str(r["controller_flight_mode"]))
            a = out.setdefault(mode, dict(periods=0, tension_sum_N=0.0, tension_max_N=0.0, shaft_power_sum_W=0.0, rotor_speed_max_rad_s=0.0))
            a["periods"] += 1
            a["tension_sum_N"] += r["tension_bridle_N"]
            a["tension_max_N"] = max(a["tension_max_N"], r["tension_bridle_N"])
            a["shaft_power_sum_W"] += sum(r["rotor_power_W"])
            a["rotor_speed_max_rad_s"] = max([a["rotor_speed_max_rad_s"]] + [abs(v) for v in r["rotor_omega_rad_s"]])
        return {m: dict(duration_s=a["periods"]*PERIOD_S, tension_mean_kN=a["tension_sum_N"]/a["periods"]/1e3,
                        tension_max_kN=a["tension_max_N"]/1e3, shaft_power_mean_kW=a["shaft_power_sum_W"]/a["periods"]/1e3,
                        rotor_speed_max_rad_s=a["rotor_speed_max_rad_s"]) for m, a in out.items()}
    mine, theirs = summary(power_path), summary(reference_path)
    return dict(reference=str(reference_path), reference_sha256=tk.sha(reference_path),
                modes={m: dict(power_system=mine.get(m), plant_丙=theirs.get(m)) for m in list(mine) + [m for m in theirs if m not in mine]})


def power_read_back(r, previous, pushed, cfg, settings, servo, flap_command, coefficient, problems):
    """Addendum 3 item 7 for one record (P39C-05): the period-start state is the previous period's end state; the held
    freestream is the plant's; the rate limiter's inputs and the torque commands come from the messages pushed two and
    one periods before (zero at the start), the pushed message is the controller's output converted; the rate-limited
    commands follow RateLimit; the rotor speeds are the state's; the thrust coefficient and the flaps as K3 (wiring_checks)."""
    from openfawe.power import makani_power_sys as mps
    k = r["k"]

    def bad(text):
        if len(problems) < 20:
            problems.append(f"period {k}: {text}")
        elif len(problems) == 20:
            problems.append("more disagreements not listed")
    expected_start = previous["power_state_end"] if previous is not None else mps.StackedPowerSystem(cfg).x
    if not same_bits(r["power_state_start"], expected_start):
        bad("the power system's start state is not the previous end state")
    if not same_bits(r["power_freestream_m_s"], r["rotor_axial_freestream_m_s"]):
        bad("the held freestream is not the plant's axial freestream")
    for_rate = pushed[-2] if len(pushed) >= 2 else mps.ZERO_MESSAGE
    for_torque = pushed[-1] if pushed else mps.ZERO_MESSAGE
    if r["power_message_for_rate"] != for_rate or r["power_message_for_torque"] != for_torque:
        bad("the messages in use are not those pushed two and one periods before")
    up, lo, _ = mps.rotor_commands(for_rate, cfg)
    _, _, tq = mps.rotor_commands(for_torque, cfg)
    if r["power_speed_cmd_upper_rad_s"] != up or r["power_speed_cmd_lower_rad_s"] != lo or r["power_torque_cmd_Nm"] != tq:
        bad("the rate limiter's inputs or the torque commands are not the messages'")
    run = bool(r["run_motors"] and not r["stop_motors"])
    message = mps.convert_rotors(r["rotor_command_rad_s"], r["power_controller_lower_rad_s"], r["power_controller_torque_Nm"], cfg, run)
    if r["power_message_pushed"] != message:
        bad("the pushed message is not the controller's output converted")
    if previous is None:
        rl_up = [mps.rate_limit(up[i], -cfg.sim.omega_cmd_rate_limit, cfg.sim.omega_cmd_rate_limit, r["t"] + mps.DBL_MAX, 0.0) for i in range(8)]
        rl_lo = [mps.rate_limit(lo[i], -cfg.sim.omega_cmd_rate_limit, cfg.sim.omega_cmd_rate_limit, r["t"] + mps.DBL_MAX, 0.0) for i in range(8)]
    else:
        ts = r["t"] - previous["t"]
        rl_up = [mps.rate_limit(up[i], -cfg.sim.omega_cmd_rate_limit, cfg.sim.omega_cmd_rate_limit, ts, previous["power_rate_limited_upper_rad_s"][i])
                 for i in range(8)]
        rl_lo = [mps.rate_limit(lo[i], -cfg.sim.omega_cmd_rate_limit, cfg.sim.omega_cmd_rate_limit, ts, previous["power_rate_limited_lower_rad_s"][i])
                 for i in range(8)]
    if r["power_rate_limited_upper_rad_s"] != rl_up or r["power_rate_limited_lower_rad_s"] != rl_lo:
        bad("the rate-limited commands do not follow RateLimit")
    if r["rotor_omega_rad_s"] != [r["power_state_start"][mps.OMEGA0 + i]*float(cfg.dirs[i]) for i in range(8)]:
        bad("the rotor speeds are not the state's AngularSpeed")
    if not math.isclose(r["thrust_coeff_used"], coefficient, rel_tol=1e-12, abs_tol=1e-15):
        bad(f"thrust coefficient {r['thrust_coeff_used']!r} is not {coefficient!r}")
    if list(r["flaps_acting_rad"]) != list(servo.flaps_rad):
        bad("the flap angles are not the servo model's state")
    density, areas = float(settings["density_kg_m3"]), settings["rotor_area_m2"]
    next_coefficient = sum(t/(0.5*density*a*max(abs(v), 30.0)**2) for t, v, a in
                           zip(r["rotor_thrust_N"], r["rotor_axial_freestream_m_s"], areas))/len(areas)
    return next_coefficient


def shielded(fn, *args):
    """A report-only part (addendum 9 item 3): an exception is recorded, not raised."""
    try:
        return fn(*args)
    except Exception as error:                           # noqa: BLE001
        return dict(error=f"{type(error).__name__}: {str(error)[:300]}")


def count_records(path):
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def check_power_records(out, settings, args):
    import numpy as np
    from openfawe.flight.makani_interface import ServoReference
    from openfawe.power import makani_power_sys as mps
    cfg, discs = power_config()
    density = float(settings["density_kg_m3"])
    path = out/"pw-records.jsonl"
    total = count_records(path)
    picks = set(int(round(i*(total - 2)/(E2C_SAMPLES - 1))) for i in range(E2C_SAMPLES)) if total > 2 else set()
    e3 = dict(worst_over_bound=0.0, worst_period=None, failing=0)
    e3a = dict(worst=0.0, worst_period=None)
    e3b = dict(worst_over_bound=0.0, worst_period=None, failing=0, largest_abs_J=0.0)
    exempt, reruns, stiff = [], [], 0
    rerun_branches = dict(low_current=0, saturated=0)          # reruns whose first attempt met each branch (P39D-03)
    min_voltage = (float("inf"), None)
    e2c = dict(samples=0, failing=0, worst_speed=0.0, worst_voltage=0.0, worst_energy_over_bound=0.0, reproduced_next_start=0,
               first_failures=[])
    split = dict(samples=0, worst_speed=0.0, worst_voltage=0.0, worst_energy_J=0.0)
    account, rows_for_scores = {}, []
    previous, pushed, problems = None, [], []
    servo, flap_command, coefficient = ServoReference(np.zeros(8)), np.zeros(8), 0.0
    names = {int(k): v for k, v in settings["mode_names"].items()}
    drum_radius = float(json.loads(tk.PARAMS.read_text(encoding="utf-8"))["ground_station"]["gs02"]["drum_radius"])
    stored = dict(start=None, end=None)
    for index, r in enumerate(stream(path)):
        k = r["k"]
        if k != index:
            problems.append(f"record {index} is period {k}")
            break
        if previous is not None and previous["k"] in picks:
            check_e2c(cfg, discs, density, previous, r, e2c, split)
        coefficient = power_read_back(r, previous, pushed, cfg, settings, servo, flap_command, coefficient, problems)
        servo.step(flap_command, PERIOD_S)
        flap_command = np.asarray(r["flaps_command_rad"], dtype=float)
        pushed = (pushed + [r["power_message_pushed"]])[-2:]
        e3_res, scale, e3b_res = e3_period(r)
        ratio = abs(e3_res)/(E3_REL*scale + E3_ABS)
        if ratio > e3["worst_over_bound"]:
            e3["worst_over_bound"], e3["worst_period"] = ratio, k
        e3["failing"] += int(ratio > 1.0)
        if r["power_e3a_worst"] > e3a["worst"]:
            e3a["worst"], e3a["worst_period"] = r["power_e3a_worst"], k
        ratio_b = abs(e3b_res)/(E3B_REL*scale + E3B_ABS)
        if ratio_b > e3b["worst_over_bound"]:
            e3b["worst_over_bound"], e3b["worst_period"] = ratio_b, k
        e3b["failing"] += int(ratio_b > 1.0)
        e3b["largest_abs_J"] = max(e3b["largest_abs_J"], abs(e3b_res))
        if r["power_low_voltage_stages"] > 0:
            exempt.append(k)
        if r["power_rerun"]:
            reruns.append(k)
            for key, field in (("low_current", "power_first_attempt_low_current_stages"), ("saturated", "power_first_attempt_saturated_stages")):
                rerun_branches[key] += int(r[field] > 0)
        stiff += int(r["power_stiff_stages"] > 0)
        if r["power_min_block_voltage_V"] < min_voltage[0]:
            min_voltage = (r["power_min_block_voltage_V"], k)
        mode = names.get(r["controller_flight_mode"], str(r["controller_flight_mode"]))
        a = account.setdefault(mode, dict(periods=0, table_shaft_J=0.0, aero_applied_J=0.0, motor_electrical_J=0.0, motor_mechanical_J=0.0,
                                          wing_J=0.0, ground_J=0.0, tether_loss_J=0.0, resistive_J=0.0, speed_loss_J=0.0, hysteresis_J=0.0,
                                          controller_J=0.0, conduction_J=0.0, factor_1_5_extra_J=0.0, drum_mechanical_J=0.0))
        a["periods"] += 1
        a["table_shaft_J"] += sum(r["rotor_power_W"])*PERIOD_S
        a["aero_applied_J"] += sum(r["power_aero_applied_J"])
        a["motor_electrical_J"] += sum(r["power_electrical_J"])
        a["motor_mechanical_J"] += sum(r["power_mechanical_J"])
        a["ground_J"] += r["power_ground_energy_J"]
        a["tether_loss_J"] += r["power_tether_loss_J"]
        a["wing_J"] += r["power_ground_energy_J"] + r["power_tether_loss_J"]          # V_wing I = V_g I + I^2 R
        for key, field in (("resistive_J", "power_resistive_J"), ("speed_loss_J", "power_speed_loss_J"), ("hysteresis_J", "power_hysteresis_J"),
                           ("controller_J", "power_controller_J"), ("conduction_J", "power_conduction_J")):
            a[key] += r[field]
        a["factor_1_5_extra_J"] += -0.5*r["power_peak_current_sq_A2s"]*(cfg.motor.Rs + cfg.motor.rds_on)
        a["drum_mechanical_J"] += r["tension_anchor_N"]*drum_radius*r["drum_omega"]*PERIOD_S
        rows_for_scores.append(dict(t=r["t"], controller_flight_mode=r["controller_flight_mode"], power_ground_voltage_V=r["power_ground_voltage_V"],
                                    power_tether_current_A=r["power_tether_current_A"], power_block_voltage_V=r["power_block_voltage_V"],
                                    power_cw_loop_angle=r["power_cw_loop_angle"], tension_bridle_N=r["tension_bridle_N"],
                                    shaft_power_W=sum(r["rotor_power_W"])))
        if k == 0:
            stored["start"] = dict(total_J=r["power_stored_energy_start_J"], rotors_J=r["power_stored_rotor_start_J"],
                                   capacitors_J=r["power_stored_capacitor_start_J"])
        stored["end"] = dict(total_J=r["power_stored_energy_end_J"], rotors_J=r["power_stored_rotor_end_J"],
                             capacitors_J=r["power_stored_capacitor_end_J"])
        previous = r
    whole = {key: sum(a[key] for a in account.values()) for key in next(iter(account.values())) if key != "periods"} if account else {}
    duration = sum(a["periods"] for a in account.values())*PERIOD_S
    report = dict(by_mode=account, whole=whole, duration_s=duration, stored_start=stored["start"], stored_end=stored["end"],
                  net_ground_energy_J=whole.get("ground_J"), net_mean_ground_power_W=whole.get("ground_J", 0.0)/duration if duration else None,
                  signs="energies as integrated: positive ground energy V_g I = power delivered to the ground (I positive when the "
                        "wing's voltage exceeds the ground's); drum_mechanical_J = T_anchor r omega_drum dt, positive when the tether "
                        "does work on the drum (our estimate, choice 6)",
                  makani_power_curve="pending: needs 'The Energy Kite' (the owner's download, R1 item (3)); no comparison data yet",
                  note="from the perch (period 0) to the flight's last period; the last stretch back onto the perch is not flown and "
                       "not counted (choice 5)")
    e2c_passed = bool(e2c["samples"] >= min(E2C_SAMPLES, max(total - 1, 0)) and e2c["failing"] == 0
                      and e2c["reproduced_next_start"] == e2c["samples"] and e2c["samples"] > 0)
    return dict(E2c=dict(e2c, divisor=E2C_DIVISOR,
                         bounds=dict(speed_rad_s=E2C_BOUND_SPEED, voltage_V=E2C_BOUND_VOLTAGE,
                                     energy=f"{E2C_BOUND_ENERGY_REL} x |E| + {E2C_BOUND_ENERGY_ABS} J"), passed=e2c_passed),
                power_read_back=dict(problems=problems, periods=total, passed=not problems),
                E3=dict(e3, bound=f"{E3_REL} x sum|terms| + {E3_ABS} J", passed=e3["failing"] == 0 and not exempt),
                E3a=dict(e3a, bound=E3A_REL, passed=e3a["worst"] <= E3A_REL),
                E3b=dict(e3b, bound=f"{E3B_REL} x sum|terms| + {E3B_ABS} J", passed=e3b["failing"] == 0),
                exempt=dict(periods=len(exempt), first=exempt[:10], passed=not exempt),
                stiff=dict(periods_with_stiff_stages=stiff, reruns=len(reruns), first_reruns=reruns[:10], lowest_block_voltage=list(min_voltage),
                           rerun_branches=rerun_branches),
                E2c_interpolated_freestream_report=split, account=report,
                makani_power_scores=shielded(power_scores, rows_for_scores) if rows_for_scores else None,
                per_loop_report=shielded(per_loop, rows_for_scores))


def check_e2c(cfg, discs, density, r, following, e2c, split):
    from openfawe.power import makani_power_sys as mps
    h = r["power_sub_step_s"]                            # a rerun period: its own sub-step and 1/16 of it
    try:
        coarse = replay(cfg, discs, density, r, h)
        fine = replay(cfg, discs, density, r, h/E2C_DIVISOR)
    except Exception as error:                           # noqa: BLE001  (review P39D-06: a failing replay is a failing sample)
        e2c["samples"] += 1
        e2c["failing"] += 1
        if len(e2c["first_failures"]) < 10:
            e2c["first_failures"].append(dict(period=r["k"], error=f"{type(error).__name__}: {str(error)[:200]}"))
        return
    ds = max(abs(coarse["x"][mps.OMEGA0 + i] - fine["x"][mps.OMEGA0 + i]) for i in range(8))
    dv = max([abs(coarse["x"][mps.V0 + i] - fine["x"][mps.V0 + i]) for i in range(4)] + [abs(coarse["x"][mps.VG] - fine["x"][mps.VG])])
    de = abs(coarse["ground_energy_J"] - fine["ground_energy_J"])/(E2C_BOUND_ENERGY_REL*abs(fine["ground_energy_J"]) + E2C_BOUND_ENERGY_ABS)
    e2c["samples"] += 1
    e2c["worst_speed"], e2c["worst_voltage"] = max(e2c["worst_speed"], ds), max(e2c["worst_voltage"], dv)
    e2c["worst_energy_over_bound"] = max(e2c["worst_energy_over_bound"], de)
    bad = not (ds <= E2C_BOUND_SPEED and dv <= E2C_BOUND_VOLTAGE and de <= 1.0)          # a NaN fails
    e2c["failing"] += int(bad)
    if bad and len(e2c["first_failures"]) < 10:
        e2c["first_failures"].append(dict(period=r["k"], speed=ds, voltage=dv, energy_over_bound=de))
    if same_bits(coarse["x"], following["power_state_start"]):
        e2c["reproduced_next_start"] += 1
    try:
        interp = replay(cfg, discs, density, r, h, next_freestream=following["power_freestream_m_s"])
    except Exception as error:                           # noqa: BLE001  (a report only)
        split.setdefault("failures", []).append(dict(period=r["k"], error=f"{type(error).__name__}: {str(error)[:200]}"))
        return
    split["samples"] += 1
    split["worst_speed"] = max(split["worst_speed"], max(abs(interp["x"][mps.OMEGA0 + i] - coarse["x"][mps.OMEGA0 + i]) for i in range(8)))
    split["worst_voltage"] = max(split["worst_voltage"], max(abs(interp["x"][mps.V0 + i] - coarse["x"][mps.V0 + i]) for i in range(4)))
    split["worst_energy_J"] = max(split["worst_energy_J"], abs(interp["ground_energy_J"] - coarse["ground_energy_J"]))


def main(out, argv):
    parser = argparse.ArgumentParser(prog="power_energy_checks.py")
    parser.add_argument("--build", required=True)
    parser.add_argument("--parts", default="unit,suite,p5off,p5,flight,judge")
    parser.add_argument("--trial-periods", type=int, default=None)
    parser.add_argument("--suite-before", default=None)
    parser.add_argument("--compare-records", default=None)
    parser.add_argument("--e2a", default=None)
    parser.add_argument("--e2bd", default=None)
    args = parser.parse_args(argv)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = Path(args.build).resolve()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    summary = dict(what="power_energy_checks.py run", parts=parts, trial_periods=args.trial_periods, provenance_start=tk.provenance(build), outcome={})
    if "unit" in parts:
        summary["outcome"]["unit"] = unit_parts(out, build)
    if "suite" in parts:
        if not args.suite_before:
            raise SystemExit("the suite part needs --suite-before CHECKOUT (the main line before 3.9a)")
        summary["outcome"]["suite"] = suite_part(out, build, Path(args.suite_before).resolve())["passed"]
    if "p5off" in parts:
        summary["outcome"]["p5off"] = p5_pair(out, build, "p5off", blown=False, power=False)["same"]
    if "p5" in parts:
        summary["outcome"]["p5"] = p5_pair(out, build, "p5", blown=True, power=True)["same"]
    if "flight" in parts:
        r = tk.run_flight(out, "pw", build, blown=True, max_periods=args.trial_periods, trial=args.trial_periods is not None, power=True)
        summary["outcome"]["flight"] = None if r["final"] is None else r["final"]["end"]
    if "judge" in parts:
        j = judge(out, build, args)
        summary["outcome"]["judge"] = dict(judgeable=j["judgeable"], passed=j["passed"], reasons=j["reasons"][:10])
    summary["provenance"] = tk.provenance(build)
    (out/"history.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary["outcome"], default=str), flush=True)
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
