"""OF-0011 revision 6 addendum 73: F3-R2 and F3a-1 (the offshore closed loop on Makani's buoy, still water).

  f3a.py r2     OUT BUILD [--periods 2000]
      F3-R2: the land flight (land parameters and library, E4's settings: tables with the blown-wing term, the power
      system) without a base and with ``FrozenBase``, each in its own process; the records (``base_x`` dropped, the key
      the base adds) compared as key-sorted JSON line by line. Receipt OUT/f3-r2.json.
  f3a.py flight OUT BUILD [--periods 0] [--every 1]
      F3a-1: the Norway parameters (``cases/ground/makani_gs02_norway.json``), Makani's buoy on still water
      (``cases/floating/makani_norway_params.json``; its 6x6 solve by the library's ``MatVecLeftDivide``, as F2-Ma), the
      wing serial 05 rigid body, E4's settings, the offshore library BUILD; ``--periods 0`` is the whole flight. One
      child process writes every record to OUT/f3a-records.jsonl.gz (``--every`` > 1 keeps only every that many and
      the mode changes; not for a judgement) and OUT/f3a-records.jsonl.gz.final.json; then the judgement: P1 (``turnkey_checks.p1``), E3 (``power_energy_checks``' bound, every
      period) judged; P2-P4, P6, the modes, the energy by mode and the buoy's ranges reported. Receipt OUT/f3a-1.json.
  f3a.py flight OUT BUILD --checkpoint-every N [--periods 0]
      (addendum 74) the same flight as a resumable run in OUT/run: the records in parts (``records-partNNN.jsonl.gz``,
      ``parts.json``), the saved states in two slots (``checkpoints/``; the manifest names the newest, a new state never
      overwrites the slot it names); run the same command again after a kill and it continues from the newest state.
      When the run has ended, the merged records (each part up to the period the next part started from) go to
      OUT/f3a-records.jsonl.gz and are judged as above (receipt OUT/f3a-1.json, with the segments' commits).
  f3a.py flight OUT BUILD --checkpoint-every N --waves
      (addendum 76) F3a-2: the same resumable flight under Makani's sea (``sea_sim`` of the Norway parameters; the
      phases from the C++ export ``results/f1a-reference-46b05132/components-norway.json``). Receipt OUT/f3a-2.json.
  f3a.py r3     OUT BUILD
      F3-R3 (addendum 74): the offshore flight to 600 periods uninterrupted, and with --checkpoint-every 200 killed
      (SIGKILL of its process group) once the state at 400 is saved and period 420 recorded, then resumed in a new
      process; merged records compared line by line. Receipt OUT/f3-r3.json.
  f3a.py finish OUT BUILD [--waves]
      (addendum 75) judge a resumable run that has ended (OUT/run/final.json) without starting a process: the merged
      records written part by part, the checks of addendum 74, a self-check of the streaming judgement against
      ``judge_flight`` on two samples, then P1, E3 and the reports with the records read once (a whole flight's records
      do not fit in the cloud's memory). Receipt OUT/f3a-1.json.
  f3a.py pj3 OUT BUILD
      (OF-0014 revision 2, PJ-3) F3-R3's offshore setting to 600 periods, the power system on the Python path and on the
      compiled path (``power_system_config(..., compiled=True)``), each in a fresh process; records compared line by
      line. Receipt OUT/pj3.json.
  f3a.py --child VARIANT OUT_FILE BUILD PERIODS EVERY        (internal)
  f3a.py --child-resumable VARIANT FOLDER BUILD PERIODS EVERY [jit]   (internal; 'jit': the compiled power system,
      OF-0014 revision 2)

BUILD is a library folder (``lib/libmakani_full_controller.so`` and its ctypes binding); a relative BUILD is taken from
the repository. As a runner job (``run_history.py NAME --script ... r2|flight --build BUILD [--periods N]``,
``main(out, argv)``) the receipt is also written as OUT/history.json.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
G5 = REPO/"docs/tasks/OF-0008-g5control20261006"
for p in (REPO/"src", HERE, G5, REPO/"tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LAND = REPO/"cases/ground/makani_gs02_parker_ranch.json"
NORWAY = REPO/"cases/ground/makani_gs02_norway.json"
BUOY = REPO/"cases/floating/makani_norway_params.json"
SERIAL05 = REPO/"cases/aircraft/m600_makani_rigid_body_serial05.json"
COMPONENTS = HERE/"results/f1a-reference-46b05132/components-norway.json"   # the C++ sea's components (addendum 76)
VARIANTS = {"norway": "F3a-1", "norway-waves": "F3a-2", "norway-landplaybook": "F3a-1 with the land playbook (add 80)"}
LAND_FULL = REPO/("third_party/makani-controller-win-full" if sys.platform == "win32"     # addendum 80: the judged
                  else "third_party/makani-controller-linux-full")                         # land library's playbook


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    return dict(commit=head, tree_clean=not dirty)


def library(build):
    return Path(build)/"lib"/"libmakani_full_controller.so"


# ----- child ---------------------------------------------------------------------------------------------------------
def child(variant, out_file, build, periods, every):
    from openfawe.flight.makani_full import load_full_api
    from openfawe.floating import makani_buoy as MB
    from openfawe.floating import turnkey_base as TB
    from openfawe.flight.residual import load_rigid_body
    from openfawe.ground import gs02 as G
    from openfawe.ground import turnkey as T
    import turnkey_checks as TC
    from test_turnkey import database, rotors
    api = load_full_api(build)
    discs, inertia = rotors()
    kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia), keep_records=False)
    if periods:
        kw["max_periods"] = int(periods)
    if variant == "plain":
        params = G.load_gs02_params(LAND)
    elif variant == "frozen":
        params = G.load_gs02_params(LAND)
        kw["floating"] = TB.FrozenBase()
    elif variant == "norway":
        params = G.load_gs02_params(NORWAY)
        kw["floating"] = TB.load_makani_buoy_base(BUOY, body=load_rigid_body(SERIAL05),
                                                  solver=MB.MakaniSolver(library(build)))
    else:
        raise SystemExit(f"unknown variant {variant}")
    stream = gzip.open(out_file, "wt", encoding="utf-8", compresslevel=3) if str(out_file).endswith(".gz") \
        else open(out_file, "w", encoding="utf-8")
    state = dict(last_mode=None, n=0)

    def on_record(r):
        state["n"] += 1
        keep = every <= 1 or r["k"] % every == 0 or r["flight_mode"] != state["last_mode"]
        state["last_mode"] = r["flight_mode"]
        if keep:
            stream.write(json.dumps(r, sort_keys=True) + "\n")
        if r["k"] % 5000 == 0:
            print(f"period {r['k']} mode {r['flight_mode']} {time.strftime('%H:%M:%S')}", flush=True)
    tick = time.time()
    out = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
    stream.close()
    final = dict(end=out["end"], settings=out["settings"], init=out["init"], wall_s=time.time() - tick, records=state["n"])
    Path(str(out_file) + ".final.json").write_text(json.dumps(final, indent=1, default=str) + "\n", encoding="utf-8")


def run_child(variant, out_file, build, periods, every=1):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO/"src")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    log = Path(str(out_file) + ".log")
    tick = time.time()
    with open(log, "w", encoding="utf-8") as stream:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", variant, str(out_file), str(build),
                               str(int(periods)), str(int(every))], cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
    final = Path(str(out_file) + ".final.json")
    return dict(variant=variant, returncode=done.returncode, seconds=time.time() - tick,
                final=json.loads(final.read_text(encoding="utf-8")) if final.exists() else None,
                records_sha256=sha(out_file) if Path(out_file).exists() else None,
                log_tail=log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])


# ----- the resumable child (addendum 74) ------------------------------------------------------------------------------
def _variant_inputs(variant, build):
    from openfawe.floating import makani_buoy as MB
    from openfawe.floating import turnkey_base as TB
    from openfawe.flight.residual import load_rigid_body
    from openfawe.ground import gs02 as G
    if variant not in VARIANTS:
        raise SystemExit("the resumable child is for the offshore flights only (norway, norway-waves)")
    waves = variant == "norway-waves"                  # addendum 76: Makani's sea, phases from the C++ export
    # addendum 80: 'norway-landplaybook' is still water; the playbook is swapped after the library is loaded (swap_playbook)
    return G.load_gs02_params(NORWAY), TB.load_makani_buoy_base(BUOY, body=load_rigid_body(SERIAL05),
                                                                solver=MB.MakaniSolver(library(build)),
                                                                still_water=not waves, components=COMPONENTS if waves else None)


def swap_playbook(api, land_build=LAND_FULL):
    """Addendum 80: copy the land library's ``crosswind.playbook`` into the loaded (offshore) library's control
    parameters through Makani's own ``GetControlParamsUnsafe()``, before the controller is initialised. Checks: after the
    copy the parameter block differs from before only inside the playbook, and the playbook equals the land one byte for
    byte; otherwise it raises. Returns the check's numbers."""
    import ctypes
    from openfawe.flight.makani_full import load_full_api
    land = load_full_api(land_build)
    whole = ctypes.sizeof(api.ControlParams)
    if ctypes.sizeof(land.ControlParams) != whole or ctypes.sizeof(land.Playbook) != ctypes.sizeof(api.Playbook):
        raise RuntimeError("addendum 80: the two libraries' parameter layouts differ")
    start = api.ControlParams.crosswind.offset + api.CrosswindParams.playbook.offset
    size = ctypes.sizeof(api.Playbook)
    dst = ctypes.addressof(api.GetControlParamsUnsafe().contents)
    src = ctypes.addressof(land.GetControlParams().contents)
    before = ctypes.string_at(dst, whole)
    land_bytes = ctypes.string_at(src, whole)
    ctypes.memmove(dst + start, src + start, size)
    after = ctypes.string_at(dst, whole)
    outside_same = after[:start] == before[:start] and after[start + size:] == before[start + size:]
    inside_land = after[start:start + size] == land_bytes[start:start + size]
    changed = sum(a != b for a, b in zip(before[start:start + size], after[start:start + size]))
    if not (outside_same and inside_land):
        raise RuntimeError("addendum 80: the playbook swap changed more than the playbook")
    return dict(offset=start, bytes=size, bytes_changed=changed, outside_unchanged=outside_same, playbook_equals_land=inside_land,
                land_library=str(Path(land_build)/"lib"/"libmakani_full_controller.so"))


def read_part(path):
    """The records of one part; a part cut off by a kill ends at its last complete line."""
    out = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    out.append(line)
    except (EOFError, OSError):
        pass
    return out


def merged_lines(folder):
    """The run's records in period order: each part up to the period the next part started from (the periods computed
    after a saved state and before a kill are left in their part, superseded)."""
    folder = Path(folder)
    parts = json.loads((folder/"parts.json").read_text(encoding="utf-8")) if (folder/"parts.json").exists() else []
    lines = []
    for i, part in enumerate(parts):
        stop = parts[i + 1]["start_k"] if i + 1 < len(parts) else None
        for line in read_part(folder/part["file"]):
            if stop is None or json.loads(line)["k"] < stop:
                lines.append(line)
    return lines


def child_resumable(variant, folder, build, periods, every, power="on"):
    """One process of a resumable run in ``folder``: from the newest saved state when there is one. ``power`` 'jit':
    the power system on the compiled path (OF-0014 revision 2), bit for bit."""
    from openfawe.flight.makani_full import load_full_api
    from openfawe.ground import turnkey as T
    import turnkey_checks as TC
    from test_turnkey import database, rotors
    folder = Path(folder)
    (folder/"checkpoints").mkdir(parents=True, exist_ok=True)
    api = load_full_api(build)
    discs, inertia = rotors()
    params, base = _variant_inputs(variant, build)
    if variant == "norway-landplaybook":                # addendum 80
        swap = swap_playbook(api)
        (folder/"playbook-swap.json").write_text(json.dumps(swap, indent=1) + "\n", encoding="utf-8")
        print("playbook swapped: " + json.dumps(swap), flush=True)
    if power not in ("on", "jit"):
        raise SystemExit(f"power 'on' or 'jit', not {power!r}")
    kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia, compiled=power == "jit"), keep_records=False,
              floating=base)
    if periods:
        kw["max_periods"] = int(periods)
    manifest_path = folder/"checkpoints"/"manifest.json"
    parts = json.loads((folder/"parts.json").read_text(encoding="utf-8")) if (folder/"parts.json").exists() else []
    start_k = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        kw["resume"] = (folder/"checkpoints"/manifest["file"]).read_bytes()
        start_k = int(manifest["k"])
    part = dict(file=f"records-part{len(parts):03d}.jsonl.gz", start_k=start_k, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                resumed_from=None if start_k == 0 else manifest["file"], pid=os.getpid())
    parts.append(part)
    (folder/"parts.json").write_text(json.dumps(parts, indent=1) + "\n", encoding="utf-8")
    stream = gzip.open(folder/part["file"], "wt", encoding="utf-8", compresslevel=3)

    class Checkpoint:
        def __init__(self, n):
            self.every, self.count = int(n), 0

        def save(self, k, make_blob):
            blob = make_blob()
            current = json.loads(manifest_path.read_text(encoding="utf-8"))["file"] if manifest_path.exists() else None
            name = "slot-b.blob" if current == "slot-a.blob" else "slot-a.blob"   # never the slot the manifest names
            tmp = folder/"checkpoints"/(name + ".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, folder/"checkpoints"/name)
            stream.flush()
            text = json.dumps(dict(k=int(k), file=name, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                                   part=part["file"], saved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            tmp = manifest_path.with_suffix(".tmp")
            tmp.write_text(text + "\n", encoding="utf-8")
            os.replace(tmp, manifest_path)
            self.count += 1
            print(f"saved k {k} {name}", flush=True)
    if every:
        kw["checkpoint"] = Checkpoint(every)

    def on_record(r):
        stream.write(json.dumps(r, sort_keys=True) + "\n")
        if r["k"] % 10 == 0:
            stream.flush()
            print(f"record k {r['k']}", flush=True)
    tick = time.time()
    out = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
    stream.close()
    final = dict(end=out["end"], settings=out["settings"], init=out["init"], wall_s=time.time() - tick, parts=parts)
    (folder/"final.json").write_text(json.dumps(final, indent=1, default=str) + "\n", encoding="utf-8")


def launch_resumable(folder, build, periods, every, variant="norway", power="on"):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO/"src")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    log = open(Path(folder)/f"child-{time.strftime('%Y%m%dT%H%M%S')}.log", "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child-resumable", variant, str(folder), str(build),
                             str(int(periods)), str(int(every or 0)), *(["jit"] if power == "jit" else [])], cwd=REPO,
                            env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True), log


def pj3(out, build, periods=600):
    """OF-0014 revision 2, PJ-3: F3-R3's offshore setting flown ``periods`` periods without saved states, the power system
    on the Python path and on the compiled path, each in a fresh process; the records compared line for line."""
    out = Path(out)
    start = commit()
    runs = {}
    for power in ("on", "jit"):
        folder = out/f"pj3-{power}"
        folder.mkdir(parents=True, exist_ok=True)
        tick = time.time()
        proc, log = launch_resumable(folder, build, periods, 0, power=power)
        proc.wait()
        log.close()
        lines = merged_lines(folder)
        final = json.loads((folder/"final.json").read_text(encoding="utf-8")) if (folder/"final.json").exists() else {}
        runs[power] = dict(returncode=proc.returncode, wall_s=time.time() - tick, records=len(lines), lines=lines,
                           compiled=(final.get("settings") or {}).get("power_system", {}).get("compiled", False))
    a, b = runs["on"]["lines"], runs["jit"]["lines"]
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    ks = [json.loads(line)["k"] for line in a]
    receipt = dict(what="OF-0014 revision 2 PJ-3: F3-R3's offshore setting, the power system on the Python and the compiled "
                        "path, records compared line for line", periods=periods, library_sha256=sha(library(build)),
                   runs={k: {n: v for n, v in r.items() if n != "lines"} for k, r in runs.items()},
                   records_sha256={k: hashlib.sha256("".join(r["lines"]).encode()).hexdigest() for k, r in runs.items()},
                   periods_contiguous=ks == list(range(periods)), first_difference_line=first,
                   identical=a == b, code_start=start, code_end=commit())
    receipt["passed"] = bool(receipt["identical"] and receipt["periods_contiguous"] and len(a) == periods
                             and runs["jit"]["compiled"] is True and runs["on"]["compiled"] is False)
    (out/"pj3.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("passed", "identical", "first_difference_line")}))
    return receipt


def r3(out, build, periods=600, every=200, kill_after=400, past=20):
    """F3-R3: uninterrupted against killed after the saved state at ``kill_after`` and resumed."""
    import signal
    out = Path(out)
    start = commit()
    plain, killed = out/"r3-plain", out/"r3-killed"
    for folder in (plain, killed):
        folder.mkdir(parents=True, exist_ok=True)
    proc, log = launch_resumable(plain, build, periods, 0)
    proc.wait()
    log.close()
    proc, log = launch_resumable(killed, build, periods, every)
    kill = None
    while proc.poll() is None:
        manifest = killed/"checkpoints"/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text())["k"] >= kill_after:
            seen = [int(line.split()[2]) for line in Path(log.name).read_text().splitlines() if line.startswith("record k ")]
            if seen and seen[-1] >= kill_after + past:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                kill = dict(saved_k=json.loads(manifest.read_text())["k"], last_record_seen=seen[-1])
                break
        time.sleep(0.5)
    log.close()
    resumed = None
    if kill is not None:
        proc, log = launch_resumable(killed, build, periods, every)
        proc.wait()
        log.close()
        resumed = proc.returncode
    a, b = merged_lines(plain), merged_lines(killed)
    ks = [json.loads(line)["k"] for line in b]
    parts = json.loads((killed/"parts.json").read_text())
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    superseded = len(read_part(killed/parts[0]["file"])) - (parts[1]["start_k"] if len(parts) > 1 else 0)
    passed = bool(kill is not None and len(a) == len(b) == periods and first is None and ks == list(range(periods))
                  and len(parts) == 2 and parts[1]["start_k"] == kill_after and superseded >= past
                  and (plain/"final.json").exists() and (killed/"final.json").exists())
    receipt = dict(what="OF-0011 rev 6 add 74 F3-R3: the offshore flight killed after a saved state and resumed, against "
                        "uninterrupted", periods=periods, every=every, kill=kill, resumed_returncode=resumed, parts=parts,
                   lines=[len(a), len(b)], first_difference=first, periods_contiguous=ks == list(range(periods)),
                   superseded_periods_in_part0=superseded, passed=passed, library_sha256=sha(library(build)),
                   code_start=start, code_end=commit())
    (out/"f3-r3.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=passed, kill=kill, lines=[len(a), len(b)], first_difference=first)))
    return receipt


# ----- F3-R2 ---------------------------------------------------------------------------------------------------------
def r2(out, build, periods):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = commit()
    runs = {v: run_child(v, out/f"r2-{v}.jsonl", build, periods) for v in ("plain", "frozen")}
    a = (out/"r2-plain.jsonl").read_text(encoding="utf-8").splitlines()
    b = (out/"r2-frozen.jsonl").read_text(encoding="utf-8").splitlines()
    first, identical = None, 0
    for i, (x, y) in enumerate(zip(a, b)):
        rx, ry = json.loads(x), json.loads(y)
        ry.pop("base_x", None)
        if json.dumps(rx, sort_keys=True) == json.dumps(ry, sort_keys=True):
            identical += 1
        elif first is None:
            first = dict(line=i, k=rx.get("k"), keys=sorted(k for k in set(rx) | set(ry) if rx.get(k) != ry.get(k))[:30])
    ended = all(r["returncode"] == 0 and r["final"] is not None for r in runs.values())
    passed = bool(ended and len(a) == len(b) == periods and identical == periods and first is None)
    receipt = dict(what="OF-0011 rev 6 add 73 F3-R2: frozen base against no base, land, E4's settings", periods=periods,
                   lines=[len(a), len(b)], identical=identical, first_difference=first, passed=passed,
                   library_sha256=sha(library(build)), runs=runs, code_start=start, code_end=commit())
    (out/"f3-r2.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=passed, identical=identical, lines=[len(a), len(b)], first_difference=first)))
    return receipt


# ----- F3a-1 ---------------------------------------------------------------------------------------------------------
def judge_flight(out, run):
    import turnkey_checks as TC
    import power_energy_checks as PE
    from openfawe.ground import turnkey_scoring as S
    with gzip.open(out/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    names = {int(k): v for k, v in (run["final"] or {}).get("settings", {}).get("mode_names", {}).items()}
    receipt = dict(returncode=run["returncode"], final=run["final"])
    p1 = TC.p1(receipt, records)
    e3 = dict(worst_over_bound=0.0, worst_period=None, failing=0, periods=0)
    for r in records:                                 # the records file holds every period when --every 1
        if "power_storage_integral_J" not in r:
            continue
        res, scale, _ = PE.e3_period(r)
        bound = PE.E3_REL*scale + PE.E3_ABS
        ratio = abs(res)/bound
        e3["periods"] += 1
        if ratio > e3["worst_over_bound"]:
            e3["worst_over_bound"], e3["worst_period"] = ratio, r["k"]
        if ratio > 1.0:
            e3["failing"] += 1
    e3["passed"] = e3["failing"] == 0 and e3["periods"] > 0
    modes, energy = {}, {}
    for r in records:
        m = names.get(r["flight_mode"], str(r["flight_mode"]))
        modes[m] = modes.get(m, 0) + 1
        energy[m] = energy.get(m, 0.0) + float(r.get("power_ground_energy_J") or 0.0)
    base = {}
    for key, index in (("vessel_north_m", 0), ("vessel_east_m", 1), ("vessel_down_m", 2)):
        values = [r["vessel_Xg_m"][index] for r in records if "vessel_Xg_m" in r]
        if values:
            base[key] = dict(min=min(values), max=max(values))
    for key, index in (("yaw_rad", 0), ("pitch_rad", 1), ("roll_rad", 2)):
        values = [r["vessel_yaw_pitch_roll_rad"][index] for r in records if "vessel_yaw_pitch_roll_rad" in r]
        if values:
            mean = sum(values)/len(values)
            base[key] = dict(min=min(values), max=max(values), std=math.sqrt(sum((v - mean)**2 for v in values)/len(values)))
    reports = {}
    for name, fn in (("P2", lambda: TC.p2(records, names, run["final"]["settings"])), ("P3", lambda: TC.p3(records, names)),
                     ("P4", lambda: S.p4(records, names)), ("P6", lambda: TC.p6(records, names))):
        try:
            reports[name] = fn()
        except Exception as error:  # noqa: BLE001  (report only: the land definitions)
            reports[name] = dict(error=f"{type(error).__name__}: {error}")
    return dict(P1=p1, E3=e3, judged_passed=bool(p1["passed"] and e3["passed"]), modes_periods=modes,
                ground_energy_by_mode_J=energy, ground_energy_J=sum(energy.values()), base=base, reports_only=reports)


def judge_flight_stream(out, run):
    """OF-0011 rev 7 add 53: ``judge_flight`` read one record at a time (a 3 h crosswind flight has about 1.2 million
    records, too many to hold). P1 (``turnkey_checks.p1``'s reasons, in its order), E3, the modes' periods and ground
    energy and the base's extremes and spreads are the same numbers as ``judge_flight``'s (the base's values kept as
    doubles in arrays, summed in the same order); P2-P6, report only there, are not computed here."""
    import power_energy_checks as PE
    from array import array
    names = {int(k): v for k, v in (run["final"] or {}).get("settings", {}).get("mode_names", {}).items()}
    final = run["final"]
    e3 = dict(worst_over_bound=0.0, worst_period=None, failing=0, periods=0)
    modes, energy = {}, {}
    seen = dict(last=None, nonfinite=None, incomplete=False, released=None, forced=None)
    xg = {key: array("d") for key in ("vessel_north_m", "vessel_east_m", "vessel_down_m")}
    ypr = {key: array("d") for key in ("yaw_rad", "pitch_rad", "roll_rad")}
    with gzip.open(out/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            seen["last"] = r["k"]
            if r.get("non_finite") and seen["nonfinite"] is None:
                seen["nonfinite"] = r["k"]
            seen["incomplete"] = seen["incomplete"] or bool(r.get("incomplete"))
            if r["tether_release"] and seen["released"] is None:
                seen["released"] = r["k"]
            if any(r["operator_flags"]) and seen["forced"] is None:
                seen["forced"] = r["k"]
            if "power_storage_integral_J" in r:
                res, scale, _ = PE.e3_period(r)
                ratio = abs(res)/(PE.E3_REL*scale + PE.E3_ABS)
                e3["periods"] += 1
                if ratio > e3["worst_over_bound"]:
                    e3["worst_over_bound"], e3["worst_period"] = ratio, r["k"]
                if ratio > 1.0:
                    e3["failing"] += 1
            m = names.get(r["flight_mode"], str(r["flight_mode"]))
            modes[m] = modes.get(m, 0) + 1
            energy[m] = energy.get(m, 0.0) + float(r.get("power_ground_energy_J") or 0.0)
            if "vessel_Xg_m" in r:
                for index, key in enumerate(xg):
                    xg[key].append(r["vessel_Xg_m"][index])
            if "vessel_yaw_pitch_roll_rad" in r:
                for index, key in enumerate(ypr):
                    ypr[key].append(r["vessel_yaw_pitch_roll_rad"][index])
    e3["passed"] = e3["failing"] == 0 and e3["periods"] > 0
    end, reasons = None if final is None else final["end"], []          # turnkey_checks.p1, in its order
    if run["returncode"] != 0:
        reasons.append(f"child exit code {run['returncode']}")
    if end is None:
        last = seen["last"]
        end = dict(reason="failure", type="the child process ended without its final file (an assert of the library, or a crash)",
                   last_recorded_period=last, failing_period=None if last is None else last + 1)
        reasons.append(f"no final file: {end}")
    elif end["reason"] not in ("gain_ramp_done", "descend_timeout", "parked", "seated"):
        reasons.append(f"end reason {end['reason']}: {end}")
    if seen["nonfinite"] is not None:
        reasons.append(f"non-finite values from period {seen['nonfinite']}")
    if seen["incomplete"]:
        reasons.append("an incomplete record (a failure inside a period)")
    if seen["released"] is not None:
        reasons.append(f"tether_release at period {seen['released']}")
    if seen["forced"] is not None:
        reasons.append(f"an operator flag set at period {seen['forced']}")
    p1 = dict(passed=not reasons, end=end, reasons=reasons)
    base = {}
    for key, values in xg.items():
        if values:
            base[key] = dict(min=min(values), max=max(values))
    for key, values in ypr.items():
        if values:
            mean = sum(values)/len(values)
            base[key] = dict(min=min(values), max=max(values), std=math.sqrt(sum((v - mean)**2 for v in values)/len(values)))
    return dict(P1=p1, E3=e3, judged_passed=bool(p1["passed"] and e3["passed"]), modes_periods=modes,
                ground_energy_by_mode_J=energy, ground_energy_J=sum(energy.values()), base=base,
                reports_only=dict(not_computed="P2-P6 (report only in judge_flight) are not computed by the streaming "
                                               "judge (rev 7 add 53)"))


def flight(out, build, periods, every):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = commit()
    run = run_child("norway", out/"f3a-records.jsonl.gz", build, periods, every)
    judgement = judge_flight(out, run) if (out/"f3a-records.jsonl.gz").exists() else None
    receipt = dict(what="OF-0011 rev 6 add 73 F3a-1: Norway controller, Makani buoy (still water), serial 05, E4's settings",
                   periods=periods, every=every, library_sha256=sha(library(build)),
                   inputs_sha256={str(p.relative_to(REPO)): sha(p) for p in (NORWAY, BUOY, SERIAL05)}, run=run,
                   judgement=judgement, code_start=start, code_end=commit())
    (out/"f3a-1.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    j = judgement or {}
    print(json.dumps(dict(end=(run["final"] or {}).get("end"), P1=(j.get("P1") or {}).get("passed"),
                          E3=(j.get("E3") or {}).get("passed"), modes=j.get("modes_periods")), default=str))
    return receipt


def flight_resumable(out, build, periods, every, variant="norway"):
    """F3a-1 in a resumable run (addendum 74): OUT/run holds the parts and the saved states; run again after a kill to
    continue. When the run has ended (``final.json``) the merged records go to OUT/f3a-records.jsonl.gz and are judged."""
    out = Path(out)
    folder = out/"run"
    folder.mkdir(parents=True, exist_ok=True)
    start = commit()
    starts = out/"segments.json"
    segments = json.loads(starts.read_text(encoding="utf-8")) if starts.exists() else []
    segments.append(dict(code=start, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    starts.write_text(json.dumps(segments, indent=1) + "\n", encoding="utf-8")
    proc, log = launch_resumable(folder, build, periods, every, variant)
    proc.wait()
    log.close()
    segments[-1].update(returncode=proc.returncode, ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_end=commit())
    starts.write_text(json.dumps(segments, indent=1) + "\n", encoding="utf-8")
    if not (folder/"final.json").exists():
        print(json.dumps(dict(state="not finished", returncode=proc.returncode)))
        return None
    lines = merged_lines(folder)
    with gzip.open(out/"f3a-records.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as z:
        z.writelines(lines)
    final = json.loads((folder/"final.json").read_text(encoding="utf-8"))
    ks = [json.loads(line)["k"] for line in lines]
    run = dict(variant=variant, returncode=proc.returncode, final=final, records_sha256=sha(out/"f3a-records.jsonl.gz"),
               periods_contiguous=ks == list(range(len(ks))), parts=final.get("parts"), segments=segments)
    judgement = judge_flight(out, run)
    receipt = dict(what=f"OF-0011 rev 6 add 73/74/76 {VARIANTS[variant]}: Norway controller, Makani buoy "
                        f"({'Makani waves' if variant == 'norway-waves' else 'still water'}), serial 05, E4's settings; "
                        "resumable run", periods=periods, checkpoint_every=every, library_sha256=sha(library(build)),
                   inputs_sha256=inputs_sha256(variant), run=run,
                   judgement=judgement,
                   one_commit_clean=len({seg["code"]["commit"] for seg in segments}) == 1
                   and all(seg["code"]["tree_clean"] and seg.get("code_end", {}).get("tree_clean") for seg in segments))
    (out/receipt_name(variant)).write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(end=final.get("end"), P1=judgement["P1"]["passed"], E3=judgement["E3"]["passed"],
                          contiguous=run["periods_contiguous"], one_commit_clean=receipt["one_commit_clean"]), default=str))
    return receipt


# ----- the judgement of a resumable run in the cloud's memory (addendum 75) ------------------------------------------
SAMPLE_HEAD, SAMPLE_STRIDE = 5000, 50


def iter_part(path):
    """``read_part`` as an iterator (one part of a whole flight does not fit in memory as a list of lines)."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield line
    except (EOFError, OSError):
        return


def merge_to(folder, path):
    """``merged_lines`` written straight to ``path``; returns (periods, contiguous: the periods are 0, 1, ... each once)."""
    folder = Path(folder)
    parts = json.loads((folder/"parts.json").read_text(encoding="utf-8"))
    expected, contiguous = 0, True
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as z:
        for i, part in enumerate(parts):
            stop = parts[i + 1]["start_k"] if i + 1 < len(parts) else None
            for line in iter_part(folder/part["file"]):
                k = json.loads(line)["k"]
                if stop is None or k < stop:
                    contiguous = contiguous and k == expected
                    expected += 1
                    z.write(line)
    return expected, contiguous


def check_keys():
    """The record keys the P checks can read: every identifier-like string literal in the sources of P1-P4 and P6
    (``turnkey_checks.py``, ``turnkey_scoring.py``) - a superset of the keys they index."""
    import re
    keys = set()
    for path in (G5/"turnkey_checks.py", REPO/"src/openfawe/ground/turnkey_scoring.py"):
        text = path.read_text(encoding="utf-8")
        keys |= set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', text)) | set(re.findall(r"'([A-Za-z_][A-Za-z0-9_]*)'", text))
    return keys


def judge_streaming(path, run, keys):
    """``judge_flight`` with the records read once, line by line: E3, the modes, the energy by mode and the buoy's ranges
    accumulated in the same order and by the same formulas; P1-P4 and P6 on the records cut to ``keys``."""
    import turnkey_checks as TC
    import power_energy_checks as PE
    from openfawe.ground import turnkey_scoring as S
    names = {int(k): v for k, v in (run["final"] or {}).get("settings", {}).get("mode_names", {}).items()}
    receipt = dict(returncode=run["returncode"], final=run["final"])
    e3 = dict(worst_over_bound=0.0, worst_period=None, failing=0, periods=0)
    modes, energy, records = {}, {}, []
    vessel = {key: [] for key in ("vessel_north_m", "vessel_east_m", "vessel_down_m")}
    angles = {key: [] for key in ("yaw_rad", "pitch_rad", "roll_rad")}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            if "power_storage_integral_J" in r:
                res, scale, _ = PE.e3_period(r)
                bound = PE.E3_REL*scale + PE.E3_ABS
                ratio = abs(res)/bound
                e3["periods"] += 1
                if ratio > e3["worst_over_bound"]:
                    e3["worst_over_bound"], e3["worst_period"] = ratio, r["k"]
                if ratio > 1.0:
                    e3["failing"] += 1
            m = names.get(r["flight_mode"], str(r["flight_mode"]))
            modes[m] = modes.get(m, 0) + 1
            energy[m] = energy.get(m, 0.0) + float(r.get("power_ground_energy_J") or 0.0)
            if "vessel_Xg_m" in r:
                for index, key in enumerate(vessel):
                    vessel[key].append(r["vessel_Xg_m"][index])
            if "vessel_yaw_pitch_roll_rad" in r:
                for index, key in enumerate(angles):
                    angles[key].append(r["vessel_yaw_pitch_roll_rad"][index])
            records.append({k: v for k, v in r.items() if k in keys})
    e3["passed"] = e3["failing"] == 0 and e3["periods"] > 0
    base = {}
    for key, values in vessel.items():
        if values:
            base[key] = dict(min=min(values), max=max(values))
    for key, values in angles.items():
        if values:
            mean = sum(values)/len(values)
            base[key] = dict(min=min(values), max=max(values), std=math.sqrt(sum((v - mean)**2 for v in values)/len(values)))
    p1 = TC.p1(receipt, records)
    reports = {}
    for name, fn in (("P2", lambda: TC.p2(records, names, run["final"]["settings"])), ("P3", lambda: TC.p3(records, names)),
                     ("P4", lambda: S.p4(records, names)), ("P6", lambda: TC.p6(records, names))):
        try:
            reports[name] = fn()
        except Exception as error:  # noqa: BLE001  (report only: the land definitions)
            reports[name] = dict(error=f"{type(error).__name__}: {error}")
    return dict(P1=p1, E3=e3, judged_passed=bool(p1["passed"] and e3["passed"]), modes_periods=modes,
                ground_energy_by_mode_J=energy, ground_energy_J=sum(energy.values()), base=base, reports_only=reports)


def streaming_self_check(path, run, keys, work):
    """``judge_streaming`` against ``judge_flight`` (all keys, all in memory) on two samples of the run's records: the
    first SAMPLE_HEAD periods, and every SAMPLE_STRIDE-th period of the whole flight. The judgements are compared as
    key-sorted JSON."""
    out = {}
    for name, keep in (("head", lambda i: i < SAMPLE_HEAD), ("stride", lambda i: i % SAMPLE_STRIDE == 0)):
        folder = Path(work)/f"self-check-{name}"
        folder.mkdir(parents=True, exist_ok=True)
        n = 0
        with gzip.open(path, "rt", encoding="utf-8") as src, gzip.open(folder/"f3a-records.jsonl.gz", "wt", encoding="utf-8",
                                                                       compresslevel=3) as dst:
            for i, line in enumerate(src):
                if keep(i):
                    dst.write(line)
                    n += 1
        a = json.dumps(judge_flight(folder, run), sort_keys=True, default=str)
        b = json.dumps(judge_streaming(folder/"f3a-records.jsonl.gz", run, keys), sort_keys=True, default=str)
        out[name] = dict(periods=n, identical=a == b, judge_flight_sha256=hashlib.sha256(a.encode()).hexdigest(),
                         judge_streaming_sha256=hashlib.sha256(b.encode()).hexdigest())
    out["passed"] = all(v["identical"] for v in out.values())
    return out


def base_by_mode(path, names):
    """Report only (addendum 76): the buoy's six degrees of freedom by flight mode - the vessel origin's position in g
    and the yaw, pitch and roll - each mode's minimum, maximum, mean and standard deviation."""
    keys = ("vessel_north_m", "vessel_east_m", "vessel_down_m", "yaw_rad", "pitch_rad", "roll_rad")
    values = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            if "vessel_Xg_m" not in r or "vessel_yaw_pitch_roll_rad" not in r:
                continue
            m = names.get(r["flight_mode"], str(r["flight_mode"]))
            row = list(r["vessel_Xg_m"]) + list(r["vessel_yaw_pitch_roll_rad"])
            per = values.setdefault(m, [[] for _ in keys])
            for i, v in enumerate(row):
                per[i].append(float(v))
    out = {}
    for m, per in values.items():
        out[m] = {}
        for key, vs in zip(keys, per):
            mean = sum(vs)/len(vs)
            out[m][key] = dict(min=min(vs), max=max(vs), mean=mean, std=math.sqrt(sum((v - mean)**2 for v in vs)/len(vs)))
    return out


def read_segments(out):
    """The segments' start lines: OUT/segments.jsonl (one JSON object per started process) or OUT/segments.json."""
    out = Path(out)
    if (out/"segments.jsonl").exists():
        rows = [json.loads(line) for line in (out/"segments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows, [(row["commit"], row["tree_clean"]) for row in rows]
    rows = json.loads((out/"segments.json").read_text(encoding="utf-8"))
    return rows, [(row["code"]["commit"], row["code"]["tree_clean"] and row.get("code_end", {}).get("tree_clean", True))
                  for row in rows]


def finish(out, build, variant="norway"):
    """Addendum 75: judge a resumable F3a-1 run that has ended (OUT/run/final.json) without relaunching it: the merged
    records to OUT/f3a-records.jsonl.gz, the checks of addendum 74 (every resumed part starts from a saved state, the
    periods contiguous, all segments on one commit with a clean tree), the streaming self-check, then the judgement
    (``judge_streaming``). Receipt OUT/f3a-1.json."""
    out = Path(out)
    folder = out/"run"
    if not (folder/"final.json").exists():
        raise SystemExit(f"{folder} has no final.json: the run has not ended")
    final = json.loads((folder/"final.json").read_text(encoding="utf-8"))
    parts = json.loads((folder/"parts.json").read_text(encoding="utf-8"))
    records_path = out/"f3a-records.jsonl.gz"
    periods, contiguous = merge_to(folder, records_path)
    resumed_ok = all(p["start_k"] > 0 and p["resumed_from"] for p in parts[1:]) and parts[0]["start_k"] == 0
    rows, codes = read_segments(out)
    one_commit_clean = len({c for c, _ in codes}) == 1 and all(clean for _, clean in codes)
    run = dict(variant=variant, returncode=0, final=final, records_sha256=sha(records_path), periods=periods,
               periods_contiguous=contiguous, parts=parts, segments=rows)
    keys = check_keys()
    self_check = streaming_self_check(records_path, run, keys, out/"judge-work")
    judgement = judge_streaming(records_path, run, keys) if self_check["passed"] else None
    names = {int(k): v for k, v in (final or {}).get("settings", {}).get("mode_names", {}).items()}
    receipt = dict(what=f"OF-0011 rev 6 add 73-76 {VARIANTS[variant]}: Norway controller, Makani buoy "
                        f"({'Makani waves' if variant == 'norway-waves' else 'still water'}), serial 05, E4's settings; "
                        "resumable run in segments, judged by f3a.py finish", library_sha256=sha(library(build)),
                   inputs_sha256=inputs_sha256(variant), run=run,
                   resumed_from_saved_states=resumed_ok, one_commit_clean=one_commit_clean, keys_kept=sorted(keys),
                   streaming_self_check=self_check, judgement=judgement,
                   base_by_mode_report_only=base_by_mode(records_path, names), judge_code=commit())
    (out/receipt_name(variant)).write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    j = judgement or {}
    print(json.dumps(dict(end=final.get("end"), periods=periods, contiguous=contiguous, resumed=resumed_ok,
                          one_commit_clean=one_commit_clean, self_check=self_check["passed"],
                          P1=(j.get("P1") or {}).get("passed"), E3=(j.get("E3") or {}).get("passed")), default=str))
    return receipt


def inputs_sha256(variant):
    paths = (NORWAY, BUOY, SERIAL05) + ((COMPONENTS,) if variant == "norway-waves" else ())
    return {str(p.relative_to(REPO)): sha(p) for p in paths}


def receipt_name(variant):
    return {"norway-waves": "f3a-2.json", "norway-landplaybook": "f3a-landplaybook.json"}.get(variant, "f3a-1.json")


def resolve(build):
    path = Path(build)
    return path if path.is_absolute() else (REPO/path).resolve()


def cli(argv):
    if argv and argv[0] == "--child":
        child(argv[1], argv[2], argv[3], int(argv[4]), int(argv[5]))
        return
    if argv and argv[0] == "--child-resumable":
        child_resumable(argv[1], argv[2], argv[3], int(argv[4]), int(argv[5]), *argv[6:7])
        return
    if argv and argv[0] == "pj3":                     # OF-0014 revision 2, PJ-3
        pj3(argv[1], resolve(argv[2]))
        return
    ap = argparse.ArgumentParser(prog="f3a.py")
    ap.add_argument("what", choices=("r2", "r3", "flight", "finish"))
    ap.add_argument("out")
    ap.add_argument("build")
    ap.add_argument("--periods", type=int, default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--waves", action="store_true", help="addendum 76: Makani's sea (F3a-2); resumable runs and finish only")
    ap.add_argument("--landplaybook", action="store_true", help="addendum 80: the land playbook in the offshore library; "
                                                                "resumable runs and finish only")
    a = ap.parse_args(argv)
    if a.waves and a.landplaybook:
        raise SystemExit("--waves and --landplaybook: one of them")
    variant = "norway-waves" if a.waves else "norway-landplaybook" if a.landplaybook else "norway"
    if a.landplaybook and not (a.checkpoint_every or a.what == "finish"):
        raise SystemExit("--landplaybook: with flight --checkpoint-every N, or with finish")
    if a.waves and not (a.checkpoint_every or a.what == "finish"):
        raise SystemExit("--waves: with flight --checkpoint-every N, or with finish")
    if a.what == "r2":
        r2(a.out, resolve(a.build), 2000 if a.periods is None else a.periods)
    elif a.what == "r3":
        r3(a.out, resolve(a.build))
    elif a.what == "finish":
        finish(a.out, resolve(a.build), variant)
    elif a.checkpoint_every:
        flight_resumable(a.out, resolve(a.build), 0 if a.periods is None else a.periods, a.checkpoint_every, variant)
    else:
        flight(a.out, resolve(a.build), 0 if a.periods is None else a.periods, a.every)


def main(out, argv):
    """The runner's entry: OUT/history.json is the receipt."""
    ap = argparse.ArgumentParser(prog="f3a.py (job)")
    ap.add_argument("what", choices=("r2", "flight", "resumable"))
    ap.add_argument("--build", required=True)
    ap.add_argument("--periods", type=int, default=None)
    ap.add_argument("--variant", default=None, choices=sorted(VARIANTS))   # resumable (addendum 78/80: on the first PC)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    a = ap.parse_args(list(argv))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.what == "r2":
            receipt = r2(out, resolve(a.build), 2000 if a.periods is None else a.periods)
        elif a.what == "resumable":                    # a resumable run as one job; run again after a break to continue
            receipt = flight_resumable(out, resolve(a.build), 0 if a.periods is None else a.periods, a.checkpoint_every,
                                       a.variant or "norway") or dict(state="not finished")
        else:
            receipt = flight(out, resolve(a.build), 0 if a.periods is None else a.periods, 1)
    except Exception as error:  # noqa: BLE001  (the receipt says what failed)
        receipt = dict(state="error", error=f"{type(error).__name__}: {error}")
    (out/"history.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli(sys.argv[1:])
