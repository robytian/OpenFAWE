"""OF-0011 revision 7 addendum 16 (IMAM Q1): N OC3-spar units of a layout (``imam_layout``) in lockstep, table loads -
each unit F3b's flight (``f4c.spar_unit``: Norway controller, OC3 spar with GS02, serial 05) in its own process
(``turnkey_units.run_units``).

  imam_run.py own LAYOUT OUT [PERIODS]      Y-2 (= C3-V1): every unit on its own OC3 mooring, nothing coupled; each
                                            unit's records (without the timing keys) against the cloud's F3b-T
                                            (PERIODS must be 2 000, as F4c-L2)
  imam_run.py shared LAYOUT OUT [PERIODS]   the layout's shared mooring (one farm MoorDyn-C, ``f4c.SharedFarm``), the
                                            layout's +x turned downwind; P1 and E3 per unit (``f3a.judge_flight``)
  NAME --script docs/tasks/OF-0011-floating20261105/imam_run.py MODE LAYOUT [PERIODS] [--designs FILE]   (a runner job)

The designs come from ``imam_layout.py design`` (``--designs``, default ``results/imam-layout/designs.json``).
Reads no field or flight data.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO/"src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import f4c  # noqa: E402
import imam_layout as IL  # noqa: E402

DESIGNS = HERE/"results/imam-layout/designs.json"


def own(out, layout_name, periods=f4c.L1_PERIODS, designs=None):
    from openfawe.ground.turnkey_units import run_units
    out = Path(out)
    layout = IL.units(layout_name, mid_anchor_m=1.0) if layout_name == "L3" else IL.units(layout_name)
    names = [str(n) for n in layout]
    me = str(Path(f4c.__file__).resolve()) + ":spar_unit"
    tick = time.time()
    run = run_units({n: (me, dict(periods=periods, out_dir=str(out/f"unit-{n}"), mooring="own", unit=n)) for n in names})
    reference = json.loads((HERE/"results/f3b-5995c975/t-record-lines.json").read_text())
    lines = {n: f4c.record_lines_sha(out/f"unit-{n}"/"f3a-records.jsonl.gz") for n in names}
    checks = {n: dict(identical=lines[n][0] == reference["whole"], records=lines[n][1]) for n in names}
    result = dict(what=f"OF-0011 rev 7 add 16 Y-2 (C3-V1): {layout_name}'s {len(names)} spars on their own moorings, each "
                       "against F3b-T", layout=layout_name, periods=periods, run=run, reference_whole=reference["whole"],
                  checks=checks, wall_s=time.time() - tick,
                  passed=bool(periods == 2000 and all(c["identical"] and c["records"] == periods for c in checks.values())
                              and all(u["status"] == "done" for u in run["units"].values())))
    (out/"imam-y2.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    return result


def shared(out, layout_name, periods=0, designs=None, sea=None, build=None):
    """``sea`` (revision 7 addendum 51 supplement 1; opt-in): ``f4c.unit_base``'s; None (still water) passes nothing new
    to the units. ``build`` (OF-0018 addendum 4; opt-in): the controller build each unit loads (``f4c.spar_unit``'s);
    None passes nothing new (the units load f4c's Norway build)."""
    import f3a
    from openfawe.ground.turnkey_units import run_units
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    designs = json.loads(Path(designs or DESIGNS).read_text(encoding="utf-8"))
    rotation = f4c.wind_rotation()
    layout, text = IL.build(layout_name, designs, designs.get("spacing_m", IL.SPACING_M), rotation_rad=rotation)
    offsets = IL.unit_offsets(layout, rotation)
    farm = f4c.SharedFarm(text, out/"farm", out/"farm-tensions.jsonl.gz")
    me = str(Path(f4c.__file__).resolve()) + ":spar_unit"
    tick = time.time()
    try:
        run = run_units({n: (me, dict(periods=periods, out_dir=str(out/f"unit-{n}"), mooring="shared", unit=n,
                                      offset=offsets[n], **({} if sea is None else dict(sea=sea)),
                                      **({} if build is None else dict(build=str(build)))))
                         for n in offsets}, farm)
    finally:
        farm.close()
    judged = {}
    for n in offsets:
        final_path = out/f"unit-{n}"/"f3a-records.jsonl.gz.final.json"
        final = json.loads(final_path.read_text()) if final_path.exists() else None
        judged[n] = f3a.judge_flight(out/f"unit-{n}", dict(returncode=0 if run["units"][n]["status"] == "done" else 1,
                                                           final=final)) if final else dict(judged_passed=False)
    result = dict(what=f"OF-0011 rev 7 add 16: {layout_name}'s spars on the shared mooring, table loads", layout=layout_name,
                  periods=periods, rotation_rad=rotation, offsets_m=offsets, designs=designs, run=run, judged=judged,
                  held_after_end=farm.held_after_end, wall_s=time.time() - tick, farm_file=text,
                  passed=bool(all(j.get("judged_passed") for j in judged.values())), **({} if sea is None else dict(sea=sea)))
    (out/"imam-shared.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    return result


MODES = dict(own=own, shared=shared)


def main(out_dir, argv):
    """The runner's entry: MODE LAYOUT [PERIODS] [--designs FILE]; writes OUT/history.json."""
    import os
    argv = list(argv)
    designs = None
    if "--designs" in argv:
        i = argv.index("--designs")
        designs = str(REPO/argv[i + 1]) if not Path(argv[i + 1]).is_absolute() else argv[i + 1]
        del argv[i:i + 2]
    sea = None
    if "--sea" in argv:                                                   # revision 7 addendum 51 supplement 1
        i = argv.index("--sea")
        sea = argv[i + 1] if i + 1 < len(argv) else ""
        del argv[i:i + 2]
        if sea not in f4c.SEAS or argv[:1] != ["shared"]:
            raise SystemExit("--sea jonswap is for the shared mode")
    if len(argv) not in (2, 3) or argv[0] not in MODES or argv[1] not in IL.LAYOUTS:
        raise SystemExit("usage: MODE(own|shared) LAYOUT(L2|L3|L4) [PERIODS] [--designs FILE] [--sea jonswap]")
    mode, layout_name = argv[0], argv[1]
    periods = int(argv[2]) if len(argv) == 3 else (f4c.L1_PERIODS if mode == "own" else 0)
    package = REPO/"third_party/openfast-v5-hydrodyn-linux"               # node 3, as f4c.main
    from openfawe.floating import openfast_libs as OL
    if not Path(OL.HYDRODYN_LIBRARY).is_file() and (package/"lib/libhydrodyn_c_binding.so").is_file():
        os.environ["OPENFAWE_HYDRODYN_LIB"] = str(package/"lib/libhydrodyn_c_binding.so")
        os.environ["OPENFAWE_PYOPENFAST"] = str(package)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    result = MODES[mode](out, layout_name, periods, designs, **({} if sea is None else dict(sea=sea)))
    history = dict(what=f"OF-0011 rev 7 add 16: imam_run {mode} {layout_name}", mode=mode, layout=layout_name,
                   periods=periods, seconds=time.time() - tick, passed=result["passed"],
                   status="complete" if result["passed"] is not None else "failed", **({} if sea is None else dict(sea=sea)))
    (out/"history.json").write_text(json.dumps(history, indent=1, default=str) + "\n", encoding="utf-8")
    return history


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] in MODES:
        result = MODES[a[0]](a[2], a[1], int(a[3]) if len(a) > 3 else (f4c.L1_PERIODS if a[0] == "own" else 0))
        print(json.dumps(dict(passed=result["passed"]), default=str))
    else:
        raise SystemExit(__doc__)
