"""OF-0018 addendum 4: the array whole flight in the studio - OF-0011's ``imam_run.shared`` as it is.

Each unit flies F3b's whole flight (Norway controller, OC3 spar with GS02, serial 05, compiled power system) in a process
of its own; ``turnkey_units.run_units`` keeps them in lockstep and a farm-level MoorDyn-C (``f4c.SharedFarm``) gives every
spar its shared-mooring loads; the layout and the shared line's design are ``results/imam-layout/designs.json``'s, the
layout's +x turned downwind (``f4c.wind_rotation``). The studio adds nothing to that computation. It only

* wraps the farm's coordinator in this process to report progress every ``PROGRESS_EVERY`` periods and to stop or pause
  between periods (the wrapper returns what the farm returns);
* writes ``array.json`` (the layout, each unit's place in the farm, the farm's MoorDyn file and its lines) before the
  flight, and after it converts every unit to a studio floating run folder ``units/N`` (``array_case.from_unit``).

Run folder: ``spec.json``, ``status.json``, ``array.json``, ``array/`` (imam_run.shared's own output: ``unit-N/``,
``farm/``, ``farm-tensions.jsonl.gz``, ``imam-shared.json``) and ``units/N/``.

The worker process must not be a daemon: the units are its child processes (the window starts it so).
"""
import json
import os
import time as _time
from pathlib import Path

PROGRESS_EVERY = 100
PERIOD_S = 0.01


class Stopped(Exception):
    """The stop request, raised in the farm's coordinator between periods."""


def _write(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def layout_and_farm(spec, f4c, imam_run, IL):
    """(layout, farm text, offsets, rotation, designs path) exactly as ``imam_run.shared`` builds them."""
    designs_path = Path(imam_run.DESIGNS)
    designs = json.loads(designs_path.read_text(encoding="utf-8"))
    rotation = f4c.wind_rotation()
    layout, text = IL.build(spec.array_layout, designs, designs.get("spacing_m", IL.SPACING_M), rotation_rad=rotation)
    return layout, text, IL.unit_offsets(layout, rotation), rotation, designs_path


def progress_farm(base, messages, pause, stop, status, units):
    """A subclass of the farm's coordinator (``f4c.SharedFarm``) that reports and obeys the window between periods."""
    clock = dict(previous=_time.time())

    class StudioFarm(base):
        def __call__(self, k, payloads):
            if stop.is_set():
                raise Stopped()
            while pause.is_set() and not stop.is_set():
                stop.wait(0.1)
            out = super().__call__(k, payloads)
            if k >= 0 and (k + 1) % PROGRESS_EVERY == 0:
                now = _time.time()
                seconds, clock["previous"] = (now - clock["previous"])/PROGRESS_EVERY, now
                status["periods"] = k + 1
                t = next(iter(payloads.values())).get("t", (k + 1)*PERIOD_S)
                messages.put(("step", k, dict(k=k, t=float(t), time_s=float(t), units_flying=len(payloads),
                                              mode_name=f"{len(payloads)} of {units} units flying"), seconds))
            return out
    return StudioFarm


def run(spec_dict, run_dir, messages, frames, pause, stop, threads=0):      # noqa: ARG001 (frames: none while flying)
    try:
        from . import resources
        resources.ensure_library()
        resources.task_modules()
        resources.floating_modules()
        import f3d
        f3d.machine_paths()              # addendum 8 record 1: before f4c imports openfast_libs; the units inherit the
        import f4c                       # OpenFAST paths (a packaged studio's own; the cloud's are left as they were)
        import imam_layout as IL
        import imam_run
        from . import __version__
        from . import array_case as AC
        from .runstore import library_identity
        from .spec import AIRCRAFT, ARRAY_LAYOUTS, Spec
        spec = Spec.from_dict(spec_dict)
        if spec.motion != "array_flight":
            raise ValueError(f"the array worker runs 'array_flight', not {spec.motion!r}")
        problems = spec.array_problems(cpus=os.cpu_count())          # this computer's threads (a process per unit)
        if problems:
            raise ValueError("; ".join(problems))
        problem = resources.disk_problem(spec, Path(run_dir).parent)     # addendum 5 (RS-5)
        if problem:
            raise ValueError(problem)
        problem = resources.farmwave_problem(spec)                       # addendum 11: arrays in waves
        if problem:
            raise ValueError(problem)
        build = Path(spec.makani_build) if spec.makani_build else None
        if build is None and os.environ.get("OPENFAWE_MAKANI_BUILD_OFFSHORE"):
            build = Path(os.environ["OPENFAWE_MAKANI_BUILD_OFFSHORE"])
        if build is None and os.name == "nt":
            build = resources.offshore_controller_build()
        layout, text, offsets, rotation, designs_path = layout_and_farm(spec, f4c, imam_run, IL)
    except Exception as error:  # noqa: BLE001
        import traceback
        messages.put(("error", f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}"))
        return
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=False)
    (path/"frames").mkdir()
    sea = None if spec.sea == "still" else "jonswap"
    array = AC.array_document(spec, spec.array_layout, rotation, offsets, text, designs_path, spec.sea)
    _write(path/"array.json", array)
    units = len(offsets)
    meta = dict(app="OpenFAWE Studio", version=__version__, spec=spec.to_dict(),
                mode="array whole flight (OF-0011 imam_run.shared: F3b's flights on one farm MoorDyn-C, in lockstep)",
                makani_build="" if build is None else str(build), library=library_identity(),
                array=dict(layout=spec.array_layout, label=ARRAY_LAYOUTS[spec.array_layout]["label"], units=units,
                           file="array.json"),
                case_file=AIRCRAFT[spec.aircraft]["file"], reference_area_m2=AIRCRAFT[spec.aircraft]["area_m2"],
                reference_chord_m=AIRCRAFT[spec.aircraft]["chord_m"],
                frames="each unit's own run folder under units/ (its TurnKey world); the farm's frame in array.json")
    _write(path/"spec.json", meta)
    status = dict(state="running", periods=0, units=units)
    _write(path/"status.json", status)
    messages.put(("started", str(path), dict(count=int(spec.max_periods or 144000), method="array", compute="cpu")))
    messages.put(("array", array))
    original = f4c.SharedFarm
    f4c.SharedFarm = progress_farm(original, messages, pause, stop, status, units)
    state, tick, result = "complete", _time.time(), None
    try:
        result = imam_run.shared(path/"array", spec.array_layout, int(spec.max_periods), str(designs_path),
                                 **({} if sea is None else dict(sea=sea)), **({} if build is None else dict(build=build)))
        rows = result["run"]["units"]
        status["units_status"] = {n: dict(status=r["status"], last_period=r.get("last_period"),
                                          **({"error": r["error"]} if "error" in r else {})) for n, r in rows.items()}
        broken = [n for n, r in rows.items() if r["status"] != "done"]
        if broken:
            state = "failed"
            status["error"] = "; ".join(f"unit {n}: {rows[n]['error'].get('type')}: {rows[n]['error'].get('text')}"
                                        for n in broken)
        status["judged"] = {n: dict(P1=(j.get("P1") or {}).get("passed"), E3=(j.get("E3") or {}).get("passed"),
                                    judged_passed=j.get("judged_passed")) for n, j in result["judged"].items()}
    except Stopped:
        state = "stopped"
    except Exception as error:  # noqa: BLE001
        state = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
    finally:
        f4c.SharedFarm = original
    status["wall_s_flight"] = _time.time() - tick
    converted = {}
    for n in offsets:
        unit_dir = path/"array"/f"unit-{n}"
        if not (unit_dir/"f3a-records.jsonl.gz.final.json").exists():
            converted[n] = dict(error="no final.json (the unit did not end its flight)")
            continue
        try:
            converted[n] = AC.from_unit(unit_dir, path/"units"/n, spec=spec, array=array, unit=n,
                                        frame_every=int(spec.flight_frame_every))
        except Exception as error:  # noqa: BLE001
            converted[n] = dict(error=f"{type(error).__name__}: {error}")
            if state == "complete":
                state = "failed"
                status["error"] = f"unit {n} not converted: {converted[n]['error']}"
    status.update(state=state, converted=converted, wall_s=_time.time() - tick)
    _write(path/"status.json", status)
    if state == "failed":
        messages.put(("failed", status.get("periods", 0), "array", str(status.get("error"))))
    else:
        messages.put(("finished", state))
