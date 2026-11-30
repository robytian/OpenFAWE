"""OF-0018 addendum 4: an array run's units as studio floating run folders, and the array's own ``array.json``.

``imam_run.shared`` writes every unit's flight as F3b's records (``unit-N/f3a-records.jsonl.gz`` and its ``.final.json``)
and the farm's line tensions (``farm-tensions.jsonl.gz``). ``from_unit`` writes ``units/N/`` in the studio's floating
format (addendum 2): every record, with the studio's derived columns (``studio_ground_power_kW``,
``studio_motor_power_kW``, ``studio_ground_energy_MJ`` - ``platform_flight.energy_account`` over every record - and the
platform's six motions, ``turnkey_worker.platform_motion``), a frame every ``frame_every`` periods and the last, and a
``floating.json`` whose platform is the unit's spar. A unit on the shared mooring has no mooring of its own: its lines are
the farm's, drawn in the whole-field view from ``array.json`` (``mooring`` is None in the unit's ``floating.json``).

Frames: each unit's own TurnKey world (z up, its deck point at the start); ``floating_render.unit_to_farm`` takes them to
the farm's frame (OpenFAST's axes; the unit's station at its ``offset``).
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "openfawe.studio.array/1"


def farm_layout(text):
    """The farm MoorDyn file's points, lines, line type and depth (``floating_view.moordyn_farm``), JSON-ready."""
    import floating_view as FV
    farm = FV.moordyn_farm(text)
    return dict(farm, points={str(k): v for k, v in farm["points"].items()})


def layout_of(array):
    """``floating_view.moordyn_farm``'s dict from ``array.json``'s farm (point ids back to integers)."""
    farm = dict(array["farm"])
    farm["points"] = {int(k): v for k, v in farm["points"].items()}
    return farm


def array_document(spec, layout_name, rotation, offsets, text, designs_path, sea):
    return dict(schema=SCHEMA, what="OF-0018 addendum 4: a shared-mooring array (imam_run.shared)", name=spec.name,
                layout=layout_name, units=sorted(offsets, key=int), offsets_m={k: [float(v) for v in o] for k, o in offsets.items()},
                rotation_rad=float(rotation), sea=sea, farm_file=text, farm=farm_layout(text),
                designs=dict(file=Path(designs_path).name, sha256=hashlib.sha256(Path(designs_path).read_bytes()).hexdigest()),
                unit_folders={k: f"units/{k}" for k in offsets}, source="array/ (imam_run.shared's own output)")


def unit_scene(final, first_base_x, array, unit):
    """The unit's ``floating.json``: its spar (no mooring of its own), the sea and seabed levels in its world frame."""
    from openfawe import floating_render as FR
    x0 = np.asarray(first_base_x, dtype=float)
    ground_z = float(final["ground_z_g_m"])
    origin, deck = FR.base_origin(x0, ground_z)
    depth = float(array["farm"]["depth_m"])
    sea = array.get("sea") or "still"
    return dict(what="OF-0018 addendum 4: an array unit's platform (the farm's lines are in array.json)",
                base="oc3-spar" if sea == "still" else "oc3-spar-jonswap", kind=sea, ground_z_g_m=ground_z, inputs={},
                base_x0=[float(v) for v in x0], origin_openfast_m=[float(v) for v in origin], deck_m=float(deck),
                sea_level_z_m=float(-origin[2]), mooring=None, depth_m=depth, seabed_z_m=float(-depth - origin[2]),
                platform="oc3_spar", sea=sea, mass_model=final.get("mass_model"), ground_z_set=final.get("ground_z_set"),
                array=dict(unit=str(unit), offset_m=array["offsets_m"][str(unit)], file="../../array.json"),
                waves="none stored: the array's units save no wave field; the sea replays level")


FLYING = ("Trans", "Crosswind")                   # make_case.FLYING: the flying modes' names begin so


def frame_intervals(frame_every):
    """Spec's frame intervals for a converted run: ``flight_frame_every`` = ``frame_every`` and the wake interval (the
    table flights have no wake) the smallest multiple of it not below the spec's default, so that the spec validates
    (addendum 7 record 1: 1 000 with the default 200 did not); 200 for 50, 100 and 200, as before."""
    from .spec import Spec
    every = int(frame_every)
    default = int(Spec().wake_frame_every)
    return dict(flight_frame_every=every, wake_frame_every=every*max(1, -(-default//every)))


def from_unit(unit_dir, out_run, *, spec, array, unit, frame_every=100, flight_every=1, hover_every=1):
    """Write the studio floating run folder ``out_run`` from ``imam_run.shared``'s ``unit_dir``; returns a summary.
    Addendum 7 (opt-in): ``flight_every``/``hover_every`` keep a record every that many periods in the flying modes and
    the others, every mode change, every framed period and the last (``make_case.keep_periods``' rule); 1 and 1 keep
    every record (addendum 4)."""
    from openfawe.aero.aircraft import load_aircraft
    from openfawe.flight.makani_interface import G_TO_WORLD
    from openfawe.ground import turnkey as T
    from . import __version__, resources
    from . import turnkey_worker as TW
    from .spec import AIRCRAFT, Spec
    resources.task_modules()
    import platform_flight as PFL
    unit_dir, out = Path(unit_dir), Path(out_run)
    final = json.loads((unit_dir/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
    names_str = {str(k): v for k, v in final["settings"]["mode_names"].items()}
    names = {int(k): v for k, v in names_str.items()}
    wing = load_aircraft(resources.path(AIRCRAFT[spec.aircraft]["file"])).wing
    wind = G_TO_WORLD@np.asarray(final["settings"]["wind_g_m_s"], dtype=float)
    out.mkdir(parents=True, exist_ok=False)
    (out/"frames").mkdir()
    account, cumulative = {}, dict(ground=0.0, motor=0.0)
    frames, first_base_x, expected, ground_sum, record, mode = [], None, 0, 0.0, None, None
    thin = int(flight_every) > 1 or int(hover_every) > 1
    previous, last, kept = None, None, 0

    def frame_of(record, mode):
        rotation = np.asarray(record["rotation"], dtype=float)
        position = G_TO_WORLD@np.asarray(record["Xg"], dtype=float)
        arrays, _ = TW.flight_frame(wing, None, rotation, position)
        force = rotation@np.asarray(record.get("held_aero_force_body_N", record.get("aero_force_body_N",
                                                                                     record["held_force_body_N"])), dtype=float)
        terminal = record.get("terminal_point_Xg_m")
        ground = G_TO_WORLD@np.asarray(terminal, dtype=float) if terminal is not None else np.full(3, np.nan)
        frame = dict(step=int(record["k"]), time_s=float(record["t"]), rotation=rotation, position=position, **arrays,
                     force=force, line=np.zeros((0, 3)), ground=ground, wind=wind, mode=mode,
                     base_x=np.asarray(record["base_x"], dtype=float), platform_azi=float(record.get("platform_azi") or 0.0))
        np.savez(out/"frames"/f"frame_{frame['step']:06d}.npz", **frame)
        frames.append(frame["step"])

    with gzip.open(unit_dir/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream, \
            (out/"records.jsonl").open("w", encoding="utf-8", newline="\n") as target:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            k = int(record["k"])
            if k != expected:
                raise ValueError(f"unit {unit}: the records are not k = 0, 1, 2, ...: {k} after {expected - 1}")
            expected += 1
            if first_base_x is None:
                first_base_x = record["base_x"]
            ground_sum += float(record["power_ground_energy_J"])
            PFL.energy_account(account, cumulative, record, names)
            electrical = record.get("power_electrical_J")
            electrical = float(sum(electrical) if isinstance(electrical, list) else (electrical or 0.0))
            record.update(studio_ground_power_kW=float(record["power_ground_energy_J"])/T.PERIOD_S/1e3,
                          studio_motor_power_kW=electrical/T.PERIOD_S/1e3, studio_ground_energy_MJ=cumulative["ground"]/1e6)
            record.update(TW.platform_motion(record["base_x"]))
            number = record.get("flight_mode", record.get("controller_flight_mode"))
            mode = names_str.get(str(number), str(number))
            framed = k % int(frame_every) == 0
            if framed:
                frame_of(record, mode)
            if not thin:
                target.write(json.dumps(record, default=float) + "\n")
                kept += 1
            else:
                every = int(flight_every) if mode.startswith(FLYING) else int(hover_every)
                if k % every == 0 or mode != previous or framed:
                    target.write(json.dumps(record, default=float) + "\n")
                    kept += 1
                    last = None
                else:
                    last = record
                previous = mode
        if thin and last is not None:                 # the last period, kept
            target.write(json.dumps(last, default=float) + "\n")
            kept += 1
    if record is not None and (expected - 1) not in frames:
        frame_of(record, mode)
    energy = PFL.energy_report(account)
    status = dict(state="complete", periods=expected, end=final["end"], energy=energy, wall_s=final.get("wall_s"),
                  array=dict(unit=str(unit), ground_energy_sum_J=ground_sum, frames=len(frames),
                             **({} if not thin else dict(records_kept=kept, flight_every=int(flight_every),
                                                         hover_every=int(hover_every)))))
    (out/"status.json").write_text(json.dumps(status, indent=1, default=str) + "\n", encoding="utf-8")
    (out/"settings.json").write_text(json.dumps(final["settings"], indent=1, default=str) + "\n", encoding="utf-8")
    if first_base_x is None:
        raise ValueError(f"unit {unit}: no records")
    scene = unit_scene(final, first_base_x, array, unit)
    (out/"floating.json").write_text(json.dumps(scene, indent=1, default=str) + "\n", encoding="utf-8")
    unit_spec = Spec(name=f"{spec.name} - unit {unit}", motion="floating_flight", platform="oc3_spar", sea=array.get("sea") or "still",
                     max_periods=int(spec.max_periods), **frame_intervals(frame_every)).validate()
    meta = dict(app="OpenFAWE Studio", version=__version__, spec=unit_spec.to_dict(),
                mode=f"array unit {unit} (TurnKey, F3b's flight on the shared mooring)", makani_build="",
                mode_names=names_str, power_system=True, blown_wing=True, case_file=AIRCRAFT[spec.aircraft]["file"],
                reference_area_m2=AIRCRAFT[spec.aircraft]["area_m2"], reference_chord_m=AIRCRAFT[spec.aircraft]["chord_m"],
                aerodynamics="Makani aerodynamic database (m600_aswing_baseline, spoiler offsets, hover model)",
                floating=dict(base=scene["base"], kind=scene["kind"], file="floating.json"),
                array=dict(unit=str(unit), file="../../array.json", layout=array["layout"]),
                frames="the unit's TurnKey world (z up, its deck point at the start); body frame x_downstream_y_span_z_up "
                       "(the case frame); the platform in floating.json, the farm in array.json")
    (out/"spec.json").write_text(json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8")
    return dict(unit=str(unit), periods=expected, frames=len(frames), net_ground_energy_J=energy["net_ground_energy_J"],
                ground_energy_sum_J=ground_sum, end=final["end"])


def from_imam(run, out_run, *, name=None, frame_every=1000, flight_every=10, hover_every=100):
    """Addendum 7: a studio array run folder ``out_run`` from an ``imam_run.shared`` run (``imam-shared.json``,
    ``unit-N/``, ``farm-tensions.jsonl.gz``): ``array.json`` from the run's own JSON (layout, places, turn, farm file),
    every unit through ``from_unit`` (thinned), the farm's tension log copied, ``spec.json`` and ``status.json``."""
    import shutil
    from . import __version__, resources
    from .spec import AIRCRAFT, ARRAY_LAYOUTS, Spec
    resources.floating_modules()                      # floating_view (farm_layout)
    run, out = Path(run), Path(out_run)
    source = json.loads((run/"imam-shared.json").read_text(encoding="utf-8"))
    layout = source["layout"]
    if layout not in ARRAY_LAYOUTS:
        raise ValueError(f"layout {layout!r} is not one the studio flies ({', '.join(ARRAY_LAYOUTS)})")
    sea = source.get("sea") or "still"
    spec = Spec(name=name or run.name, motion="array_flight", platform="oc3_spar", sea=sea, array_layout=layout,
                max_periods=int(source.get("periods") or 0), **frame_intervals(frame_every)).validate()
    offsets = {str(k): [float(v) for v in o] for k, o in source["offsets_m"].items()}
    array = dict(schema=SCHEMA, what="OF-0018 addendum 7: a shared-mooring array (imam_run.shared), converted", name=spec.name,
                 layout=layout, units=sorted(offsets, key=int), offsets_m=offsets, rotation_rad=float(source["rotation_rad"]),
                 sea=sea, farm_file=source["farm_file"], farm=farm_layout(source["farm_file"]),
                 designs=dict(file="designs.json", values=source.get("designs")), unit_folders={k: f"units/{k}" for k in offsets},
                 source=dict(folder=run.name, converted="OF-0018 addendum 7"))
    out.mkdir(parents=True, exist_ok=False)
    (out/"frames").mkdir()
    (out/"array.json").write_text(json.dumps(array, indent=1, default=str) + "\n", encoding="utf-8")
    converted = {}
    for n in array["units"]:
        converted[n] = from_unit(run/f"unit-{n}", out/"units"/n, spec=spec, array=array, unit=n, frame_every=frame_every,
                                 flight_every=flight_every, hover_every=hover_every)
    (out/"array").mkdir()
    if (run/"farm-tensions.jsonl.gz").exists():
        shutil.copy2(run/"farm-tensions.jsonl.gz", out/"array"/"farm-tensions.jsonl.gz")
    judged = {n: dict(P1=(j.get("P1") or {}).get("passed"), E3=(j.get("E3") or {}).get("passed"),
                      judged_passed=j.get("judged_passed")) for n, j in source.get("judged", {}).items()}
    status = dict(state="complete", periods=max((c["periods"] for c in converted.values()), default=0), units=len(offsets),
                  units_status={n: dict(status=r.get("status"), last_period=r.get("last_period"))
                                for n, r in source["run"]["units"].items()},
                  judged=judged, converted=converted, wall_s_flight=source.get("wall_s"))
    (out/"status.json").write_text(json.dumps(status, indent=1, default=str) + "\n", encoding="utf-8")
    meta = dict(app="OpenFAWE Studio", version=__version__, spec=spec.to_dict(),
                mode="array whole flight (OF-0011 imam_run.shared), converted (OF-0018 addendum 7)", makani_build="",
                array=dict(layout=layout, label=ARRAY_LAYOUTS[layout]["label"], units=len(offsets), file="array.json"),
                case_file=AIRCRAFT[spec.aircraft]["file"], reference_area_m2=AIRCRAFT[spec.aircraft]["area_m2"],
                reference_chord_m=AIRCRAFT[spec.aircraft]["chord_m"], source=dict(folder=run.name),
                frames="each unit's own run folder under units/ (its TurnKey world); the farm's frame in array.json")
    (out/"spec.json").write_text(json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8")
    return dict(units=converted, layout=layout, sea=sea)
