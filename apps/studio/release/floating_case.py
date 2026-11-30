"""OF-0018 addendum 3: a studio floating run folder (addendum 2's format) from an ``f3d.fly_tables`` run - node 3's
power-curve, ETM and other table flights - so that the bundled examples replay as the studio's own floating runs do.

  python apps/studio/release/floating_case.py RUN OUT_RUN [--frame-every 1000] [--flight-every 10] [--hover-every 100]
  (normally through ``make_case.py RUN OUT --floating ...``, which adds case.json and the CSV files)

RUN holds ``f3a-records.jsonl.gz``, its ``.final.json``, ``history.json`` (optional) and ``work/`` (the spar's input files
as the flight read them). One pass over the records, which are never all in memory:

* the kept periods are ``make_case.keep_periods``' (flying modes every ``flight_every`` periods, the others every
  ``hover_every``, every mode change, every period with a frame, the last); the kept records are the run's own, with the
  studio's derived columns added (``studio_ground_power_kW``, ``studio_motor_power_kW``, ``studio_ground_energy_MJ`` -
  ``platform_flight.energy_account`` over every record - and, on the spar, ``turnkey_worker.platform_motion``);
* ``status.json``'s energy account is over every record (as the studio's own run);
* a frame every ``frame_every`` periods and at the last: the airframe at the record's pose (``turnkey_worker.flight_frame``
  without a hook), ``base_x``, ``platform_azi``, the tether's ground end; the table flights have no wake;
* ``spec.json``: ``Spec(motion='floating_flight')`` with the platform, sea, Hs, Tp, seed and wind of the run's
  ``final.json``, the run's own mode names, and what the spec cannot say (``source_options``);
* ``floating.json``: as ``turnkey_worker.floating_scene``, the world origin from the first record's ``base_x``, the mooring
  from ``work/``'s MoorDyn file after its SHA-256 is checked against ``final.json``.
The table flights stored no wave field: the sea replays level (said in ``floating.json``).
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STUDIO = Path(__file__).resolve().parents[1]
REPO = STUDIO.parents[1]
for p in (REPO/"src", STUDIO, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

KINDS = {"still": ("oc3_spar", "still"), "regular": ("oc3_spar", "regular"), "jonswap": ("oc3_spar", "jonswap"),
         "fixed": ("oc3_spar_fixed", "jonswap"), "land-fixed": ("land_fixed", "jonswap")}
SPAR = ("still", "regular", "jonswap")
KNOWN_FINAL = {"end", "settings", "init", "wall_s", "records", "ground_z_g_m", "ground_z_set", "crosswind_swap", "inputs",
               "wind_speed_m_s", "messages", "message_xg_equals_record", "first_message_xg_difference",
               "g_origin_openfast_m", "mass_model"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spec_of(final, periods, name):
    """The studio spec closest to the run, and what it cannot say."""
    from openfawe_studio.spec import Spec
    inputs = final["inputs"]
    platform, sea = KINDS[inputs["kind"]]
    given = inputs.get("sea")                       # f3d.sea_of: only when the run was given a sea
    wind = final.get("wind_speed_m_s")
    spec = Spec(name=name, motion="floating_flight", platform=platform, sea=sea,
                hs_m=None if not given else float(given["hs_m"]), tp_s=None if not given else float(given["tp_s"]),
                wave_seed=None if inputs.get("wave_seed") is None else int(inputs["wave_seed"]),
                flight_wind_m_s=None if not wind else float(wind[1]), max_periods=int(periods)).validate()
    other = {k: v for k, v in final.items() if k not in KNOWN_FINAL}
    if final.get("crosswind_swap"):
        other["crosswind_swap"] = final["crosswind_swap"]
    return spec, without_local_paths(other)


def public_path(text):
    """OF-0018 addendum 9 record 1 (FP-4): an absolute path of the machine that flew (node 3's code folder, say) as its
    repository-relative tail from ``third_party/``, ``cases/``, ``docs/`` or ``src/``, else its file name; other text as
    it is."""
    value = str(text).replace("\\", "/")
    if not (value.startswith("/") or (len(value) > 2 and value[1] == ":" and value[2] == "/")):
        return text
    parts = value.split("/")
    for i, part in enumerate(parts):
        if part in ("third_party", "cases", "docs", "src"):
            return "/".join(parts[i:])
    return parts[-1]


def without_local_paths(value):
    """``value`` with every string that is an absolute path made ``public_path``'s (dicts and lists walked)."""
    if isinstance(value, dict):
        return {k: without_local_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_local_paths(v) for v in value]
    if isinstance(value, str):
        return public_path(value)
    return value


def scene_of(run, final, first_base_x):
    """``floating.json``'s scene from the run's own files (``turnkey_worker.floating_scene``'s fields)."""
    from openfawe_studio import turnkey_worker as TW
    inputs = final["inputs"]
    kind = inputs["kind"]
    out = dict(base=inputs.get("name") or {v: k for k, v in {"oc3-spar": "still", "oc3-spar-regular": "regular",
                                                             "oc3-spar-jonswap": "jonswap", "oc3-spar-fixed": "fixed",
                                                             "land-fixed": "land-fixed"}.items()}[kind],
               kind=kind, ground_z_g_m=float(final["ground_z_g_m"]), inputs=dict(inputs.get("inputs") or {}))
    if kind not in SPAR:
        return out
    import floating_view as FV
    from openfawe import floating_render as FR
    moordyn = Path(run).joinpath(*TW.SPAR_CASE)/TW.MOORDYN_FILE
    if sha(moordyn) != out["inputs"].get(TW.MOORDYN_FILE):
        raise ValueError(f"{moordyn}: its SHA-256 is not the one the flight recorded")
    x0 = np.asarray(first_base_x, dtype=float)
    origin, deck = FR.base_origin(x0, out["ground_z_g_m"])
    moor = FV.moordyn(moordyn)
    depth = -min(a[2] for a in moor["anchors"])
    out.update(base_x0=[float(v) for v in x0], origin_openfast_m=[float(v) for v in origin], deck_m=float(deck),
               sea_level_z_m=float(-origin[2]), mooring=dict(moor, file=TW.MOORDYN_FILE), depth_m=float(depth),
               seabed_z_m=float(-depth - origin[2]))
    for key in ("sea", "wave_seed", "mass_model", "hydrodyn_library"):
        if key in inputs:
            out[key] = inputs[key]
    return out


def from_f3d(run, out_run, *, name=None, frame_every=1000, flight_every=10, hover_every=100):
    """Write the studio floating run folder ``out_run`` from the f3d run ``run``; returns a summary."""
    from openfawe.aero.aircraft import load_aircraft
    from openfawe.flight.makani_interface import G_TO_WORLD
    from openfawe.ground import turnkey as T
    from openfawe_studio import __version__, resources
    from openfawe_studio import turnkey_worker as TW
    from openfawe_studio.spec import AIRCRAFT
    from make_case import FLYING
    resources.task_modules()
    resources.floating_modules()
    import platform_flight as PFL
    run, out = Path(run), Path(out_run)
    final = json.loads((run/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
    history = json.loads((run/"history.json").read_text(encoding="utf-8")) if (run/"history.json").exists() else {}
    names_str = {str(k): v for k, v in final["settings"]["mode_names"].items()}
    names = {int(k): v for k, v in names_str.items()}
    periods = int(final["records"])
    spec, other = spec_of(final, periods, name or run.name)
    spar = final["inputs"]["kind"] in SPAR
    wing = load_aircraft(resources.path(AIRCRAFT[spec.aircraft]["file"])).wing
    wind = G_TO_WORLD@np.asarray(final["settings"]["wind_g_m_s"], dtype=float)
    out.mkdir(parents=True, exist_ok=False)
    (out/"frames").mkdir()
    account, cumulative = {}, dict(ground=0.0, motor=0.0)
    kept, frames, previous, last, first_base_x, expected = 0, [], None, None, None, 0
    ground_sum = 0.0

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

    with gzip.open(run/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream, \
            (out/"records.jsonl").open("w", encoding="utf-8", newline="\n") as target:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            k = int(record["k"])
            if k != expected:
                raise ValueError(f"the records are not k = 0, 1, 2, ...: {k} after {expected - 1}")
            expected += 1
            if first_base_x is None:
                first_base_x = record["base_x"]
            ground_sum += float(record["power_ground_energy_J"])
            PFL.energy_account(account, cumulative, record, names)          # as turnkey_worker's on_record
            electrical = record.get("power_electrical_J")
            electrical = float(sum(electrical) if isinstance(electrical, list) else (electrical or 0.0))
            record.update(studio_ground_power_kW=float(record["power_ground_energy_J"])/T.PERIOD_S/1e3,
                          studio_motor_power_kW=electrical/T.PERIOD_S/1e3, studio_ground_energy_MJ=cumulative["ground"]/1e6)
            if spar:
                record.update(TW.platform_motion(record["base_x"]))
            number = record.get("flight_mode", record.get("controller_flight_mode"))
            mode = names_str.get(str(number), str(number))
            every = flight_every if mode.startswith(FLYING) else hover_every
            framed = k % int(frame_every) == 0
            if framed:
                frame_of(record, mode)
            if k % every == 0 or mode != previous or framed:
                target.write(json.dumps(record, default=float) + "\n")
                kept += 1
                last = None
            else:
                last = (record, mode)
            previous = mode
        if last is not None:                          # the last period, kept and framed
            record, mode = last
            target.write(json.dumps(record, default=float) + "\n")
            kept += 1
        if expected and (expected - 1) not in frames:
            frame_of(record, mode)
    if expected != periods:
        raise ValueError(f"final.json says {periods} records, the file has {expected}")
    energy = PFL.energy_report(account)
    status = dict(state="complete", periods=periods, end=final["end"], energy=energy, wall_s=final.get("wall_s"),
                  converted=dict(what="OF-0018 addendum 3: converted from an f3d table flight", run=run.name,
                                 ground_energy_sum_J=ground_sum, records_kept=kept, frames=len(frames),
                                 history_status=history.get("status"), history_passed=history.get("passed")))
    (out/"status.json").write_text(json.dumps(status, indent=1, default=str) + "\n", encoding="utf-8")
    (out/"settings.json").write_text(json.dumps(final["settings"], indent=1, default=str) + "\n", encoding="utf-8")
    scene = scene_of(run, final, first_base_x)
    scene.update(what="OF-0018 addendum 2: the floating whole flight's platform, sea and mooring (the scene's data)",
                 platform=spec.platform, sea=spec.sea if final["inputs"]["kind"] in SPAR else None,
                 ground_z_set=final.get("ground_z_set"), wind_speed_m_s=final.get("wind_speed_m_s"),
                 converted_from=run.name, waves="none stored: the table flight saved no wave field; the sea replays level")
    (out/"floating.json").write_text(json.dumps(scene, indent=1, default=str) + "\n", encoding="utf-8")
    meta = dict(app="OpenFAWE Studio", version=__version__, spec=spec.to_dict(),
                mode="floating whole flight (TurnKey, F3d's table flight)", makani_build="",
                mode_names=names_str, power_system=True, blown_wing=True, case_file=AIRCRAFT[spec.aircraft]["file"],
                reference_area_m2=AIRCRAFT[spec.aircraft]["area_m2"], reference_chord_m=AIRCRAFT[spec.aircraft]["chord_m"],
                aerodynamics="Makani aerodynamic database (m600_aswing_baseline, spoiler offsets, hover model)",
                floating=dict(base=scene["base"], kind=scene["kind"], file="floating.json"),
                source=dict(folder=run.name, commit=(history.get("code_start") or {}).get("commit")
                            if isinstance(history.get("code_start"), dict) else history.get("code_start"),
                            options=other, converted="OF-0018 addendum 3"),
                frames="TurnKey world (z up, the deck point at the start); body frame x_downstream_y_span_z_up (the case "
                       "frame); the platform in floating.json")
    (out/"spec.json").write_text(json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8")
    return dict(periods=periods, kept=kept, frames=len(frames), net_ground_energy_J=energy["net_ground_energy_J"],
                ground_energy_sum_J=ground_sum)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="floating_case.py")
    ap.add_argument("run")
    ap.add_argument("out_run")
    ap.add_argument("--frame-every", type=int, default=1000)
    ap.add_argument("--flight-every", type=int, default=10)
    ap.add_argument("--hover-every", type=int, default=100)
    a = ap.parse_args(argv)
    print(json.dumps(from_f3d(a.run, a.out_run, frame_every=a.frame_every, flight_every=a.flight_every,
                              hover_every=a.hover_every), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())


def make_floating_case(run, out, *, name, title, commit=None, machine=None, flight_every=10, hover_every=100,
                       frame_every=1000, note=None):
    """``make_case.py RUN OUT --floating``: OUT/run from ``from_f3d``, and make_case's ``case.json``,
    ``energy-by-mode.csv`` and ``trajectory.csv`` from it (the same columns), with the platform's place in case.json."""
    import csv
    from openfawe.flight.makani_interface import G_TO_WORLD
    run, out = Path(run), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if (run/"spec.json").exists():
        raise SystemExit("--floating packs an f3d run folder (f3a-records.jsonl.gz); a studio run is packed without it")
    summary = from_f3d(run, out/"run", name=name, frame_every=frame_every, flight_every=flight_every, hover_every=hover_every)
    target = out/"run"
    meta = json.loads((target/"spec.json").read_text(encoding="utf-8"))
    status = json.loads((target/"status.json").read_text(encoding="utf-8"))
    scene = json.loads((target/"floating.json").read_text(encoding="utf-8"))
    if scene.get("hydrodyn_library"):                 # RS-3: no local path in a pack
        scene["hydrodyn_library"] = Path(str(scene["hydrodyn_library"]).replace("\\", "/")).name
        (target/"floating.json").write_text(json.dumps(scene, indent=1, default=str) + "\n", encoding="utf-8")
    names = meta["mode_names"]
    kept = [json.loads(line) for line in (target/"records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    energy = status.get("energy") or {}
    by_mode = energy.get("by_mode") or {}
    if by_mode:
        fields = sorted({key for row in by_mode.values() for key, value in row.items() if not isinstance(value, dict)})
        with (out/"energy-by-mode.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["mode"] + fields)
            for mode, row in by_mode.items():
                writer.writerow([mode] + [row.get(f, "") for f in fields])
    mode_of = lambda r: names.get(str(r.get("flight_mode", r.get("controller_flight_mode"))))      # noqa: E731
    with (out/"trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["period", "time_s", "mode", "x_m", "y_m", "z_m"] + [f"R{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
                        + ["airspeed_m_s", "alpha_rad", "beta_rad", "tension_bridle_N", "free_length_m"])
        for record in kept:
            position = G_TO_WORLD@np.asarray(record["Xg"], float)
            rotation = np.asarray(record["rotation"], float).reshape(3, 3)
            writer.writerow([int(record["k"]), repr(float(record["t"])), mode_of(record)]
                            + [repr(float(v)) for v in position] + [repr(float(v)) for v in rotation.ravel()]
                            + [repr(float(record[key])) if isinstance(record.get(key), (int, float)) else ""
                               for key in ("airspeed_m_s", "alpha_rad", "beta_rad", "tension_bridle_N", "free_length")])
    case = dict(name=name, title=title, aircraft="Makani M600 (OpenFAWE's reconstruction)", aerodynamics=meta.get("aerodynamics"),
                platform=dict(spec=meta["spec"]["platform"], base=scene["base"], kind=scene["kind"], sea=scene.get("sea"),
                              waves=scene.get("waves")),
                power_system=True, periods=summary["periods"], period_s=0.01,
                duration_s=float(kept[-1]["t"]) + 0.01 if kept else 0.0, end=status.get("end"),
                net_ground_energy_J=energy.get("net_ground_energy_J"), net_mean_ground_power_W=energy.get("net_mean_ground_power_W"),
                energy_signs=energy.get("signs"),
                thinning=dict(flying_modes_every_periods=flight_every, other_modes_every_periods=hover_every,
                              frames_every_periods=frame_every,
                              also_kept="every mode change, every period with a stored frame, the last period",
                              records_kept=summary["kept"], records_in_run=summary["periods"], frames=summary["frames"]),
                source=dict(run=run.name, commit=commit, machine=machine, converted="OF-0018 addendum 3",
                            options=meta["source"].get("options")), note=note)
    (out/"case.json").write_text(json.dumps(case, indent=1, default=str) + "\n", encoding="utf-8")
    return case
