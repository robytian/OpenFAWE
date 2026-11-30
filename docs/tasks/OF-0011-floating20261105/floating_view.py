"""OF-0011 revision 7 addendum 30 and its supplement 1: pictures of a floating flight with the platform in them
(``openfawe.floating_render``).

  floating_view.py extract RUN_DIR OUT.json [--every N] [--also K,K,...]
      Standard library only (it is run where the records are): from RUN_DIR/records.jsonl.gz every N-th period
      (default 20) and the periods K, the fields a picture needs - the kite's and the platform's poses, the tether's
      ends and nodes.
  floating_view.py waves SEASTATE.dat DEPTH_M G_M_S2 OUT.npz [--sha256 HEX]
      The wave field of a flown case from its own SeaState input file (``floating.wave_field``), through SeaState's C
      binding: the elevation at the reference point over the whole wave period, with SeaState's own values at its
      grid's nodes kept beside it (check V-6, written to OUT.json). ``--sha256``: the file's digest as the run recorded
      it; another file is refused.
  floating_view.py times WAVES.npz WORK_DIR OUT.json [--floating oc3-spar-jonswap] [--t-max 1620]
      Check V-7: the flight's own HydroDyn, built as a flight builds it (``f3d.make_base``; needs the OpenFAST libraries),
      gives the elevation at the platform's reference point (its channel Wave1Elev) at the flight's time t; the wave
      field is compared with it at wave time steps and between them.
  floating_view.py render EXTRACT.json FLOATING_INPUTS.json MOORDYN.dat STATE.npz OUT_DIR [--views overview,flight,kite,station,below]
                          [--waves WAVES.npz] [--wake-colour magnitude|signed] [--labels on]
      One wake state (``wake-states/*.npz`` or a wake frame with the same fields) drawn with the platform: a PNG a
      view in OUT_DIR, and beside them ``<state>.json`` with what was drawn from which period and the checks.

  floating_view.py farm IMAM_VORTEX.json OUT_DIR --unit N EXTRACT.json FLOATING_INPUTS.json STATE.npz [--unit ...]
                        [--views overview,flight,top,below] [--wake-colour magnitude|signed]
      Several units of one ``imam_vortex.py`` run in one picture (supplement 3), in the farm's frame: each unit's
      state of the same period, the farm's mooring from the MoorDyn input the run kept (``farm_file``), the shared
      line's clump where it hangs in static equilibrium between its two lines (the records do not hold it; the
      file's own position is only MoorDyn's start). ``<state>-farm.json`` beside the pictures; exit status 1 when
      one of its judged checks (V-2, V-3, V-4', V-8) does not pass.

Needs PyVista for ``render`` and ``farm``. Nothing here changes a computation.
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

KEEP = ("k", "t", "position_cm_m", "rotation", "velocity_cm_m_s", "whole_mode", "flight_mode", "tension_anchor_N", "free_length",
        "payout_m", "platform_azi", "origin_g_m", "Xg", "mooring_force_N", "airspeed_m_s", "tether_nodes_Xg_m", "tether_ends_Xg_m",
        "contacts", "base_x")
VIEWS = ("overview", "flight", "kite", "station", "below")
POF = HERE.parent/"OF-0009-pof20261019"                # the earlier white figures' airframe and colours
SEA_HALF_M = 950.0                                     # the square of sea and seabed drawn: the anchors are 854 m out
SIZE = (2400, 1350)
SMOOTH = True                                          # supersampling, as the earlier white figures


def extract(run_dir, out_path, every=20, also=()):
    also, rows = {int(k) for k in also}, []
    with gzip.open(Path(run_dir)/"records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index % every and index not in also:
                continue
            record = json.loads(line)
            row = {key: record.get(key) for key in KEEP}
            balance = record.get("base_balance") or {}
            row["tether_point_g_m"] = balance.get("tether_point_g_m")
            rows.append(row)
    Path(out_path).write_text(json.dumps(dict(run=Path(run_dir).name, every=every, also=sorted(also), rows=rows)), encoding="utf-8")
    return len(rows)


def moordyn(path):
    """Anchors (fixed points) and fairleads (vessel points) by line, the lines' length, and the line type's diameter,
    mass per length and EA, of a MoorDyn v2 input file with one line type."""
    section, types, points, lines = None, {}, {}, []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        text = raw.strip()
        if text.startswith("---"):
            upper = text.upper()
            section = ("types" if "LINE TYPES" in upper else "points" if "POINTS" in upper or "CONNECTION" in upper
                       else "lines" if "LINES" in upper else None)
            continue
        words = text.split()
        if section is None or not words or words[0].startswith("(") or not (words[0][0].isdigit() or section == "types"):
            continue
        try:
            if section == "types" and len(words) >= 4:
                types[words[0]] = dict(diameter_m=float(words[1]), mass_kg_m=float(words[2]), EA_N=float(words[3]))
            elif section == "points":
                points[int(words[0])] = (words[1].lower(), [float(v) for v in words[2:5]])
            elif section == "lines":
                lines.append(dict(type=words[1], a=int(words[2]), b=int(words[3]), length_m=float(words[4])))
        except ValueError:
            continue
    anchors, fairleads = [], []
    for line in lines:
        ends = {points[line["a"]][0]: points[line["a"]][1], points[line["b"]][0]: points[line["b"]][1]}
        fixed = next(v for k, v in ends.items() if k.startswith(("fix", "anchor")))
        vessel = next(v for k, v in ends.items() if k.startswith(("ves", "body", "coupled")))
        anchors.append(fixed)
        fairleads.append(vessel)
    kinds = {line["type"] for line in lines}
    lengths = {line["length_m"] for line in lines}
    if len(kinds) != 1 or len(lengths) != 1:
        raise ValueError("one line type and one length are expected")
    return dict(anchors=anchors, fairleads=fairleads, length_m=lengths.pop(), **types[kinds.pop()])


def waves(seastate_path, depth_m, g, out_path, sha256=None, checks=200):
    """The wave field of the SeaState input file, saved; returns the report of V-6."""
    for p in (REPO/"src",):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from openfawe.floating import wave_field as WF
    from openfawe.floating.seastate_binding import SeaStateBinding
    settings = WF.seastate_settings(seastate_path)
    if sha256 is not None and settings["sha256"] != sha256:
        raise SystemExit(f"not the run's SeaState file: {settings['sha256']} is not {sha256}")
    out = Path(out_path)
    binding = SeaStateBinding()
    try:
        binding.init(seastate_path, str(out.parent/"seastate"/"ss"), 0.01, settings["t_max_s"] - 30.0, float(g), 1025.0,
                     float(depth_m), 0.0)
        field = WF.from_seastate(binding, settings, float(depth_m), float(g), checks=checks)
    finally:
        binding.end()
    field.save(out)
    worst = WF.check(field)
    report = dict(what="OF-0011 revision 7 addendum 30 supplement 1, V-6: the wave field from the SeaState file against "
                       "SeaState's own values at its grid's nodes and time steps",
                  seastate_sha256=settings["sha256"], direction_deg=settings["direction_deg"], wave_period_s=field.period_s,
                  samples=len(field.series), four_sigma_m=field.significant_height_m(), checks=len(field.checks),
                  greatest_difference_m=worst, bound_m=1e-3, passed=bool(worst is not None and worst <= 1e-3))
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def tether_s_own_period(tether_end, kite_then, kite_of_the_state):
    """Reported beside V-2: a tether drawn from another period than the state's ends where the kite was then - its end
    against the record's kite of the tether's own period, and how far the kite has moved since (a flight records its
    tether every 100 periods unless ``--tether-nodes-every`` asks for more)."""
    import numpy as np
    return dict(end_to_the_kite_origin_of_the_tether_s_own_period_m=float(np.linalg.norm(np.asarray(tether_end) - kite_then)),
                kite_moved_since_the_tether_s_period_m=float(np.linalg.norm(np.asarray(kite_of_the_state) - kite_then)))


def induced_by_a_kept_wake(points, wake, rings=None, core_model=0, wake_radii=0.0, ring_core_m=0.0):
    """The velocity [n, 3] that one unit's kept wake - ``wake`` and ``rings``: (nodes, edges, circulation) - induces at
    ``points``: the production kernel's direct sum (``aero.vortex.segments_velocity``, NumPy) with the state's own core
    model and radii. For V-9: what the other unit's kite would feel of this wake. Edges of no length are left out."""
    import numpy as np
    for p in (REPO/"src",):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from openfawe.aero.vortex import CoreModel, segments_velocity
    points = np.atleast_2d(np.asarray(points, dtype=float))
    total = np.zeros_like(points)
    for part, radii in ((wake, wake_radii), (rings, ring_core_m)):
        if part is None or not len(part[1]):
            continue
        nodes, edges, gamma = (np.asarray(part[0], dtype=float), np.asarray(part[1], dtype=int), np.asarray(part[2], dtype=float))
        keep = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1) > 0.0
        radii = np.broadcast_to(np.asarray(radii, dtype=float), (len(edges),))[keep]
        total += segments_velocity(points, nodes, edges[keep], gamma[keep], model=CoreModel(int(core_model)), core_radius=radii,
                                   singularity="zero")
    return total


FARM_VIEWS = ("overview", "flight", "top", "below")
STRAIN_BOUND = 0.01                 # V-4'': no drawn line stretched by more than this at its upper end (an OC3 line at rest: 0.24 %)


def moordyn_farm(text):
    """A farm's MoorDyn v2 input (one line type): the points by id - dict(kind 'fixed' | 'unit' | 'free', unit, xyz) -
    the lines - dict(id, a, b, length_m) - the line type's diameter, mass per length and EA, and the water depth."""
    section, types, points, lines, depth = None, {}, {}, [], None
    for raw in str(text).splitlines():
        line = raw.strip()
        if line.startswith("---"):
            upper = line.upper()
            section = ("types" if "LINE TYPES" in upper else "points" if "POINTS" in upper or "CONNECTION" in upper
                       else "lines" if "LINES" in upper else "options" if "OPTIONS" in upper else None)
            continue
        words = line.split()
        if section is None or not words or words[0].startswith("("):
            continue
        if section == "options":
            if len(words) >= 2 and words[1].lower() == "wtrdpth":
                depth = float(words[0])
            continue
        if not (words[0][0].isdigit() or section == "types"):
            continue
        try:
            if section == "types" and len(words) >= 4:
                types[words[0]] = dict(diameter_m=float(words[1]), mass_kg_m=float(words[2]), EA_N=float(words[3]))
            elif section == "points":
                attachment = words[1].lower()
                kind = ("fixed" if attachment in ("fixed", "fix", "anchor") else "free" if attachment in ("free", "connect", "point")
                        else "unit" if attachment.startswith("turbine") else None)
                if kind is None:
                    raise ValueError(f"a point attached to {words[1]}")
                points[int(words[0])] = dict(kind=kind, unit=int(attachment[len("turbine"):]) if kind == "unit" else None,
                                             xyz=[float(v) for v in words[2:5]], mass_kg=float(words[5]) if len(words) > 5 else 0.0,
                                             volume_m3=float(words[6]) if len(words) > 6 else 0.0)
            elif section == "lines":
                lines.append(dict(id=int(words[0]), type=words[1], a=int(words[2]), b=int(words[3]), length_m=float(words[4])))
        except ValueError as error:
            if "attached" in str(error):
                raise
            continue
    kinds = {line["type"] for line in lines}
    if len(kinds) != 1 or not lines or depth is None or any(line[end] not in points for line in lines for end in ("a", "b")):
        raise ValueError("a farm mooring with one line type, its points and the water depth is expected")
    return dict(points=points, lines=lines, depth_m=depth, **types[kinds.pop()])


def farm(imam_path, out_dir, unit_files, views=FARM_VIEWS, wake_colouring="magnitude", camera=None, picture_size=None,
         report_cameras=False, sea_heading_deg=None, waves_path=None):
    """``unit_files``: {unit number: (extract, floating inputs, state)}. Addendum 32 supplement 3 (a video): ``camera``
    (dict(position, target, up) for the one view drawn, in place of the view's own camera of this state) and
    ``picture_size``
    ((width, height) in place of ``SIZE``); without them everything as before. The cameras used are in the report when
    a camera is given or ``report_cameras``. Supplement 4: ``sea_heading_deg`` in place of this state's bearing for the
    sea square's heading; the heading used is reported (``sea_heading_deg``) under the same condition as the cameras.
    Supplement 6: ``waves_path`` (a ``WaveField`` of the units' SeaState) draws the sea as its surface at the units' time,
    true scale, on the farm's frame (each unit's ``station_xy`` must be its station, so the field at a station is the waves
    that unit's HydroDyn had); the seabed is turned to the waves' heading and VW is judged. Without it nothing changes."""
    import numpy as np
    import pyvista as pv
    for p in (REPO/"src", POF):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import airframe
    from openfawe import floating_render as FR
    from openfawe.flight.platform_surfaces import default_p1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads(Path(imam_path).read_text(encoding="utf-8"))
    offsets = {int(n): np.asarray(v, dtype=float) for n, v in run["offsets_m"].items()}
    layout = moordyn_farm(run["farm_file"]) if run.get("farm_file") else None
    main = default_p1(REPO).assembly.wings[0]
    field = None
    if waves_path is not None:                         # supplement 6
        from openfawe.floating import wave_field as WF
        field = WF.WaveField.load(waves_path)
        if sea_heading_deg is not None and abs(float(sea_heading_deg) - float(field.direction_deg)) > 1e-9:
            raise ValueError("with a wave field the sea's heading is the waves' heading")
    units, checks, periods = {}, {}, set()
    for number, (extract_path, inputs_path, state_path) in sorted(unit_files.items()):
        data = json.loads(Path(extract_path).read_text(encoding="utf-8"))
        rows = {int(r["k"]): r for r in data["rows"]}
        inputs = json.loads(Path(inputs_path).read_text(encoding="utf-8"))
        ground_z = float(inputs["ground_z"])
        if field is not None:                          # supplement 6: the field must be the waves this unit flew in
            if (inputs.get("inputs") or {}).get("SeaState.dat") != field.source.get("seastate_sha256"):
                raise SystemExit(f"unit {number}: the wave field is not of this unit's SeaState file")
            station = [float(v) for v in (inputs.get("station_xy") or (0.0, 0.0))]
            if max(abs(a - float(b)) for a, b in zip(station, offsets[number][:2])) > 1e-9:
                raise SystemExit(f"unit {number}: its station_xy {station} is not its station in the run (offsets_m)")
        with np.load(state_path, allow_pickle=False) as state:
            k = int(state["k"])
            mode = str(state["mode"]) if "mode" in state.files else None
            wake = (np.array(state["wake_nodes"]), np.array(state["wake_edges"]), np.array(state["wake_gamma"]))
            rings = ((np.array(state["ring_nodes"]), np.array(state["ring_edges"]), np.array(state["ring_circulation"]))
                     if "ring_nodes" in state.files and len(state["ring_nodes"]) else None)
            kite_origin, kite_rotation = np.array(state["position_m"]), np.array(state["rotation"])
            core = dict(core_model=int(state["core_model"]) if "core_model" in state.files else 0,
                        wake_radii=np.array(state["wake_radii"]) if "wake_radii" in state.files else 0.0,
                        ring_core_m=float(state["ring_core_m"]) if "ring_core_m" in state.files else 0.0)
            speed = float(np.linalg.norm(state["velocity_m_s"])) if "velocity_m_s" in state.files else None
        if k not in rows:
            raise SystemExit(f"unit {number}: the extract has no period {k}; extract it with --also {k}")
        periods.add(k)
        row, first = rows[k], rows[min(rows)]
        origin, deck = FR.base_origin(first["base_x"], ground_z)
        offset = offsets[number]
        to_farm = lambda points: FR.unit_to_farm(points, origin, offset)      # noqa: E731
        with_nodes = [key for key, r in rows.items() if r.get("tether_ends_Xg_m") is not None]
        tether_k = min(with_nodes, key=lambda key: abs(key - k)) if with_nodes else None
        tether = None if tether_k is None else to_farm(FR.tether_points(rows[tether_k]["tether_ends_Xg_m"],
                                                                        rows[tether_k].get("tether_nodes_Xg_m")))
        kite_farm = to_farm(kite_origin[None, :])[0]
        deck_point = FR.to_world(row["base_x"], FR.farm_origin(offset), [[0.0, 0.0, deck]])[0]
        reference = FR.to_world(row["base_x"], FR.farm_origin(offset), [[0.0, 0.0, 0.0]])[0]
        trailing = kite_origin + np.asarray(main.trailing_edge)@kite_rotation.T
        step = max(1, len(wake[0])//20000)
        nearest = float(min(np.linalg.norm(wake[0][::step] - point, axis=1).min() for point in trailing))
        units[number] = dict(base_x=row["base_x"], offset=offset, deck_m=deck, azimuth_rad=float(row.get("platform_azi") or 0.0),
                             wake=(to_farm(wake[0]), wake[1], wake[2]),
                             rings=None if rings is None else (to_farm(rings[0]), rings[1], rings[2]), tether=tether,
                             kite_origin=kite_farm, kite_rotation=kite_rotation, deck_point=deck_point, time_s=row.get("t"), mode=mode,
                             core=core, speed_m_s=speed, wing_points=np.vstack([kite_farm[None, :], to_farm(trailing)]))
        tether_check = None if tether is None else dict(
            period_of_the_tether=tether_k, periods_from_the_state=int(tether_k - k),
            start_to_the_drawn_deck_point_m=float(np.linalg.norm(tether[0] - deck_point)),
            end_to_the_kite_origin_m=float(np.linalg.norm(tether[-1] - kite_farm)), nodes=int(len(tether)),
            **tether_s_own_period(tether[-1], to_farm([np.asarray(rows[tether_k]["Xg"], dtype=float)*FR.G_TO_WORLD])[0], kite_farm))
        if tether_check is not None:
            tether_check["passed"] = bool(tether_check["start_to_the_drawn_deck_point_m"] <= 6.0
                                          and tether_check["end_to_the_kite_origin_m"] <= 8.0)
        recorded = np.asarray(row["base_x"][:3], dtype=float)           # the platform's reference point in its own frame
        checks[f"unit-{number}"] = dict(
            period=k, mode=mode, station_m=[float(v) for v in offset], platform_reference_point_m=[float(v) for v in reference],
            platform_offset_from_its_station_m=float(np.linalg.norm(recorded[:2])), heave_m=float(recorded[2]),
            drawn_reference_point_off_the_record_m=float(np.linalg.norm(reference - (offset + recorded))),
            kite_origin_m=[float(v) for v in kite_farm],
            kite_pose_of_the_state_against_the_record_m=float(np.linalg.norm(kite_origin - np.asarray(row["Xg"], dtype=float)*FR.G_TO_WORLD)),
            V2_tether=tether_check, V3_wake_to_the_trailing_edge_m=nearest, V3_passed=bool(nearest <= 0.5),
            wake_filaments=int(len(wake[1])))
    if len(periods) != 1:
        raise SystemExit(f"the units' states are not of one period: {sorted(periods)}")
    numbers = sorted(units)
    lines, line_rows, hung = ([], [], {})
    if layout is not None:
        lines, line_rows, hung = FR.farm_mooring_lines(layout, {n: (units[n]["base_x"], units[n]["offset"]) for n in numbers})
    clumps = [] if layout is None else [(hung[number]["point"] if number in hung else p["xyz"], p["volume_m3"])
                                        for number, p in layout["points"].items() if p["kind"] == "free" and p.get("volume_m3", 0.0) > 0.0]
    checks["V4_mooring"] = line_rows
    checks["V4_clumps"] = {str(number): row for number, row in hung.items()}
    checks["V4_greatest_strain"] = max((r["top_strain"] for r in line_rows), default=None)
    checks["V4_passed"] = bool(layout is not None and len(lines) == len(layout["lines"]) and all(
        r["end_error_m"] <= 1e-6 and r["low_end_error_m"] <= 1e-6 and r["lowest_above_the_seabed_m"] >= -1e-6
        and r["top_strain"] <= STRAIN_BOUND for r in line_rows)
        and all(row["residual_N"] <= 1e-6*row["net_weight_N"] for row in hung.values()))
    decks = [units[n]["deck_point"] for n in numbers]
    spacing = float(np.linalg.norm(offsets[numbers[0]][:2] - offsets[numbers[1]][:2])) if len(numbers) >= 2 else None
    drawn = float(np.linalg.norm(decks[0][:2] - decks[1][:2])) if len(numbers) >= 2 else None
    moved = sum(checks[f"unit-{n}"]["platform_offset_from_its_station_m"] for n in numbers[:2])
    tilt = sum(float(np.linalg.norm((units[n]["deck_point"] - np.asarray(checks[f"unit-{n}"]["platform_reference_point_m"]))[:2]))
               for n in numbers[:2])
    off_record = max(checks[f"unit-{n}"]["drawn_reference_point_off_the_record_m"] for n in numbers)
    checks["V8_farm_frame"] = dict(spacing_of_the_stations_m=spacing, drawn_deck_points_apart_m=drawn,
                                   platforms_offsets_together_m=moved, deck_points_off_their_reference_points_m=tilt,
                                   drawn_reference_points_off_station_plus_record_m=off_record,
                                   passed=bool(spacing is not None and abs(drawn - spacing) <= moved + tilt + 1e-9
                                               and off_record <= 1e-9))
    if len(numbers) >= 2:                               # V-9, reported: how near the wakes come to each other and to the other kite
        report9 = {}
        for a, b in ((numbers[0], numbers[1]), (numbers[1], numbers[0])):
            mine, other = units[a]["wake"][0], units[b]
            some = mine[::max(1, len(mine)//4000)]
            theirs = other["wake"][0][::max(1, len(other["wake"][0])//4000)]
            nearest_pair = min(float(np.linalg.norm(theirs - point, axis=1).min()) for point in some[::8])
            report9[f"wake-{a}-to-kite-{b}_m"] = float(np.linalg.norm(some - other["kite_origin"], axis=1).min())
            report9[f"wake-{a}-to-wake-{b}_m"] = nearest_pair
            report9[f"wake-{a}-reaches_from_its_kite_m"] = float(np.linalg.norm(mine - units[a]["kite_origin"], axis=1).max())
            felt = induced_by_a_kept_wake(other["wing_points"], units[a]["wake"], units[a]["rings"], **units[a]["core"])
            report9[f"wake-{a}-induces-at-kite-{b}_m_s"] = float(np.linalg.norm(felt, axis=1).max())
            report9[f"kite-{b}-speed_m_s"] = other["speed_m_s"]
        report9["kites_apart_m"] = float(np.linalg.norm(units[numbers[0]]["kite_origin"] - units[numbers[1]]["kite_origin"]))
        checks["V9_wakes_reported"] = report9

    # ----- the views ---------------------------------------------------------------------------------------------------
    depth = layout["depth_m"] if layout is not None else 320.0
    centre_xy = np.mean([offsets[n][:2] for n in numbers], axis=0)
    kites = np.array([units[n]["kite_origin"] for n in numbers])
    mean_kite = kites.mean(axis=0)
    bearing = float(np.degrees(np.arctan2(mean_kite[1] - centre_xy[1], mean_kite[0] - centre_xy[0])))
    reach = max(float(np.abs(np.asarray(p["xyz"][:2]) - centre_xy).max()) for p in layout["points"].values() if p["kind"] == "fixed") \
        if layout is not None else 900.0
    half = 1.12*reach
    cloud = np.vstack([units[n]["wake"][0][::max(1, len(units[n]["wake"][0])//3000)] for n in numbers]
                      + [np.array(decks), np.array([[centre_xy[0], centre_xy[1], -60.0]])])
    low, high = cloud.min(axis=0), cloud.max(axis=0)
    centre, size = 0.5*(low + high), float(np.linalg.norm(high - low))
    whole = np.array([centre_xy[0], centre_xy[1], 0.5*(-depth + max(high[2], 0.0)) - 60.0])
    cameras = dict(
        overview=dict(position=whole + 3.7*half*FR.direction(17.0, bearing - 62.0), target=whole, up=(0.0, 0.0, 1.0), seabed=True,
                      wake_width=1.0, lines=3.0, sea_opacity=0.62),
        flight=dict(position=centre + 1.2*size*FR.direction(9.0, bearing - 76.0), target=centre, up=(0.0, 0.0, 1.0), seabed=False,
                    wake_width=1.2, lines=2.0, sea_opacity=0.62),
        top=dict(position=np.array([centre_xy[0], centre_xy[1], 3.9*half]), target=np.array([centre_xy[0], centre_xy[1], 0.0]),
                 up=(float(np.cos(np.radians(bearing + 90.0))), float(np.sin(np.radians(bearing + 90.0))), 0.0), seabed=False,
                 wake_width=1.4, lines=3.0, sea_opacity=0.32, mooring_width=4.0),
        below=dict(position=np.array([centre_xy[0], centre_xy[1], -150.0]) + 1.25*half*FR.direction(-6.0, bearing - 62.0),
                   target=np.array([centre_xy[0], centre_xy[1], -150.0]), up=(0.0, 0.0, 1.0), seabed=True, wake_width=1.0, lines=2.0,
                   sea_opacity=0.45))
    sea_heading = bearing if sea_heading_deg is None else float(sea_heading_deg)
    surface = None
    if field is not None:                              # supplement 6: VW
        when = {units[n]["time_s"] for n in numbers}
        if len(when) != 1 or None in when:
            raise SystemExit(f"the units' records are not of one time: {sorted(when, key=str)}")
        t = float(when.pop())
        sea_heading = float(field.direction_deg)
        surface = FR.wave_surface_polydata(field, t, (0.0, 0.0, 0.0), centre_xy, half)
        eta = np.asarray(surface.point_data["elevation_m"])
        some = np.asarray(surface.points)[::max(1, surface.n_points//400)]
        drawn_off = float(np.max(np.abs(some[:, 2] - field.elevation(t, some[:, 0], some[:, 1]))))
        v6 = WF.check(field)
        checks["VW_waves"] = dict(file=Path(waves_path).name, seastate_sha256=field.source.get("seastate_sha256"), time_s=t,
                                  heading_deg=sea_heading, V6_greatest_difference_m=v6, V6_checks=int(len(field.checks)),
                                  drawn_against_the_field_m=drawn_off, points=int(surface.n_points),
                                  at_the_stations_m={str(n): float(field.elevation(t, offsets[n][0], offsets[n][1])) for n in numbers},
                                  drawn_least_greatest_m=[float(eta.min()), float(eta.max())], scale="true (not exaggerated)",
                                  passed=bool(drawn_off <= 1e-6 and v6 is not None and v6 <= 1e-3))
    stem = f"{Path(next(iter(unit_files.values()))[2]).stem}-farm"
    written, used = [], {}
    if camera is not None and len(views) != 1:
        raise ValueError("a camera is given for one view only")
    for name in views:
        cam = cameras[name] if camera is None else dict(cameras[name], position=np.asarray(camera["position"], dtype=float),
                                                        target=np.asarray(camera["target"], dtype=float),
                                                        up=tuple(float(v) for v in camera["up"]))
        used[name] = dict(position=[float(v) for v in cam["position"]], target=[float(v) for v in cam["target"]],
                          up=[float(v) for v in cam["up"]])
        plotter = pv.Plotter(off_screen=True, window_size=list(SIZE if picture_size is None else picture_size))
        FR.farm_scene(plotter, units=[units[n] for n in numbers], lines=lines, seabed_z=-depth if cam["seabed"] else None,
                      sea_half_m=half, sea_centre=centre_xy, sea_opacity=cam["sea_opacity"], wake_width=cam["wake_width"],
                      wake_colouring=wake_colouring, sea_heading_deg=sea_heading, clumps=clumps, sea_surface=surface,
                      line_width=cam.get("mooring_width", 2.5))
        for n in numbers:
            unit = units[n]
            airframe.add_airframe(plotter, unit["kite_rotation"], unit["kite_origin"],
                                  ground_point=None if unit["tether"] is None else unit["tether"][-1], scale_lines=cam["lines"],
                                  disc_outline=unit["rings"] is not None)
        plotter.camera_position = [np.asarray(cam["position"], dtype=float), np.asarray(cam["target"], dtype=float), cam["up"]]
        if SMOOTH:
            plotter.enable_anti_aliasing("ssaa")
        target = out/f"{stem}-{name}.png"
        plotter.screenshot(str(target))
        plotter.close()
        written.append(target.name)
    report = dict(what="OF-0011 revision 7 addendum 30 supplement 3: several units of one run drawn in the farm's frame",
                  run=run.get("what"), layout=run.get("layout"), mooring=run.get("mooring"), floating=run.get("floating"),
                  period=periods.pop(), units=numbers, views=written,
                  **(dict(cameras=used, sea_heading_deg=sea_heading) if camera is not None or report_cameras else {}),
                  drawn=dict(units="each as in the single unit's picture: the state's own pose and wake, the record's platform pose "
                                   "and tether nodes; the complete airframe and the station for orientation",
                             mooring=None if layout is None else f"{len(lines)} lines of the run's MoorDyn input: fixed points are "
                                     "anchors, a unit's points follow its platform's pose, the free point (the shared line's clump) "
                                     "hangs where the static equilibrium between its two lines puts it - the records do not hold it; shapes are "
                                     "static catenaries",
                             clumps_m=[[float(v) for v in centre] for centre, _ in clumps],
                             sea="a plane at the mean sea level (still water, or no wave field given)" if field is None else
                                 "the wave field's surface at the units' time, true scale (supplement 6)",
                             seabed="a plane at the water depth"),
                  checks=checks)
    judged = ([checks[f"unit-{n}"]["V3_passed"] for n in numbers]
              + [checks[f"unit-{n}"]["V2_tether"] is not None and checks[f"unit-{n}"]["V2_tether"]["passed"] for n in numbers]
              + [checks["V8_farm_frame"]["passed"]] + ([checks["V4_passed"]] if layout is not None else [])
              + ([checks["VW_waves"]["passed"]] if field is not None else []))
    report["passed"] = bool(all(judged))                # V-2, V-3 of every unit, V-4' where there is a mooring, V-8, VW
    (out/f"{stem}.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return report


def farm_arguments(argv):
    """``IMAM_VORTEX.json OUT_DIR --unit N EXTRACT INPUTS STATE [--unit ...] [--views a,b] [--wake-colour c]`` as
    ``farm``'s arguments."""
    if len(argv) < 2:
        raise SystemExit(__doc__)
    files, rest, options = {}, list(argv[2:]), {}
    while rest:
        if rest[0] == "--unit" and len(rest) >= 5 and rest[1].isdigit() and int(rest[1]) not in files:
            files[int(rest[1])] = tuple(rest[2:5])
            rest = rest[5:]
        elif len(rest) >= 2 and rest[0] in ("--views", "--wake-colour") and rest[0] not in options:
            options[rest[0]] = rest[1]
            rest = rest[2:]
        else:
            raise SystemExit(__doc__)
    views = tuple(options.get("--views", ",".join(FARM_VIEWS)).split(","))
    if not files or any(view not in FARM_VIEWS for view in views):
        raise SystemExit(__doc__)
    return argv[0], argv[1], files, views, options.get("--wake-colour", "magnitude")


TIMES = (0.0, 0.25, 100.0, 400.0, 404.0, 800.5, 1200.75, 376.14, 404.01, 404.13, 428.33, 865.39)      # the first seven on wave time steps


def times(waves_path, work_dir, out_path, floating="oc3-spar-jonswap", t_max=1620.0):
    """V-7 (supplement 1): HydroDyn's Wave1Elev at the flight's time against the wave field at (0, 0)."""
    import numpy as np
    for p in (REPO/"src", HERE, HERE.parent/"OF-0010-platform20261022"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import f3d
    from openfawe.floating import wave_field as WF
    field = WF.WaveField.load(waves_path)
    built = f3d.make_base(floating, Path(work_dir), float(t_max))
    try:
        if built["inputs"]["SeaState.dat"] != field.source.get("seastate_sha256"):
            raise SystemExit("the wave field is not of the SeaState file this base was built with")
        zero, rows = np.zeros(6), []
        for t in TIMES:
            _, channels = built["base"].hd.loads(t, zero, zero, zero)
            on_step = abs(t/field.dt - round(t/field.dt)) < 1e-9
            rows.append(dict(t=t, on_a_wave_time_step=on_step, hydrodyn_m=float(channels["Wave1Elev"]),
                             field_m=float(field.elevation(t, 0.0, 0.0))))
    finally:
        built["close"]()
    off = lambda keep: max(abs(r["hydrodyn_m"] - r["field_m"]) for r in rows if r["on_a_wave_time_step"] == keep)   # noqa: E731
    report = dict(what="OF-0011 revision 7 addendum 30 supplement 1, V-7: the flight's HydroDyn (Wave1Elev at its time t) against "
                       "the wave field at the platform's reference point",
                  floating=floating, seastate_sha256=built["inputs"]["SeaState.dat"], rows=rows,
                  greatest_difference_on_time_steps_m=off(True), greatest_difference_between_time_steps_m=off(False),
                  bound_as_written_m=0.01, passed_as_written=bool(max(off(True), off(False)) <= 0.01),
                  bound_on_time_steps_m=1e-6, passed_on_time_steps=bool(off(True) <= 1e-6))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def render(extract_path, inputs_path, moordyn_path, state_path, out_dir, views=VIEWS, labels=False, waves_path=None,
           wake_colouring="magnitude"):
    import numpy as np
    import pyvista as pv
    for p in (REPO/"src", POF):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import airframe                                     # the complete airframe of the earlier white figures (display only)
    from openfawe import floating_render as FR
    from openfawe.floating import wave_field as WF
    from openfawe.floating.catenary import submerged_weight
    from openfawe.flight.platform_surfaces import default_p1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(extract_path).read_text(encoding="utf-8"))
    rows = {int(r["k"]): r for r in data["rows"]}
    inputs = json.loads(Path(inputs_path).read_text(encoding="utf-8"))
    ground_z = float(inputs["ground_z"])
    moor = moordyn(moordyn_path)
    with np.load(state_path, allow_pickle=False) as state:
        k = int(state["k"])
        mode = str(state["mode"]) if "mode" in state.files else None
        wake = (np.array(state["wake_nodes"]), np.array(state["wake_edges"]), np.array(state["wake_gamma"]))
        rings = ((np.array(state["ring_nodes"]), np.array(state["ring_edges"]), np.array(state["ring_circulation"]))
                 if "ring_nodes" in state.files and len(state["ring_nodes"]) else None)
        kite_origin, kite_rotation = np.array(state["position_m"]), np.array(state["rotation"])
    if k not in rows:
        raise SystemExit(f"the extract has no period {k}; extract it with --also {k}")
    row = rows[k]
    first = rows[min(rows)]
    origin, deck = FR.base_origin(first["base_x"], ground_z)
    azimuth = float(row.get("platform_azi") or 0.0)
    with_nodes = [key for key, r in rows.items() if r.get("tether_ends_Xg_m") is not None]
    tether_k = min(with_nodes, key=lambda key: abs(key - k)) if with_nodes else None
    tether = None if tether_k is None else FR.tether_points(rows[tether_k]["tether_ends_Xg_m"], rows[tether_k].get("tether_nodes_Xg_m"))
    weight = submerged_weight(moor["mass_kg_m"], moor["diameter_m"])
    lines, line_info = FR.mooring_lines(row["base_x"], origin, moor["anchors"], moor["fairleads"], moor["length_m"], weight, moor["EA_N"])
    assembly = default_p1(REPO).assembly
    depth = -min(a[2] for a in moor["anchors"])
    seabed_z = -depth - origin[2]
    platform_top = FR.to_world(row["base_x"], origin, [[0.0, 0.0, deck]])[0]
    field = surface = None
    wave_report = None
    if waves_path is not None:
        field = WF.WaveField.load(waves_path)
        recorded = (inputs.get("inputs") or {}).get("SeaState.dat")
        if recorded is not None and field.source.get("seastate_sha256") != recorded:
            raise SystemExit("the wave field is not of this run's SeaState file")
        surface = FR.wave_surface_polydata(field, float(row["t"]), origin, platform_top[:2], SEA_HALF_M)
        eta = np.asarray(surface.point_data["elevation_m"])
        some = np.asarray(surface.points)[::max(1, surface.n_points//400)]       # the drawn mesh against the field at the record's time
        drawn_off = float(np.max(np.abs(some[:, 2] + origin[2] - field.elevation(float(row["t"]), some[:, 0] + origin[0],
                                                                                 some[:, 1] + origin[1]))))
        wave_report = dict(file=Path(waves_path).name, seastate_sha256=field.source.get("seastate_sha256"), time_s=float(row["t"]),
                           V6_greatest_difference_m=WF.check(field), V6_checks=int(len(field.checks)),
                           at_the_platform_m=float(field.elevation(float(row["t"]), platform_top[0] + origin[0],
                                                                   platform_top[1] + origin[1])),
                           drawn_against_the_field_m=drawn_off, drawn_mean_m=float(eta.mean()), drawn_four_sigma_m=float(4.0*eta.std()),
                           drawn_least_greatest_m=[float(eta.min()), float(eta.max())], points=int(surface.n_points),
                           scale="true (not exaggerated)")

    # ----- the checks of addendum 30 and its supplement 1 ----------------------------------------------------------------
    record_origin = np.asarray(row["Xg"], dtype=float)*FR.G_TO_WORLD
    main = assembly.wings[0]
    trailing = kite_origin + np.asarray(main.trailing_edge)@kite_rotation.T
    step = max(1, len(wake[0])//20000)
    nearest = float(min(np.linalg.norm(wake[0][::step] - point, axis=1).min() for point in trailing))
    waterline = FR.to_world(row["base_x"], origin, [[0.0, 0.0, 0.0]])[0]
    gimbal = FR.to_world(row["base_x"], origin, FR.station_to_body([FR.station_tether_point_p()], deck, azimuth))[0]
    checks = dict(
        kite_pose_of_the_state_against_the_record=dict(origin_m=float(np.linalg.norm(kite_origin - record_origin)),
                                                       rotation=float(np.abs(kite_rotation - np.asarray(row["rotation"])).max())),
        V2_tether=None if tether is None else dict(
            period_of_the_tether=tether_k, periods_from_the_state=int(tether_k - k),
            start_to_the_platform_s_tether_point_m=None if row.get("tether_point_g_m") is None else float(np.linalg.norm(
                tether[0] - np.asarray(row["tether_point_g_m"], dtype=float)*FR.G_TO_WORLD)),
            start_to_the_drawn_deck_point_m=float(np.linalg.norm(tether[0] - platform_top)),
            start_to_the_drawn_station_s_gimbal_m=float(np.linalg.norm(tether[0] - gimbal)),
            end_to_the_kite_origin_m=float(np.linalg.norm(tether[-1] - kite_origin)), nodes=int(len(tether)),
            **tether_s_own_period(tether[-1], np.asarray(rows[tether_k]["Xg"], dtype=float)*FR.G_TO_WORLD, kite_origin)),
        V3_wake_to_the_trailing_edge_m=nearest,
        V4_mooring=[dict(info, anchor_error_m=float(np.linalg.norm(line[0] - (np.asarray(anchor) - origin))))
                    for info, line, anchor in zip(line_info, lines, moor["anchors"])],
        V5_sea=dict(mean_sea_level_world_z_m=-ground_z, platform_reference_point_world_z_m=float(waterline[2]),
                    heave_m=float(waterline[2] + ground_z), seabed_world_z_m=float(seabed_z)))
    if tether is not None:
        checks["V2_tether"]["passed"] = bool((checks["V2_tether"]["start_to_the_platform_s_tether_point_m"] or 0.0) <= 0.5
                                             and checks["V2_tether"]["start_to_the_drawn_deck_point_m"] <= 6.0
                                             and checks["V2_tether"]["end_to_the_kite_origin_m"] <= 8.0)
    checks["V3_passed"] = bool(nearest <= 0.5)
    checks["V4_passed"] = bool(all(m["end_error_m"] <= 1e-6 and m["anchor_error_m"] <= 1e-6 and m["lowest_m"] >= -1e-6
                                   for m in checks["V4_mooring"]))
    if wave_report is not None:
        checks["V6_passed"] = bool(wave_report["V6_greatest_difference_m"] is not None and wave_report["V6_greatest_difference_m"] <= 1e-3
                                   and wave_report["drawn_against_the_field_m"] <= 1e-6)

    # ----- the views ---------------------------------------------------------------------------------------------------
    bearing = float(np.degrees(np.arctan2(kite_origin[1] - platform_top[1], kite_origin[0] - platform_top[0])))
    reach = float(np.linalg.norm(kite_origin - platform_top))
    cloud = np.vstack([wake[0][::max(1, len(wake[0])//4000)], platform_top[None, :],
                       [[platform_top[0], platform_top[1], -ground_z - 60.0]]])
    low, high = cloud.min(axis=0), cloud.max(axis=0)
    centre, size = 0.5*(low + high), float(np.linalg.norm(high - low))
    ahead, right, up = -kite_rotation[:, 0], kite_rotation[:, 1], kite_rotation[:, 2]      # the kite's own axes in the world
    whole = np.array([platform_top[0], platform_top[1], 0.5*(seabed_z + max(high[2], 0.0))])
    cameras = dict(
        overview=dict(position=whole + [0.0, 0.0, -70.0] + 3500.0*FR.direction(16.0, bearing - 60.0), target=whole + [0.0, 0.0, -70.0],
                      seabed=True, wake_width=1.0, lines=3.0, sea_opacity=0.62),
        flight=dict(position=centre + 1.25*size*FR.direction(8.0, bearing - 72.0), target=centre, seabed=False, wake_width=1.2,
                    lines=2.0, sea_opacity=0.62),
        kite=dict(position=kite_origin + 44.0*ahead + 50.0*right + 40.0*up, target=kite_origin - 26.0*ahead, seabed=False,
                  wake_width=2.4, lines=1.0, sea_opacity=0.62),
        station=dict(position=platform_top + [0.0, 0.0, 4.0] + 78.0*FR.direction(16.0, bearing - 78.0),
                     target=platform_top + [0.0, 0.0, 1.0], seabed=False, wake_width=1.0, lines=1.0, sea_opacity=0.7),
        below=dict(position=platform_top + [0.0, 0.0, -150.0] + 760.0*FR.direction(-5.0, bearing - 64.0),
                   target=platform_top + [0.0, 0.0, -150.0], seabed=True, wake_width=1.0, lines=2.0, sea_opacity=0.45))
    written = []
    stem = Path(state_path).stem
    for name in views:
        cam = cameras[name]
        plotter = pv.Plotter(off_screen=True, window_size=list(SIZE))
        FR.scene(plotter, base_x=row["base_x"], origin=origin, deck_m=deck, ground_z_m=ground_z, wake=wake, rings=rings,
                 tether=tether, mooring=lines, seabed_z=seabed_z if cam["seabed"] else None, sea_half_m=SEA_HALF_M,
                 sea_centre=platform_top[:2], wake_width=cam["wake_width"], sea_opacity=cam["sea_opacity"], sea_surface=surface,
                 azimuth_rad=azimuth, wake_colouring=wake_colouring)
        airframe.add_airframe(plotter, kite_rotation, kite_origin, ground_point=None if tether is None else tether[-1],
                              scale_lines=cam["lines"], disc_outline=rings is not None)
        plotter.camera_position = [np.asarray(cam["position"], dtype=float), np.asarray(cam["target"], dtype=float), (0.0, 0.0, 1.0)]
        if SMOOTH:
            plotter.enable_anti_aliasing("ssaa")
        if labels:
            points = [kite_origin + [0.0, 0.0, 22.0], platform_top + [0.0, 0.0, 26.0],
                      0.5*(tether[0] + tether[-1]) if tether is not None else platform_top,
                      lines[0][len(lines[0])*3//4], wake[0][len(wake[0])//2], platform_top + [140.0, 140.0, -ground_z - platform_top[2]]]
            names = ["kite", "spar platform + ground station", "tether", "mooring line", "wake", "wave surface"]
            plotter.add_point_labels(np.array(points), names, font_size=18, text_color="#1a1a1a", shape=None, show_points=False,
                                     always_visible=True)
        target = out/f"{stem}-{name}{'-labels' if labels else ''}.png"
        plotter.screenshot(str(target))
        plotter.close()
        written.append(target.name)
    report = dict(what="OF-0011 revision 7 addendum 30 (supplement 1): a floating flight's state drawn with the platform",
                  run=data.get("run"), state=Path(state_path).name, period=k, time_s=row.get("t"), mode=mode or row.get("whole_mode"),
                  views=written,
                  drawn=dict(kite="the state's own pose; the complete airframe of the earlier white figures (the lifting surfaces "
                                  "are the computation's; fuselage, rotor discs and bridle legs for orientation; control "
                                  "deflections not drawn)",
                             wake=f"{len(wake[1])} filaments of the state by their circulation ({wake_colouring})"
                                  + ("" if rings is None else f", {len(rings[1])} rotor ring segments"),
                             tether=None if tether is None else f"the nodes of period {tether_k}",
                             platform="the record's base_x; the OC3 Hywind outline",
                             station="a sketch after GS02's dimensions at the recorded azimuth, without its tower; not in the computation",
                             mooring="anchors and fairleads of the MoorDyn input, the fairleads at the platform's pose; the "
                                     "shape is a static catenary, not MoorDyn's line nodes",
                             sea="a plane at the mean sea level; no wave surface is recorded" if wave_report is None else
                                 "the wave field of the run's SeaState file at the record's time, at its true height",
                             seabed="a plane at the anchors' depth"),
                  origin_openfast_m=[float(v) for v in origin], deck_m=deck, ground_z_m=ground_z,
                  platform=dict(position_world_m=[float(v) for v in waterline], azimuth_rad=azimuth,
                                kite_origin_world_m=[float(v) for v in kite_origin], tether_reach_m=reach),
                  waves=wave_report, checks=checks)
    (out/f"{stem}.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "extract":
        options = dict(zip(a[3::2], a[4::2]))
        count = extract(a[1], a[2], int(options.get("--every", 20)), [int(v) for v in options.get("--also", "").split(",") if v])
        print(json.dumps(dict(rows=count, out=a[2])))
    elif len(a) >= 5 and a[0] == "waves":
        options = dict(zip(a[5::2], a[6::2]))
        rep = waves(a[1], float(a[2]), float(a[3]), a[4], options.get("--sha256"))
        print(json.dumps(rep))
        raise SystemExit(0 if rep["passed"] else 1)
    elif len(a) >= 4 and a[0] == "times":
        options = dict(zip(a[4::2], a[5::2]))
        rep = times(a[1], a[2], a[3], options.get("--floating", "oc3-spar-jonswap"), float(options.get("--t-max", 1620.0)))
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}))
    elif len(a) >= 7 and a[0] == "farm":
        rep = farm(*farm_arguments(a[1:]))
        print(json.dumps(dict(period=rep["period"], views=rep["views"], passed=rep["passed"],
                              checks={k: v for k, v in rep["checks"].items() if k.endswith("passed") or k.startswith("V8") or k.startswith("V9")},
                              units={k: dict(tether=v["V2_tether"], wake_m=v["V3_wake_to_the_trailing_edge_m"],
                                             offset_m=v["platform_offset_from_its_station_m"])
                                     for k, v in rep["checks"].items() if k.startswith("unit-")}), default=float))
        raise SystemExit(0 if rep["passed"] else 1)
    elif len(a) >= 6 and a[0] == "render":
        options = dict(zip(a[6::2], a[7::2]))
        rep = render(a[1], a[2], a[3], a[4], a[5], tuple(options.get("--views", ",".join(VIEWS)).split(",")),
                     options.get("--labels") == "on", options.get("--waves"), options.get("--wake-colour", "magnitude"))
        print(json.dumps(dict(period=rep["period"], views=rep["views"],
                              checks={k: v for k, v in rep["checks"].items() if k.endswith("passed")},
                              tether=rep["checks"]["V2_tether"], wake_m=rep["checks"]["V3_wake_to_the_trailing_edge_m"],
                              waves=rep["waves"]), default=float))
    else:
        raise SystemExit(__doc__)
