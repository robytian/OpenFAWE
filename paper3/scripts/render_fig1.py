"""Renders for Fig. 1 of paper 3 (OE): the floating airborne wind energy system and the modules of OpenFAWE.

Colours of OpenFAWE Studio (openfawe.floating_render, owner 2026-11-23 16:28): the wake by |circulation| in blues, the
rotor rings orange, the spar yellow, the ground station orange and dark grey, the sea the run's own wave field in
blues at true height, the seabed brown. Views, instants and panels differ from the conference papers and paper 2. Labels and leader lines are added in PowerPoint (build_fig1_pptx.py); the JSON written
beside the images gives the image coordinates of the points the labels refer to.

Panels
  a  whole floating unit, vortex-method whole flight on the OC3 spar, CrosswindPrepTransOut, period 40401 (t = 404.01 s)
  b  close-up of the kite at the same instant: lifting surfaces, most recent wake, rotor ring tubes
  c  close-up of the platform: GS02 on the deck, the tether leaving it, the hull and the fairleads below the sea surface
  d  two-unit array with a shared mooring line, both units at period 40401 of the L2 vortex-method run (still water)

Usage:  python render_fig1.py RENDER_INPUTS_ROOT OUT_DIR
RENDER_INPUTS_ROOT is the extracted render_inputs.tgz (src/openfawe, docs/tasks/OF-0009-pof20261019, local/viz, ...).
Nothing here changes a computation; every pose, wake and tether is the run's own record.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
POF = ROOT / "docs/tasks/OF-0009-pof20261019"
for p in (ROOT / "src", POF):
    sys.path.insert(0, str(p))

import pyvista as pv  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

import airframe  # noqa: E402
from openfawe import floating_render as FR  # noqa: E402
from openfawe.floating import wave_field as WF  # noqa: E402
from openfawe.floating.catenary import submerged_weight  # noqa: E402
from openfawe.aero_render import wake_polydata  # noqa: E402

spec = importlib.util.spec_from_file_location("floating_view", ROOT / "local/viz/floating_view.py")
FV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FV)

pv.OFF_SCREEN = True
VIZ = ROOT / "local/viz"
STATE = ROOT / "local/accel-20261001/runs-node3/node3-rt-spar/wake-states/state-CrosswindPrepTransOut-k40401.npz"
K = 40401

# ---------------------------------------------------------------- OpenFAWE Studio colours
CMAP = FR.wake_colormap("magnitude")
RING = FR.RING_COLOUR
INK = "#111111"                 # owner 17:00: darker lines
SPAR = FR.SPAR_COLOUR
MOOR = "#1d1d1b"
STATION = FR.STATION_COLOURS
GMAX = None          # the wake's colour limit: the 95th percentile of |circulation| of the state drawn, as the Studio


def project(p, pts, window):
    ren = p.renderer
    out = []
    for q in pts:
        ren.SetWorldPoint(*[float(v) for v in q], 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        out.append([float(x), float(window[1] - y)])
    return out


def crop_save(img, name, pts, pad=14):
    mask = np.any(img < 248, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad, img.shape[1]), min(rows[-1] + pad, img.shape[0]))
    Image.fromarray(img).crop(box).save(OUT / name)
    return [int(v) for v in box], {k: [v[0] - box[0], v[1] - box[1]] for k, v in pts.items()}


def grid(z, centre, half, step):
    lines = []
    for x in np.arange(-half, half + 1e-6, step):
        lines.append([[centre[0] + x, centre[1] - half, z], [centre[0] + x, centre[1] + half, z]])
        lines.append([[centre[0] - half, centre[1] + x, z], [centre[0] + half, centre[1] + x, z]])
    pts = np.array([q for ln in lines for q in ln], float)
    cells = np.hstack([[2, 2 * k, 2 * k + 1] for k in range(len(lines))])
    return pv.PolyData(pts, lines=cells)


def add_wake(p, wake, rings, width=1.2, ring_width=0.7, clip=None, ring_opacity=0.55):
    poly = wake_polydata(*wake)
    poly.cell_data["absG"] = np.abs(poly.cell_data["circulation_m2_s"])
    limit = max(float(np.percentile(poly.cell_data["absG"], 95)), 1e-12) if GMAX is None else GMAX
    if clip is not None:
        poly = poly.clip_box(clip, invert=False)
    p.add_mesh(poly, scalars="absG", cmap=CMAP, clim=(0.0, limit), line_width=width, render_lines_as_tubes=True,
               lighting=True, ambient=0.45, show_scalar_bar=False)
    if rings is not None:
        rp = wake_polydata(*rings)
        if clip is not None:
            rp = rp.clip_box(clip, invert=False)
        p.add_mesh(rp, color=RING, opacity=ring_opacity, line_width=ring_width, lighting=False)
    return limit


def add_platform(p, base_x, origin, deck, azimuth):
    p.add_mesh(FR.spar_polydata(base_x, origin), color=SPAR, smooth_shading=True, specular=0.25, ambient=0.35, diffuse=0.75)
    for part_name, part, key in FR.station_polydata(base_x, origin, deck, azimuth):
        p.add_mesh(part, color=STATION[key], ambient=0.4, diffuse=0.7, specular=0.15)


def add_line(p, pts, colour=INK, width=1.6):
    p.add_mesh(pv.lines_from_points(np.asarray(pts, float)), color=colour, line_width=width, lighting=False)


def camera(p, position, target, up=(0.0, 0.0, 1.0), angle=30.0):
    p.camera.position = tuple(float(v) for v in position)
    p.camera.focal_point = tuple(float(v) for v in target)
    p.camera.up = tuple(float(v) for v in up)
    p.camera.view_angle = angle
    p.renderer.ResetCameraClippingRange()
    p.render()


def flight_path(extract_path, k, seconds):
    data = json.loads(Path(extract_path).read_text(encoding="utf-8"))
    rows = sorted((int(r["k"]), r) for r in data["rows"])
    pts = [np.asarray(r["Xg"], float) * FR.G_TO_WORLD for kk, r in rows if k - 100 * seconds <= kk <= k]
    return np.array(pts)


def unit_scene(extract_path, inputs_path, state_path):
    data = json.loads(Path(extract_path).read_text(encoding="utf-8"))
    rows = {int(r["k"]): r for r in data["rows"]}
    inputs = json.loads(Path(inputs_path).read_text(encoding="utf-8"))
    ground_z = float(inputs["ground_z"])
    with np.load(state_path, allow_pickle=False) as st:
        k = int(st["k"])
        wake = (np.array(st["wake_nodes"]), np.array(st["wake_edges"]), np.array(st["wake_gamma"]))
        rings = (np.array(st["ring_nodes"]), np.array(st["ring_edges"]), np.array(st["ring_circulation"]))
        kite_x, kite_R, t = np.array(st["position_m"]), np.array(st["rotation"]), float(st["time_s"])
    row = rows[k]
    first = rows[min(rows)]
    origin, deck = FR.base_origin(first["base_x"], ground_z)
    with_nodes = [key for key, r in rows.items() if r.get("tether_ends_Xg_m") is not None]
    tk = min(with_nodes, key=lambda key: abs(key - k))
    tether = FR.tether_points(rows[tk]["tether_ends_Xg_m"], rows[tk].get("tether_nodes_Xg_m"))
    return dict(row=row, origin=origin, deck=deck, ground_z=ground_z, wake=wake, rings=rings, kite_x=kite_x, kite_R=kite_R,
                t=t, tether=tether, tether_k=tk, azimuth=float(row.get("platform_azi") or 0.0), k=k)


def main():
    rep = {}
    # ============================================================ single unit (panels a to c)
    u = unit_scene(VIZ / "rt-spar-extract.json", VIZ / "rt-spar-floating-inputs.json", STATE)
    row, origin, deck, ground_z = u["row"], u["origin"], u["deck"], u["ground_z"]
    moor = FV.moordyn(VIZ / "rt-spar-MoorDyn.dat")
    weight = submerged_weight(moor["mass_kg_m"], moor["diameter_m"])
    lines, _ = FR.mooring_lines(row["base_x"], origin, moor["anchors"], moor["fairleads"], moor["length_m"], weight, moor["EA_N"])
    depth = -min(a[2] for a in moor["anchors"])
    seabed_z = -depth - origin[2]
    sea_z = -ground_z
    top = FR.to_world(row["base_x"], origin, [[0.0, 0.0, deck]])[0]
    field = WF.WaveField.load(VIZ / "pictures-rt-spar-v2/rt-spar-wave-field.npz")
    kite_x, kite_R = u["kite_x"], u["kite_R"]
    aft, span, up = kite_R[:, 0], kite_R[:, 1], kite_R[:, 2]
    fair_world = FR.to_world(row["base_x"], origin, moor["fairleads"])

    # ---------------- (a) whole unit
    window = (2400, 1500)
    p = pv.Plotter(off_screen=True, window_size=list(window))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    surface = FR.wave_surface_polydata(field, u["t"], origin, top[:2], 950.0)
    FR.add_sea(p, sea_level_z=sea_z, seabed_z=None, sea_half_m=950.0, sea_centre=top[:2], sea_opacity=0.55, sea_surface=surface,
               origin=origin)
    add_wake(p, u["wake"], u["rings"], width=1.0, ring_width=0.5)
    add_line(p, flight_path(VIZ / "rt-spar-extract.json", K, 30.0), "#4a4a4a", 2.2)
    add_platform(p, row["base_x"], origin, deck, u["azimuth"])
    for ln in lines:
        add_line(p, ln, MOOR, 3.0)
    add_line(p, u["tether"], INK, 3.2)
    airframe.add_airframe(p, kite_R, kite_x, ground_point=u["tether"][-1], scale_lines=0.6, disc_outline=False)
    bearing = float(np.degrees(np.arctan2(kite_x[1] - top[1], kite_x[0] - top[0])))
    target = np.array([0.5 * (top[0] + kite_x[0]), 0.5 * (top[1] + kite_x[1]), 0.5 * (seabed_z + kite_x[2] + 120.0)])
    cloud = np.vstack([u["wake"][0][::50], top[None, :]])
    centre = 0.5 * (cloud.min(0) + cloud.max(0))
    size = float(np.linalg.norm(cloud.max(0) - cloud.min(0)))
    camera(p, centre + 1.2 * size * FR.direction(11.0, bearing - 38.0), centre + [0.0, 0.0, -25.0])
    wn = u["wake"][0]
    anchors = {"kite": kite_x, "wake": wn[len(wn) // 3], "tether": 0.5 * (u["tether"][0] + u["tether"][len(u["tether"]) // 2]),
               "platform": top + [0.0, 0.0, -40.0], "station": top + [0.0, 0.0, 6.0], "sea": top + [350.0, -250.0, sea_z - top[2]],
               "mooring": lines[0][len(lines[0]) // 2], "anchor": lines[0][0], "seabed": top + [-500.0, 400.0, seabed_z - top[2]]}
    prj = dict(zip(anchors, project(p, list(anchors.values()), window)))
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    rep["a"] = dict(zip(("box", "points"), crop_save(img, "fig1a_unit.png", prj)))

    # ---------------- (b) kite close-up
    half = 24.0
    c = kite_x
    clip = [c[0] - half, c[0] + half, c[1] - half, c[1] + half, c[2] - half, c[2] + half]
    window2 = (1800, 1350)
    q = pv.Plotter(off_screen=True, window_size=list(window2))
    q.set_background("white")
    q.enable_anti_aliasing("ssaa")
    surf_b = FR.wave_surface_polydata(field, u["t"], origin, kite_x[:2], 600.0)
    FR.add_sea(q, sea_level_z=sea_z, sea_half_m=600.0, sea_centre=kite_x[:2], sea_opacity=0.62, sea_surface=surf_b, origin=origin)
    add_wake(q, u["wake"], u["rings"], width=1.0, ring_width=2.2, clip=clip, ring_opacity=0.95)   # owner 16:46: rings in (b)
    airframe.add_airframe(q, kite_R, kite_x, ground_point=u["tether"][-1], scale_lines=1.0, disc_outline=False)
    add_line(q, [u["tether"][-1], u["tether"][-1] - 14.0 * (u["tether"][-1] - u["tether"][-2]) / np.linalg.norm(u["tether"][-1] - u["tether"][-2])], INK, 3.5)
    dcl = -0.45 * aft + 0.6 * up - 0.66 * span           # lift side, port: paper 2 looked from starboard on white
    dcl /= np.linalg.norm(dcl)
    camera(q, c + 6.0 * aft + 50.0 * dcl, c + 6.0 * aft, up=up)
    surf = airframe.parts()[0].wings
    wing_le = np.asarray(surf[0].leading_edge) @ kite_R.T + kite_x
    pts2 = {"wing": wing_le[int(0.8 * len(wing_le))], "htail": np.asarray(surf[1].leading_edge).mean(0) @ kite_R.T + kite_x,
            "wake_near": c + 14.0 * aft, "rotor": c + 0.0 * aft, "tether": u["tether"][-1]}
    rotor_set = airframe.parts()[2]
    for i, disc in enumerate(rotor_set["rotors"]):
        pts2[f"disc{i}"] = kite_R @ np.asarray(disc["centre_m"], float) + kite_x
    prj2 = dict(zip(pts2, project(q, list(pts2.values()), window2)))
    img2 = np.asarray(q.screenshot(return_img=True))[..., :3]
    q.close()
    rep["b"] = dict(zip(("box", "points"), crop_save(img2, "fig1b_kite.png", prj2)))

    # ---------------- (c) platform and mooring, seen from below the sea surface
    window3 = (2000, 1400)
    r = pv.Plotter(off_screen=True, window_size=list(window3))
    r.set_background("white")
    r.enable_anti_aliasing("ssaa")
    FR.add_sea(r, sea_level_z=sea_z, seabed_z=seabed_z, sea_half_m=950.0, sea_centre=top[:2], sea_opacity=0.45, sea_surface=surface,
               origin=origin)
    add_platform(r, row["base_x"], origin, deck, u["azimuth"])
    for ln in lines:
        add_line(r, ln, MOOR, 4.5)
    add_line(r, u["tether"], INK, 3.0)
    tgt3 = top + [0.0, 0.0, -170.0]
    camera(r, tgt3 + 820.0 * FR.direction(-3.0, bearing + 35.0), tgt3, angle=32.0)
    pts3 = {"station": top + [0.0, 0.0, 5.0], "sea": top + [120.0, -60.0, sea_z - top[2]],
            "hull": FR.to_world(row["base_x"], origin, [[0.0, 0.0, -60.0]])[0], "fairlead": fair_world[0],
            "mooring": lines[1][len(lines[1]) // 2], "anchor": lines[1][0], "seabed": top + [0.0, 300.0, seabed_z - top[2]]}
    prj3 = dict(zip(pts3, project(r, list(pts3.values()), window3)))
    img3 = np.asarray(r.screenshot(return_img=True))[..., :3]
    r.close()
    rep["c"] = dict(zip(("box", "points"), crop_save(img3, "fig1c_platform.png", prj3)))

    # ---------------- (e) GS02 close-up on the deck (owner 16:45: GS02 not shown, close view)
    window5 = (1800, 1350)
    g = pv.Plotter(off_screen=True, window_size=list(window5))
    g.set_background("white")
    g.enable_anti_aliasing("ssaa")
    surf_g = FR.wave_surface_polydata(field, u["t"], origin, top[:2], 60.0, along_m=0.25, across_m=0.5)
    FR.add_sea(g, sea_level_z=sea_z, sea_half_m=60.0, sea_centre=top[:2], sea_opacity=0.7, sea_surface=surf_g, origin=origin)
    add_platform(g, row["base_x"], origin, deck, u["azimuth"])
    tt = u["tether"]
    dirn = (tt[1] - tt[0]) / np.linalg.norm(tt[1] - tt[0])
    add_line(g, [tt[0], tt[0] + 40.0 * dirn], INK, 5.0)
    tgt5 = top + [0.0, 0.0, 0.5]
    camera(g, tgt5 + 30.0 * FR.direction(20.0, bearing - 125.0), tgt5, angle=30.0)
    st = FR.to_world(row["base_x"], origin, FR.station_to_body([FR.station_tether_point_p()], deck, u["azimuth"]))[0]
    pts5 = {"gimbal": st, "deck": top, "tether": tt[0] + 5.0 * dirn, "hull": top + [0.0, 0.0, -14.0],
            "sea": top + [14.0, -14.0, sea_z - top[2]]}
    for name, part, key in FR.station_polydata(row["base_x"], origin, deck, u["azimuth"]):
        pts5[f"part-{name}"] = np.asarray(part.center)
    prj5 = dict(zip(pts5, project(g, list(pts5.values()), window5)))
    img5 = np.asarray(g.screenshot(return_img=True))[..., :3]
    g.close()
    rep["e"] = dict(zip(("box", "points"), crop_save(img5, "fig1e_gs02.png", prj5)))

    # ============================================================ (d) two-unit array
    run = json.loads((VIZ / "rt-l2/imam-vortex.json").read_text(encoding="utf-8"))
    farm_text = run["farm_file"]
    farm = parse_farm(farm_text)
    units, platforms = [], {}
    for n in (1, 2):
        un = unit_scene(VIZ / f"rt-l2/unit-{n}/extract.json", VIZ / f"rt-l2/unit-{n}/floating-inputs.json",
                        VIZ / f"rt-l2/unit-{n}/state-CrosswindPrepTransOut-k40401.npz")
        un["offset"] = np.asarray(run["offsets_m"][str(n)], float)
        units.append(un)
        platforms[n] = (un["row"]["base_x"], un["offset"])
    flines, frows, placed = FR.farm_mooring_lines(farm, platforms)
    window4 = (2400, 1500)
    s = pv.Plotter(off_screen=True, window_size=list(window4))
    s.set_background("white")
    s.enable_anti_aliasing("ssaa")
    FR.add_sea(s, sea_level_z=0.0, seabed_z=None, sea_half_m=1150.0, sea_opacity=0.45)
    tops = []
    for un in units:
        shift = lambda pts, un=un: FR.unit_to_farm(pts, un["origin"], un["offset"])  # noqa: E731
        o = FR.farm_origin(un["offset"])
        s.add_mesh(FR.spar_polydata(un["row"]["base_x"], o), color=SPAR, smooth_shading=True, specular=0.25, ambient=0.35, diffuse=0.75)
        for part_name, part, key in FR.station_polydata(un["row"]["base_x"], o, un["deck"], un["azimuth"]):
            s.add_mesh(part, color=STATION[key], ambient=0.4, diffuse=0.7)
        w = un["wake"]
        add_wake(s, (shift(w[0]), w[1], w[2]), (shift(un["rings"][0]), un["rings"][1], un["rings"][2]), width=0.9, ring_width=0.4)
        add_line(s, shift(un["tether"]), INK, 1.4)
        airframe.add_airframe(s, un["kite_R"], shift(un["kite_x"][None, :])[0], ground_point=shift(un["tether"][-1:])[0],
                              scale_lines=0.5)
        tops.append(FR.to_world(un["row"]["base_x"], o, [[0.0, 0.0, un["deck"]]])[0])
    for ln, fr in zip(flines, frows):
        add_line(s, ln, MOOR, 1.6)
    for number, pl in placed.items():
        s.add_mesh(pv.Sphere(radius=2.2, center=pl["point"]), color=STATION["drum"])
    kites = [FR.unit_to_farm(un["kite_x"][None, :], un["origin"], un["offset"])[0] for un in units]
    mid = 0.5 * (tops[0] + tops[1])
    tgt4 = np.array([mid[0], mid[1], 20.0])
    kb = np.degrees(np.arctan2(*(0.5 * (kites[0] + kites[1]) - mid)[[1, 0]]))
    camera(s, tgt4 + 2300.0 * FR.direction(13.0, kb - 70.0), tgt4 + [0.0, 0.0, 30.0])
    shared = [i for i, fr in enumerate(frows) if "free" in fr["kinds"]]
    pts4 = {"unit1": tops[0], "unit2": tops[1], "kite1": kites[0], "kite2": kites[1],
            "shared": flines[shared[0]][len(flines[shared[0]]) // 2] if shared else mid,
            "clump": list(placed.values())[0]["point"] if placed else mid}
    prj4 = dict(zip(pts4, project(s, list(pts4.values()), window4)))
    img4 = np.asarray(s.screenshot(return_img=True))[..., :3]
    s.close()
    rep["d"] = dict(zip(("box", "points"), crop_save(img4, "fig1d_array.png", prj4)))
    rep["d"]["spacing_m"] = float(np.linalg.norm(tops[0][:2] - tops[1][:2]))
    rep["source"] = dict(unit=str(STATE.name), period=K, time_s=u["t"], tether_period=u["tether_k"], array="rt-l2 unit-1, unit-2, k40401",
                         wake_clim="95th percentile of |circulation| of each state", note="mooring shapes are static catenaries between the MoorDyn ends at the "
                                                     "recorded platform poses; GS02 drawn after its dimensions")
    (OUT / "fig1_render.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v["box"] for k, v in rep.items() if isinstance(v, dict) and "box" in v}))


def parse_farm(text):
    lines = text.splitlines()
    out = dict(points={}, lines=[])
    sect = None
    for ln in lines:
        s = ln.strip()
        if s.startswith("---"):
            up = s.upper()
            sect = "types" if "LINE TYPES" in up else "points" if "POINTS" in up else "lines" if "LINES" in up else \
                "options" if "OPTIONS" in up else None
            continue
        parts = s.split()
        if not parts or parts[0].startswith("(") or parts[0] in ("Name", "ID"):
            continue
        if sect == "types":
            out.update(diameter_m=float(parts[1]), mass_kg_m=float(parts[2]), EA_N=float(parts[3]))
        elif sect == "points":
            att = parts[1].lower()
            kind = "fixed" if att == "fixed" else "free" if att in ("free", "vessel") and att == "free" else "unit"
            pt = dict(kind=kind, xyz=[float(v) for v in parts[2:5]], mass_kg=float(parts[5]), volume_m3=float(parts[6]))
            if kind == "unit":
                pt["unit"] = int(att.replace("turbine", ""))
            out["points"][int(parts[0])] = pt
        elif sect == "lines":
            out["lines"].append(dict(id=int(parts[0]), a=int(parts[2]), b=int(parts[3]), length_m=float(parts[4])))
        elif sect == "options" and len(parts) > 1 and parts[1] == "WtrDpth":
            out["depth_m"] = float(parts[0])
    return out


if __name__ == "__main__":
    main()
