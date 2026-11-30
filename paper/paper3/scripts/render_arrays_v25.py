"""Fig. 23 of paper 3 (v25): the arrays A1 (three units) and A3 (two units) with shared mooring lines, each as a whole
with the seabed, seen the same way, plus a close-up of one kite in each for the magnified insets on the right of each
panel (owner 11-26 15:01: give a and b a magnified view on the right). As render_arrays_v22.py, with the kite pixel
position in each whole view and the close-ups added. A1 is magnified at the kite farthest to the right in the view, A3 at its downwind unit.

  fig_array2_whole.png, fig_array2_zoom.png  two units, one shared line, vortex method with wake interference, still water (rt-l2),
                        CrosswindPrepTransOut, period 40401 (as panel d of v20's Fig. 23)
  fig_array3_whole.png, fig_array3_zoom.png  three units in line with the wind, two shared lines, table-based, still water (node3-l3-shared),
                        CrosswindNormal, period 54680, when the middle platform is farthest from its station.
                        The table-based run records no tether nodes, so each tether is drawn straight from the
                        tether point of its ground station on the deck (v27, owner 11-26 15:44) to the kite (its sag under about 139 kN is about 1.5 m); kite pose, platform
                        poses and the mooring are the run's own records.

Usage:  python render_arrays_v25.py RENDER_INPUTS_ROOT OUT_DIR L3_ROWS_DIR
L3_ROWS_DIR holds l3-unit-{1,2,3}-k54600-54760.json (extract_l3_rows.py, run on the first machine) and imam-shared.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_fig1 as R  # noqa: E402  (reads ROOT and OUT from sys.argv)

pv, FR = R.pv, R.FR
L3 = Path(sys.argv[3])
K3 = 54680
GROUND_Z = 10.023917070638419        # deck of the OC3 spar with GS02, as rt-l2's floating-inputs.json
WINDOW = (2600, 1100)
ZOOM_WINDOW = (1200, 900)
ZOOM_DIST, ZOOM_AZ, ZOOM_EL, CLIP_HALF = 55.0, 30.0, 15.0, 16.0    # as the insets of Fig. 14 (render_zoom_v20.py)


def zoom(name, kite_R, c, top, ground_point, tether_end=None, tether_dir=None, wake=None):
    """Close-up of one kite on a white background, seen from its downwind side as in Fig. 14."""
    bearing = float(np.degrees(np.arctan2(c[1] - top[1], c[0] - top[0])))
    q = pv.Plotter(off_screen=True, window_size=list(ZOOM_WINDOW))
    q.set_background("white")
    q.enable_anti_aliasing("ssaa")
    if wake is not None:
        clip = [c[0] - CLIP_HALF, c[0] + CLIP_HALF, c[1] - CLIP_HALF, c[1] + CLIP_HALF, c[2] - CLIP_HALF, c[2] + CLIP_HALF]
        R.add_wake(q, wake[0], wake[1], width=1.0, ring_width=1.0, clip=clip, ring_opacity=0.35)
    R.airframe.add_airframe(q, kite_R, c, ground_point=ground_point, scale_lines=1.0)
    if tether_end is not None:
        d = np.asarray(tether_dir, float) / np.linalg.norm(tether_dir)
        R.add_line(q, np.vstack([tether_end - 2.0 * CLIP_HALF * d, tether_end]), R.INK, 3.5)
    R.camera(q, c + ZOOM_DIST * FR.direction(ZOOM_EL, bearing + ZOOM_AZ), c)
    img = np.asarray(q.screenshot(return_img=True))[..., :3]
    q.close()
    R.Image.fromarray(img).save(R.OUT / name)


def camera_whole(p, tops, kites, depth):
    p.add_mesh(FR.square_polydata(-depth, (0.0, 0.0), 1150.0), color=FR.SEABED_COLOUR, ambient=0.55, diffuse=0.6)
    mid = np.mean(tops, axis=0)
    kb = np.degrees(np.arctan2(*(np.mean(kites, axis=0) - mid)[[1, 0]]))
    tgt = np.array([mid[0], mid[1], -40.0])
    R.camera(p, tgt + 2600.0 * FR.direction(5.0, kb - 75.0), tgt, angle=30.0)


def two_units():
    run = json.loads((R.VIZ / "rt-l2/imam-vortex.json").read_text(encoding="utf-8"))
    farm = R.parse_farm(run["farm_file"])
    units, platforms = [], {}
    for n in (1, 2):
        un = R.unit_scene(R.VIZ / f"rt-l2/unit-{n}/extract.json", R.VIZ / f"rt-l2/unit-{n}/floating-inputs.json",
                          R.VIZ / f"rt-l2/unit-{n}/state-CrosswindPrepTransOut-k40401.npz")
        un["offset"] = np.asarray(run["offsets_m"][str(n)], float)
        units.append(un)
        platforms[n] = (un["row"]["base_x"], un["offset"])
    flines, _, placed = FR.farm_mooring_lines(farm, platforms)
    p = pv.Plotter(off_screen=True, window_size=list(WINDOW))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    FR.add_sea(p, sea_level_z=0.0, sea_half_m=1150.0, sea_opacity=0.45)
    tops, kites, zinfo = [], [], {}
    for n, un in enumerate(units, start=1):
        o = FR.farm_origin(un["offset"])
        shift = lambda pts, un=un: FR.unit_to_farm(pts, un["origin"], un["offset"])  # noqa: E731
        R.add_platform(p, un["row"]["base_x"], o, un["deck"], un["azimuth"])
        w, rg = un["wake"], un["rings"]
        R.add_wake(p, (shift(w[0]), w[1], w[2]), (shift(rg[0]), rg[1], rg[2]), width=0.9, ring_width=0.4)
        R.add_line(p, shift(un["tether"]), R.INK, 3.0)
        kx = shift(un["kite_x"][None, :])[0]
        R.airframe.add_airframe(p, un["kite_R"], kx, ground_point=shift(un["tether"][-1:])[0], scale_lines=0.5)
        tops.append(FR.to_world(un["row"]["base_x"], o, [[0.0, 0.0, un["deck"]]])[0])
        kites.append(kx)
        if n == 2:
            teth = shift(un["tether"])
            zinfo = dict(kite_R=un["kite_R"], c=kx, top=tops[-1], ground_point=teth[-1], tether_end=teth[-1], tether_dir=teth[-1] - teth[-2],
                         wake=((shift(w[0]), w[1], w[2]), (shift(rg[0]), rg[1], rg[2])))
    for ln in flines:                    # the part lying on the seabed is lifted 1 m so that it is not hidden by it
        ln = np.array(ln, float)
        ln[:, 2] = np.maximum(ln[:, 2], -farm["depth_m"] + 1.0)
        R.add_line(p, ln, R.MOOR, 3.2)
    for pl in placed.values():
        p.add_mesh(pv.Sphere(radius=2.2, center=pl["point"]), color=FR.STATION_COLOURS["drum"])
    camera_whole(p, tops, kites, farm["depth_m"])
    kite_px = R.project(p, [kites[1]], WINDOW)[0]
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    R.Image.fromarray(img).save(R.OUT / "fig_array2_whole.png")
    zoom("fig_array2_zoom.png", **zinfo)
    return dict(k=40401, t_s=units[0]["t"], zoom_unit=2, kite_px=kite_px)


def three_units():
    run = json.loads((L3 / "imam-shared.json").read_text(encoding="utf-8"))
    farm = R.parse_farm(run["farm_file"])
    units, platforms = [], {}
    for n in (1, 2, 3):
        d = json.loads((L3 / f"l3-unit-{n}-k54600-54760.json").read_text(encoding="utf-8"))
        row = next(r for r in d["rows"] if int(r["k"]) == K3)
        origin, deck = FR.base_origin(d["first"]["base_x"], GROUND_Z)
        un = dict(row=row, origin=origin, deck=deck, azimuth=float(row.get("platform_azi") or 0.0),
                  kite_x=np.asarray(row["Xg"], float) * FR.G_TO_WORLD, kite_R=np.asarray(row["rotation"], float),
                  offset=np.asarray(run["offsets_m"][str(n)], float), t=float(row["t"]))
        units.append(un)
        platforms[n] = (row["base_x"], un["offset"])
    flines, _, placed = FR.farm_mooring_lines(farm, platforms)
    p = pv.Plotter(off_screen=True, window_size=list(WINDOW))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    FR.add_sea(p, sea_level_z=0.0, sea_half_m=1150.0, sea_opacity=0.45)
    tops, kites, offsets = [], [], []
    for un in units:
        o = FR.farm_origin(un["offset"])
        R.add_platform(p, un["row"]["base_x"], o, un["deck"], un["azimuth"])
        top = FR.to_world(un["row"]["base_x"], o, [[0.0, 0.0, un["deck"]]])[0]
        kx = FR.unit_to_farm(un["kite_x"][None, :], un["origin"], un["offset"])[0]
        exit_point = FR.to_world(un["row"]["base_x"], o, FR.station_to_body([FR.station_tether_point_p()], un["deck"], un["azimuth"]))[0]
        R.add_line(p, np.vstack([exit_point, kx]), R.INK, 3.0)
        R.airframe.add_airframe(p, un["kite_R"], kx, ground_point=exit_point, scale_lines=0.5)
        tops.append(top)
        kites.append(kx)
        offsets.append(float(np.hypot(*un["row"]["base_x"][:2])))
    for ln in flines:                    # the part lying on the seabed is lifted 1 m so that it is not hidden by it
        ln = np.array(ln, float)
        ln[:, 2] = np.maximum(ln[:, 2], -farm["depth_m"] + 1.0)
        R.add_line(p, ln, R.MOOR, 3.2)
    for pl in placed.values():
        p.add_mesh(pv.Sphere(radius=2.2, center=pl["point"]), color=FR.STATION_COLOURS["drum"])
    camera_whole(p, tops, kites, farm["depth_m"])
    px = R.project(p, kites, WINDOW)
    j = int(np.argmax([q[0] for q in px]))  # the kite farthest to the right, so that the arrow to the inset is clear
    kite_px = px[j]
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    R.Image.fromarray(img).save(R.OUT / "fig_array3_whole.png")
    un = units[j]
    o = FR.farm_origin(un["offset"])
    exit_point = FR.to_world(un["row"]["base_x"], o, FR.station_to_body([FR.station_tether_point_p()], un["deck"], un["azimuth"]))[0]
    zoom("fig_array3_zoom.png", un["kite_R"], kites[j], tops[j], exit_point)
    return dict(zoom_unit=j + 1, kite_px=kite_px, all_kite_px=px, k=K3, t_s=units[0]["t"], platform_offsets_m=offsets, modes=[u["row"].get("flight_mode") for u in units])


if __name__ == "__main__":
    out = dict(two=two_units(), three=three_units())
    (R.OUT / "fig_arrays_v25.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, default=float))
