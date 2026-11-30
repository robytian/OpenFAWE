"""Renders for the graphical abstract of paper 3 (v27; owner 11-26 15:44: with the wakes, the tethers must reach the
platforms, and the dark seabed seen through the sea looks bad).

The three-unit array A1 was flown with tables only and has no wake, so the abstract uses the two-unit array A3
(rt-l2-shared, vortex method with wake interference, still water, CrosswindPrepTransOut, period 40401, as Fig. 23b).
The tethers are the run's own tether nodes, from the ground station on each deck to the kite. No seabed is drawn, as
in Fig. 1a; the mooring lines are seen through the sea surface.

  ga_array.png    the two units with their wakes, flight paths, tethers, platforms and shared mooring
  ga_kite.png     the downwind kite close up from its lift side with its wake lattice and rotor ring tubes, as Fig. 1b
  ga_render.json  pixel position of that kite in ga_array.png

Usage:  python render_ga_v27.py RENDER_INPUTS_ROOT OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_fig1 as R  # noqa: E402  (reads ROOT and OUT from sys.argv)

pv, FR = R.pv, R.FR
K = 40401
WINDOW = (2000, 1330)
KITE_WINDOW = (1400, 1330)


def load():
    run = json.loads((R.VIZ / "rt-l2/imam-vortex.json").read_text(encoding="utf-8"))
    farm = R.parse_farm(run["farm_file"])
    units, platforms = [], {}
    for n in (1, 2):
        un = R.unit_scene(R.VIZ / f"rt-l2/unit-{n}/extract.json", R.VIZ / f"rt-l2/unit-{n}/floating-inputs.json",
                          R.VIZ / f"rt-l2/unit-{n}/state-CrosswindPrepTransOut-k{K}.npz")
        un["offset"] = np.asarray(run["offsets_m"][str(n)], float)
        shift = lambda pts, un=un: FR.unit_to_farm(np.asarray(pts, float), un["origin"], un["offset"])  # noqa: E731
        w, rg = un["wake"], un["rings"]
        un["W"] = ((shift(w[0]), w[1], w[2]), (shift(rg[0]), rg[1], rg[2]))
        un["T"] = shift(un["tether"])
        un["K"] = shift(un["kite_x"][None, :])[0]
        un["P"] = shift(R.flight_path(R.VIZ / f"rt-l2/unit-{n}/extract.json", K, 20.0))
        un["o"] = FR.farm_origin(un["offset"])
        un["top"] = FR.to_world(un["row"]["base_x"], un["o"], [[0.0, 0.0, un["deck"]]])[0]
        units.append(un)
        platforms[n] = (un["row"]["base_x"], un["offset"])
    flines, _, placed = FR.farm_mooring_lines(farm, platforms)
    return farm, units, flines, placed


def array_view(units, flines, placed):
    p = pv.Plotter(off_screen=True, window_size=list(WINDOW))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    tops = np.array([u["top"] for u in units])
    FR.add_sea(p, sea_level_z=0.0, sea_half_m=1000.0, sea_centre=tops.mean(0)[:2], sea_opacity=0.5)
    for un in units:
        R.add_wake(p, *un["W"], width=1.0, ring_width=0.5)
        R.add_line(p, un["P"], "#4a4a4a", 2.2)
        R.add_platform(p, un["row"]["base_x"], un["o"], un["deck"], un["azimuth"])
        R.add_line(p, un["T"], R.INK, 3.2)
        R.airframe.add_airframe(p, un["kite_R"], un["K"], ground_point=un["T"][-1], scale_lines=0.6)
    for ln in flines:
        R.add_line(p, np.asarray(ln, float), R.MOOR, 3.0)
    for pl in placed.values():
        p.add_mesh(pv.Sphere(radius=2.2, center=pl["point"]), color=FR.STATION_COLOURS["drum"])
    kites = np.array([u["K"] for u in units])
    cloud = np.vstack([u["W"][0][0][::50] for u in units] + [tops])
    centre = 0.5 * (cloud.min(0) + cloud.max(0))
    size = float(np.linalg.norm(cloud.max(0) - cloud.min(0)))
    mid = tops.mean(0)
    kb = np.degrees(np.arctan2(*(kites.mean(0) - mid)[[1, 0]]))
    R.camera(p, centre + 1.35 * size * FR.direction(11.0, kb - 60.0), centre + [0.0, 0.0, -40.0])
    px = R.project(p, list(kites), WINDOW)
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    R.Image.fromarray(img).save(R.OUT / "ga_array.png")
    return px


def kite_view(un):
    c, kR = un["K"], un["kite_R"]
    aft, span, up = kR[:, 0], kR[:, 1], kR[:, 2]
    half = 24.0
    clip = [c[0] - half, c[0] + half, c[1] - half, c[1] + half, c[2] - half, c[2] + half]
    q = pv.Plotter(off_screen=True, window_size=list(KITE_WINDOW))
    q.set_background("white")
    q.enable_anti_aliasing("ssaa")
    FR.add_sea(q, sea_level_z=0.0, sea_half_m=700.0, sea_centre=c[:2], sea_opacity=0.62)
    R.add_wake(q, *un["W"], width=1.0, ring_width=2.2, clip=clip, ring_opacity=0.95)
    R.airframe.add_airframe(q, kR, c, ground_point=un["T"][-1], scale_lines=1.0)
    t = un["T"]
    d = (t[-1] - t[-2]) / np.linalg.norm(t[-1] - t[-2])
    R.add_line(q, [t[-1], t[-1] - 14.0 * d], R.INK, 3.5)
    dcl = -0.45 * aft + 0.6 * up - 0.66 * span          # lift side, as Fig. 1b
    dcl /= np.linalg.norm(dcl)
    R.camera(q, c + 6.0 * aft + 50.0 * dcl, c + 6.0 * aft, up=up)
    img = np.asarray(q.screenshot(return_img=True))[..., :3]
    q.close()
    R.Image.fromarray(img).save(R.OUT / "ga_kite.png")


if __name__ == "__main__":
    farm, units, flines, placed = load()
    px = array_view(units, flines, placed)
    kite_view(units[1])
    out = dict(k=K, t_s=units[0]["t"], kite_px=px[1], all_kite_px=px, magnified_unit=2)
    (R.OUT / "ga_render.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, default=float))
