"""Renders for Fig. 14 of paper 3 (v20): the whole floating unit of V-0 at four instants, as render_results_v17.single(),
plus a close-up of the kite at each instant seen from the same direction, for the magnified insets (owner 11-25 14:58:
the kite cannot be seen in the whole-system view, magnify it in the top right corner with a circle and an arrow).

Writes fig_flight_<mode>.png (unchanged view), fig_flight_<mode>_zoom.png and fig_flight_zoom.json (pixel position of the
kite in each whole-system render).

Usage:  python render_zoom_v20.py RENDER_INPUTS_ROOT OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_fig1 as R  # noqa: E402  (reads ROOT and OUT from sys.argv)

pv, FR, WF = R.pv, R.FR, R.WF
WS = R.ROOT / "local/accel-20261001/runs-node3/node3-rt-spar/wake-states"
SINGLE = [("HoverAccel", 37112), ("TransIn", 37614), ("CrosswindPrepTransOut", 40401), ("HoverTransOut", 42833)]
WINDOW = (2000, 1250)
ZOOM_WINDOW = (1200, 900)
ZOOM_DIST = float(__import__("os").environ.get("ZD", 55.0))     # m from the kite
CLIP_HALF = float(__import__("os").environ.get("CH", 16.0))     # m, wake drawn in the close-up
ZOOM_AZ = float(__import__("os").environ.get("ZA", 30.0))       # deg from the platform-to-kite bearing (downwind side)
ZOOM_EL = float(__import__("os").environ.get("ZE", 15.0))       # deg


def main():
    moor = R.FV.moordyn(R.VIZ / "rt-spar-MoorDyn.dat")
    weight = R.submerged_weight(moor["mass_kg_m"], moor["diameter_m"])
    field = WF.WaveField.load(R.VIZ / "pictures-rt-spar-v2/rt-spar-wave-field.npz")
    ref = R.unit_scene(R.VIZ / "rt-spar-extract.json", R.VIZ / "rt-spar-floating-inputs.json", WS / "state-CrosswindPrepTransOut-k40401.npz")
    top0 = FR.to_world(ref["row"]["base_x"], ref["origin"], [[0.0, 0.0, ref["deck"]]])[0]
    bearing = float(np.degrees(np.arctan2(ref["kite_x"][1] - top0[1], ref["kite_x"][0] - top0[0])))
    tgt = np.array([top0[0], top0[1], -60.0]) + 0.25 * np.r_[ref["kite_x"][:2] - top0[:2], 0.0]
    view = FR.direction(12.0, bearing + 70.0)
    cam = (tgt + 2350.0 * view, tgt)
    rep = []
    for mode, k in SINGLE:
        u = R.unit_scene(R.VIZ / "rt-spar-extract.json", R.VIZ / "rt-spar-floating-inputs.json", WS / f"state-{mode}-k{k}.npz")
        row, origin = u["row"], u["origin"]
        lines, _ = FR.mooring_lines(row["base_x"], origin, moor["anchors"], moor["fairleads"], moor["length_m"], weight, moor["EA_N"])
        p = pv.Plotter(off_screen=True, window_size=list(WINDOW))
        p.set_background("white")
        p.enable_anti_aliasing("ssaa")
        surface = FR.wave_surface_polydata(field, u["t"], origin, top0[:2], 950.0)
        FR.add_sea(p, sea_level_z=-u["ground_z"], sea_half_m=950.0, sea_centre=top0[:2], sea_opacity=0.4, sea_surface=surface, origin=origin)
        R.add_wake(p, u["wake"], u["rings"], width=1.0, ring_width=0.5)
        R.add_line(p, R.flight_path(R.VIZ / "rt-spar-extract.json", k, 20.0), "#4a4a4a", 2.4)
        R.add_platform(p, row["base_x"], origin, u["deck"], u["azimuth"])
        for ln in lines:
            R.add_line(p, ln, R.MOOR, 3.0)
        R.add_line(p, u["tether"], R.INK, 3.2)
        R.airframe.add_airframe(p, u["kite_R"], u["kite_x"], ground_point=u["tether"][-1], scale_lines=0.6)
        R.camera(p, *cam)
        kite_px = R.project(p, [u["kite_x"]], WINDOW)[0]
        img = np.asarray(p.screenshot(return_img=True))[..., :3]
        p.close()
        R.Image.fromarray(img).save(R.OUT / f"fig_flight_{mode}.png")

        # close-up of the kite from the same viewing direction, white background
        c = u["kite_x"]
        clip = [c[0] - CLIP_HALF, c[0] + CLIP_HALF, c[1] - CLIP_HALF, c[1] + CLIP_HALF, c[2] - CLIP_HALF, c[2] + CLIP_HALF]
        q = pv.Plotter(off_screen=True, window_size=list(ZOOM_WINDOW))
        q.set_background("white")
        q.enable_anti_aliasing("ssaa")
        if len(u["wake"][1]):
            R.add_wake(q, u["wake"], u["rings"], width=1.0, ring_width=1.0, clip=clip, ring_opacity=0.35)
        R.airframe.add_airframe(q, u["kite_R"], c, ground_point=u["tether"][-1], scale_lines=1.0)
        teth = np.asarray(u["tether"], float)
        d = teth[-1] - teth[-2]
        R.add_line(q, np.vstack([teth[-1] - 2.0 * CLIP_HALF * d / np.linalg.norm(d), teth[-1]]), R.INK, 3.5)
        R.camera(q, c + ZOOM_DIST * FR.direction(ZOOM_EL, bearing + ZOOM_AZ), c)
        zimg = np.asarray(q.screenshot(return_img=True))[..., :3]
        q.close()
        R.Image.fromarray(zimg).save(R.OUT / f"fig_flight_{mode}_zoom.png")
        rep.append(dict(mode=mode, k=k, t_s=u["t"], kite_px=kite_px, file=f"fig_flight_{mode}.png",
                        zoom=f"fig_flight_{mode}_zoom.png", zoom_distance_m=ZOOM_DIST, zoom_azimuth_from_bearing_deg=ZOOM_AZ, zoom_elevation_deg=ZOOM_EL))
    (R.OUT / "fig_flight_zoom.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps(rep, default=float))


if __name__ == "__main__":
    main()
