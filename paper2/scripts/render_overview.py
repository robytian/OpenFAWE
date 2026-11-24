"""Renders for Fig. 1 (one figure that introduces all modules).

Main scene: the vortex-method flight at t = 449.79 s in CrosswindNormal (stored wake state, data/fig17), with the
ground station, the tether chord, the flight path of the preceding 50 s and the whole wake of 1872 rows. The kite is
drawn at true size. Close-up: the same state clipped around the airframe, showing the lifting-surface lattice, the
newest wake rows and the rotor ring tubes. Labels and leader lines are added in PowerPoint (fig01_overview.pptx); the
JSON gives the image coordinates of the points the labels refer to.
Frame: x = x_g, y = -y_g, z = height (z = -z_g + 6.122 m, as in render_trajectories.py).
"""
import csv
import json
from pathlib import Path

import sys

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m600mesh  # noqa: E402

pv.OFF_SCREEN = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
K = "0044979"
T = 449.79
OFF = 6.122
CMAP = LinearSegmentedColormap.from_list("wake", ["#a9bedb", "#6f93c4", "#2f619f", "#163a6b"])
GMAX = 20.0
GREY = "#9a9891"


def shift(m):
    m = m.copy()
    m.points[:, 2] += OFF
    return m


def path(t0, t1):
    rows = [r for r in csv.DictReader(open(ROOT / "data/s8-bp6/s8-trajectory3d-Bprime.csv")) if t0 <= float(r["t_s"]) <= t1]
    return np.array([[float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])] for r in rows])


def attitude(t0):
    rows = list(csv.DictReader(open(ROOT / "data/attitude/bp7-attitude.csv", encoding="utf-8")))
    t = np.array([float(r["t_s"]) for r in rows])
    r = rows[int(np.argmin(np.abs(t - t0)))]
    R = np.array([[float(r[f"R_wb_{i}{j}"]) for j in (1, 2, 3)] for i in (1, 2, 3)])
    X = np.array([float(r["x_g_m"]), -float(r["y_g_m"]), float(r["height_m"])])
    return float(r["t_s"]), R, X


def project(p, pts, window):
    ren = p.renderer
    out = []
    for q in pts:
        ren.SetWorldPoint(*q, 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        out.append([float(x), float(window[1] - y)])
    return out


def crop_save(img, name, pts, pad=14):
    mask = np.any(img < 248, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad, img.shape[1]),
           min(rows[-1] + pad, img.shape[0]))
    Image.fromarray(img).crop(box).save(OUT / name)
    return box, {k: [v[0] - box[0], v[1] - box[1]] for k, v in pts.items()}


def main():
    w = shift(pv.read(ROOT / f"data/fig17/wake_{K}.vtp"))
    s = shift(pv.read(ROOT / f"data/fig17/surfaces_{K}.vtp"))
    f = shift(pv.read(ROOT / f"data/fig17/fuselage_{K}.vtp"))
    ring = w.cell_data["ring"]
    wing = w.extract_cells(np.where(ring == 0)[0])
    rings = w.extract_cells(np.where(ring == 1)[0])
    wing.cell_data["absG"] = np.abs(wing.cell_data["Gamma_m2_s"])
    centre = np.asarray(f.center)
    # rotor discs: rigid transform from body axes (m600mesh) to the stored state, fitted on the 81 panel centres
    pm = m600mesh.parts()
    A = np.asarray(pm["surfaces"].cell_centers().points)
    Bc = np.asarray(s.cell_centers().points)
    ca, cb = A.mean(0), Bc.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (Bc - cb))
    Rf = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    tf = cb - Rf @ ca
    fit_res = float(np.max(np.linalg.norm(A @ Rf.T + tf - Bc, axis=1)))
    discs = pm["discs"].copy()
    discs.points = np.asarray(discs.points) @ Rf.T + tf
    disc_centres = [np.asarray(b.center) for b in discs.split_bodies()]
    wing_ids = [i for i in range(34)]
    yb = A[wing_ids, 1]
    wing_pt = Bc[wing_ids[int(np.argmin(np.abs(yb - 8.0)))]]
    t_a, R, X = attitude(T)
    bridle = X - 4.786 * R[:, 2]
    drum = np.array([0.0, 0.0, 8.0])
    P = path(T - 50.0, T)

    # ---------------- main scene ----------------
    window = (2000, 1400)
    p = pv.Plotter(off_screen=True, window_size=list(window))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    lines = []
    for x in np.arange(-150, 51, 50):
        lines.append([[x, -50, 0], [x, 150, 0]])
    for y in np.arange(-50, 151, 50):
        lines.append([[-150, y, 0], [50, y, 0]])
    pts = np.array([q for l in lines for q in l], float)
    cells = np.hstack([[2, 2 * k, 2 * k + 1] for k in range(len(lines))])
    p.add_mesh(pv.PolyData(pts, lines=cells), color="#e6e5df", line_width=1.0, lighting=False)
    p.add_mesh(wing, scalars="absG", cmap=CMAP, clim=(0.0, GMAX), line_width=1.5, lighting=False,
               show_scalar_bar=False)
    p.add_mesh(rings, color="#6e6e6e", opacity=0.55, line_width=0.7, lighting=False)
    p.add_mesh(pv.lines_from_points(P), color=GREY, line_width=1.6, lighting=False)
    p.add_mesh(s, color="#d9d7cf", ambient=0.5, diffuse=0.55, show_edges=True, edge_color="#1d1d1b", line_width=0.4)
    p.add_mesh(f, color="#8a8f98", smooth_shading=True)
    p.add_mesh(discs, color="#3f4651", opacity=0.8, lighting=False)
    p.add_mesh(pv.lines_from_points(np.array([drum, bridle])), color="#1d1d1b", line_width=2.2)
    p.add_mesh(pv.Cube(center=(0, 0, 3.0), x_length=18, y_length=12, z_length=6), color="#6c7684")
    p.add_mesh(pv.Cylinder(center=(0, 0, 8.0), direction=(1, 0, 0), radius=3.5, height=8, resolution=40),
               color="#3f4651", smooth_shading=True)
    focus = np.array([-190.0, 205.0, 135.0])
    d = np.array([0.45, -0.85, 0.16])
    d /= np.linalg.norm(d)
    p.camera.focal_point = focus
    p.camera.position = focus + 1180 * d
    p.camera.up = (0, 0, 1)
    p.camera.view_angle = 30.0
    p.renderer.ResetCameraClippingRange()
    p.render()
    wb = np.asarray(wing.bounds).reshape(3, 2).mean(axis=1)
    anchors = {"kite": centre, "ground_station": np.array([0.0, 0.0, 6.0]), "tether": 0.5 * (drum + bridle),
               "wake": wb, "path": P[len(P) // 3], "origin": np.array([0.0, 0.0, 0.0])}
    prj = dict(zip(anchors, project(p, list(anchors.values()), window)))
    img = np.asarray(p.screenshot(return_img=True))[..., :3]
    p.close()
    box, prj = crop_save(img, "render_overview_main.png", prj)

    # ---------------- close-up of the airframe ----------------
    half = 24.0
    b = [centre[0] - half, centre[0] + half, centre[1] - half, centre[1] + half, centre[2] - half, centre[2] + half]
    wc = wing.clip_box(b, invert=False)
    rc = rings.clip_box(b, invert=False)
    window2 = (1600, 1200)
    q = pv.Plotter(off_screen=True, window_size=list(window2))
    q.set_background("white")
    q.enable_anti_aliasing("ssaa")
    q.add_mesh(wc, scalars="absG", cmap=CMAP, clim=(0.0, GMAX), line_width=1.2, lighting=False,
               show_scalar_bar=False)
    q.add_mesh(rc, color="#4d4d4d", opacity=0.6, line_width=0.9, lighting=False)
    q.add_mesh(discs, color="#3f4651", opacity=0.8, lighting=False)
    q.add_mesh(s, color="#e4e2da", ambient=0.5, diffuse=0.55, show_edges=True, edge_color="#1d1d1b", line_width=0.8)
    q.add_mesh(f, color="#8a8f98", smooth_shading=True)
    span = R[:, 1]
    up = R[:, 2]
    aft = R[:, 0]
    dcl = -0.55 * aft + 0.55 * up + 0.62 * span
    dcl /= np.linalg.norm(dcl)
    q.camera.focal_point = centre + 4.0 * aft
    q.camera.position = centre + 4.0 * aft + 70.0 * dcl
    q.camera.up = tuple(up)
    q.camera.view_angle = 30.0
    q.renderer.ResetCameraClippingRange()
    q.render()
    tip = centre + 12.0 * span
    ht = [i for i in range(len(A)) if A[i, 0] > 6.5 and abs(A[i, 2] + 0.82) < 0.1]
    anchors2 = {"wing": wing_pt, "rings": disc_centres[0], "fuselage": centre, "wake_near": centre + 14.0 * aft,
                "wing_p10": Bc[wing_ids[int(np.argmin(np.abs(yb - 10.0)))]],
                "wing_m10": Bc[wing_ids[int(np.argmin(np.abs(yb + 10.0)))]],
                "htail": Bc[ht].mean(axis=0)}
    for i, dc in enumerate(disc_centres):
        anchors2[f"disc{i}"] = dc
    prj2 = dict(zip(anchors2, project(q, list(anchors2.values()), window2)))
    img2 = np.asarray(q.screenshot(return_img=True))[..., :3]
    q.close()
    box2, prj2 = crop_save(img2, "render_overview_kite.png", prj2)

    (OUT / "render_overview.json").write_text(json.dumps(dict(
        main=dict(box=[int(x) for x in box], size=[int(box[2] - box[0]), int(box[3] - box[1])], points=prj),
        kite=dict(box=[int(x) for x in box2], size=[int(box2[2] - box2[0]), int(box2[3] - box2[1])], points=prj2),
        t_state=T, t_attitude=t_a, gamma_max=GMAX, disc_fit_residual_m=fit_res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
