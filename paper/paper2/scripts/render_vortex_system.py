"""Off-screen render of the whole vortex system of the M600 model in a vortex-method mode, for Fig. 2a (schematic).

Geometry read from the repository (src/ and cases/, read-only):
  cases/qualification/m600_makani_xfoil_polars_pylons.json  (81 panels: wing 34, horizontal tail 8, vertical tail 7,
                                                             four pylons of 8; Makani AVL geometry)
  cases/rotors/m600_rotors_makani.json                       (8 actuator discs, D = 2.3 m)
  data/geo/fuselage-s030-r16.npz                             (fuselage, DRAWN ONLY: not in the aerodynamic model)
What is drawn (schematic, no computed state): the bound vortex at the quarter chord of every panel; the wake lattice
shed from every trailing edge, drawn straight along body +x and shortened (first rows darker = free rows, later rows
lighter = rows that only drift with the wind); the slipstream tube of rings behind each disc, also shortened.
Writes PNG and a JSON with the screen positions of anchor points for the symbols added in matplotlib.
"""
import json
import sys

import numpy as np
import pyvista as pv
from PIL import Image

SP = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
sys.path.insert(0, SP + "../../src")
from openfawe.aero.aircraft import load_aircraft  # noqa: E402

pv.OFF_SCREEN = True
CASE = SP + "../../cases/qualification/m600_makani_xfoil_polars_pylons.json"
ROT = SP + "../../cases/rotors/m600_rotors_makani.json"
FUS = SP + "data/geo/fuselage-s030-r16.npz"
OUT = SP + "out/"

INK = "#1d1d1b"
SURF = "#e9e7df"
BOUND = "#e34948"     # same red as the bound vortex and rings in Fig. 2b, c
FREE = "#2a78d6"      # same blue as the free rows in Fig. 2b
FROZ = "#9bbbe6"      # same light blue as the frozen rows in Fig. 2b
RING = "#e34948"

ROW_DX = 0.8          # drawn row spacing (m), schematic
N_FREE = 6            # drawn free rows
N_ROWS = 11           # drawn rows in total
RING_DX = 0.8         # drawn ring spacing (m), schematic
N_RINGS = 7           # rings are kept about as long as the free rows (2 s against 1.87 s)
MARK = "#52514e"
CTX = "#8fa3bf"       # faint grey-blue for the tail and pylon wakes
FOCUS_ROTOR = "Pto"   # rotor drawn in full colour and zoomed in Fig. 2c (top row, far tip, right on screen)


def polyline(list_of_point_arrays):
    pts, cells, off = [], [], 0
    for arr in list_of_point_arrays:
        arr = np.asarray(arr, float)
        pts.append(arr)
        cells.append(np.hstack([[len(arr)], np.arange(off, off + len(arr))]))
        off += len(arr)
    return pv.PolyData(np.vstack(pts), lines=np.hstack(cells))


def ring(c, axis, r, n=56):
    a = axis / np.linalg.norm(axis)
    e1 = np.cross(a, [0, 1, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    th = np.linspace(0, 2 * np.pi, n + 1)
    return c + r * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))


def world_to_screen(p, pt):
    ren = p.renderer
    ren.SetWorldPoint(*pt, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    h = p.window_size[1]
    return float(x), float(h - y)


def add_surface(p, w):
    le, te = np.asarray(w.leading_edge, float), np.asarray(w.trailing_edge, float)
    for j in range(len(le) - 1):
        quad = np.array([le[j], le[j + 1], te[j + 1], te[j]])
        p.add_mesh(pv.PolyData(quad, faces=np.array([4, 0, 1, 2, 3])), color=SURF, ambient=0.5, diffuse=0.55,
                   specular=0.0)
    lines = [np.vstack([le, te[::-1], le[:1]])] + [np.array([le[j], te[j]]) for j in range(len(le))]
    p.add_mesh(polyline(lines).tube(radius=0.010, n_sides=6), color="#6b6a66", lighting=False)
    qc = le + 0.25 * (te - le)
    p.add_mesh(polyline([qc]).tube(radius=0.045, n_sides=10), color=BOUND, lighting=False)
    return le, te, qc


def add_wake(p, te, light=False):
    """Wing wake in full colour; tail and pylon wakes (light=True) faint, as context."""
    ex = np.array([1.0, 0.0, 0.0])
    rows = [te + ROW_DX * k * ex for k in range(N_ROWS + 1)]
    for k in range(N_ROWS):
        if light:
            col, rad, op = CTX, 0.007, (0.45 if k < N_FREE else 0.18)
        elif k < N_FREE:
            col, rad, op = FREE, 0.015, 1.0
        else:
            col, rad, op = FROZ, 0.009, max(0.18, 0.6 - 0.07 * (k - N_FREE))
        segs = [rows[k + 1]] + [np.array([rows[k][j], rows[k + 1][j]]) for j in range(len(te))]
        p.add_mesh(polyline(segs).tube(radius=rad, n_sides=5), color=col, opacity=op, lighting=False)
    return rows


def dashed(p, pts, n_sub=3, radius=0.03, color=MARK):
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        t = np.linspace(0.0, 1.0, 2 * n_sub + 1)
        q = a[None, :] + t[:, None] * (b - a)[None, :]
        segs += [q[i:i + 2] for i in range(0, 2 * n_sub, 2)]
    p.add_mesh(polyline(segs).tube(radius=radius, n_sides=6), color=color, lighting=False)


def screen_box(p, pts):
    sc = np.array([world_to_screen(p, q) for q in pts])
    return [float(sc[:, 0].min()), float(sc[:, 1].min()), float(sc[:, 0].max()), float(sc[:, 1].max())]


def main():
    a = load_aircraft(CASE)
    wings = list(a.wing.wings)
    counts = [len(w.leading_edge) - 1 for w in wings]
    assert counts == [34, 8, 7, 8, 8, 8, 8], counts
    rot = json.load(open(ROT))
    p = pv.Plotter(off_screen=True, window_size=[3600, 2200])
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    anchors = {}
    qcs, wakes, edges = [], [], []
    for i, w in enumerate(wings):
        le, te, qc = add_surface(p, w)
        qcs.append(qc)
        edges.append((le, te))
        wakes.append(add_wake(p, te, light=i >= 1))
    # boundaries of the free rows (N_f) and of the kept rows (N_k) on the wing wake
    dashed(p, wakes[0][N_FREE])
    dashed(p, wakes[0][N_ROWS])
    with np.load(FUS) as d:
        nodes, quads = d["nodes"], d["quads"]
    faces = np.column_stack([np.full(len(quads), 4), quads]).ravel()
    p.add_mesh(pv.PolyData(np.asarray(nodes, float), faces=faces), color="#b9bec6", smooth_shading=True,
               ambient=0.35, diffuse=0.7, specular=0.1)
    D = rot["diameter_m"]
    ring_pts = {}
    focus_rotor = FOCUS_ROTOR
    for r in rot["rotors"]:
        main = r["label"] == focus_rotor
        c = np.asarray(r["centre_m"], float)
        ax = np.asarray(r["axis"], float)
        p.add_mesh(pv.Disc(center=c, inner=0.0, outer=D / 2, normal=ax, r_res=1, c_res=64), color="#6c7480",
                   opacity=0.30 if main else 0.16, lighting=False)
        p.add_mesh(polyline([ring(c, ax, D / 2)]).tube(radius=0.020, n_sides=6), color="#3e4652",
                   opacity=1.0 if main else 0.45, lighting=False)
        pts = [ring(c, ax, D / 2)]
        for k in range(1, N_RINGS + 1):
            ck = c + k * RING_DX * np.array([1.0, 0.0, 0.0])
            op = (1.0 - 0.08 * k) if main else 0.28 * (1.0 - 0.06 * k)
            rk = ring(ck, ax, D / 2)
            pts.append(rk)
            p.add_mesh(polyline([rk]).tube(radius=0.018 if main else 0.010, n_sides=6), color=RING, opacity=op,
                       lighting=False)
        ring_pts[r["label"]] = (r["row"], np.vstack(pts))
    # apparent wind (towards body +x, ahead of the nose) and lift (body +z)
    wind0 = np.array([-7.0, 6.0, 0.5])
    p.add_mesh(pv.Arrow(start=wind0, direction=(1, 0, 0), scale=3.0, tip_length=0.25, tip_radius=0.07,
                        shaft_radius=0.025), color="#2a78d6")
    lift0 = np.array([0.6, -8.0, 0.3])
    p.add_mesh(pv.Arrow(start=lift0, direction=(0, 0, 1), scale=3.4, tip_length=0.25, tip_radius=0.08,
                        shaft_radius=0.03), color="#008300")
    focus = np.array([2.8, 0.0, -0.6])
    direction = np.array([-0.42, 0.80, 0.36])
    direction /= np.linalg.norm(direction)
    p.camera.focal_point = focus
    p.camera.position = focus + 50.0 * direction
    p.camera.up = (0, 0, 1)
    p.camera.view_angle = 19.0
    p.render()
    wing = qcs[0]
    le0, te0 = edges[0]
    anchors["wind"] = world_to_screen(p, wind0 + np.array([1.5, 0.0, 0.0]))
    anchors["lift"] = world_to_screen(p, lift0 + np.array([0.0, 0.0, 3.4]))
    near = int(np.argmax(le0[:, 1]))          # node index of the wing tip nearest the camera (+y)
    far = int(np.argmin(le0[:, 1]))
    sgn = -1 if near > far else 1             # step from the near tip towards the root
    # bound vortex label: the quarter-chord node next to the near tip
    anchors["bound"] = world_to_screen(p, wing[near + sgn * 1])
    # rings label: top of the third ring of the top rotor highest on screen
    tops = []
    for r in rot["rotors"]:
        if r["row"] == "top":
            c = np.asarray(r["centre_m"], float)
            tops.append(world_to_screen(p, c + np.array([3 * RING_DX, 0.0, D / 2])))
    anchors["rings"] = min(tops, key=lambda v: v[1])
    # N_f and N_k labels and the two convection laws at the near-tip end of the wing wake
    anchors["nf"] = world_to_screen(p, wakes[0][N_FREE][near])
    anchors["nk"] = world_to_screen(p, wakes[0][N_ROWS][near])
    anchors["free"] = world_to_screen(p, wakes[0][N_FREE // 2][near])
    anchors["frozen"] = world_to_screen(p, wakes[0][(N_FREE + N_ROWS) // 2][near])
    # box (b): four wing panels near the near tip and the first rows of their wake
    j0, j1 = sorted((near + sgn * 3, near + sgn * 7))
    pts_b = np.vstack([le0[j0:j1 + 1], te0[j0:j1 + 1]] + [wakes[0][k][j0:j1 + 1] for k in range(0, 4)])
    boxes = {"b": screen_box(p, pts_b)}
    # box (c): the top rotor rightmost on screen and its rings
    boxes["c"] = screen_box(p, ring_pts[focus_rotor][1])
    path = OUT + "render_vortex_system.png"
    p.screenshot(path)
    p.close()
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    mask = np.any(arr < 250, axis=2)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (max(cols[0] - 20, 0), max(rows[0] - 20, 0), min(cols[-1] + 20, arr.shape[1]),
           min(rows[-1] + 20, arr.shape[0]))
    img.crop(box).save(path)
    anchors = {k: (v[0] - box[0], v[1] - box[1]) for k, v in anchors.items()}
    boxes = {k: [v[0] - box[0], v[1] - box[1], v[2] - box[0], v[3] - box[1]] for k, v in boxes.items()}
    json.dump(dict(anchors=anchors, boxes=boxes, size=[int(box[2] - box[0]), int(box[3] - box[1])],
                   rotors=[(r["label"], r["row"]) for r in rot["rotors"]]),
              open(OUT + "render_vortex_system.json", "w"), indent=1)


if __name__ == "__main__":
    main()
