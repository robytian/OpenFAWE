"""Three-dimensional view of a floating unit with PyVista (VTK): the kite and its wake, the tether, the spar platform
with the ground station on it, the mooring lines, the wave surface and the seabed, in one scene (OF-0011 revision 7
addendum 30 and its supplement 1).

Optional module (requires ``pyvista``); nothing here changes a computation. Axes: the flight's world frame - z up,
origin at the deck point's place at the start (``SparBase.origin``); OpenFAST's global frame (origin at the mean sea
level under the platform's rest position) is the same axes shifted by that origin.

Style (owner 2026-11-18 00:29-00:34): white ground, the colours of the earlier white wake figures (the wake by its
signed circulation in RdBu_r, the rotor rings in oranges, the tether dark), the waves a blue surface at true scale, the
seabed brown, the spar yellow, the ground station in a colour that stands out.

What is computed and what is a sketch:

* the kite's pose, the wake network, the tether's nodes and the platform's pose are the flight's own records;
* the wave surface is the flight's own wave field (``floating.wave_field``: the SeaState input's first-order
  long-crested waves, recomputed or recorded), drawn at its true height;
* the platform's shape is the OC3 Hywind definition; the ground station on it is drawn after Makani's GS02 dimensions
  (drum, level wind, perch) at the recorded azimuth, without its tower - nothing of it enters a computation;
* the mooring lines run between the anchors and the fairleads of the MoorDyn input, the fairleads carried by the
  platform's pose - but their shape is a static elastic catenary (``floating.catenary``), the records hold no line
  nodes.
"""
import math

import numpy as np

from .aero_render import wake_polydata, wing_polydata

G_TO_WORLD = np.array([1.0, -1.0, -1.0])               # the ground frame g (z down) to the world frame, by component
OC3_PROFILE = ((10.0, 3.25), (-4.0, 3.25), (-12.0, 4.7), (-120.0, 4.7))      # (z from the mean sea level, radius), m
BACKGROUND = "white"
SPAR_COLOUR = "#F5B700"                                # the yellow of offshore structures
STATION_COLOURS = dict(structure="#D55E00", drum="#3b4250", detail="#2b2f36")
TETHER_COLOUR, MOORING_COLOUR = "#2b2f36", "#4a5260"
SEA_COLOURS = ("#1f6fa8", "#3f97cf", "#9fd0ee")        # troughs to crests
SEA_COLOUR, SEABED_COLOUR, KITE_COLOUR, RING_COLOUR = "#3f97cf", "#8a5a2b", "#d9dde3", "#E6730F"
WAKE_COLOURS = ("#2166ac", "#67a9cf", "#b9c0c9", "#ef8a62", "#b2182b")   # RdBu_r's hues about a grey that shows on white
WAKE_BLUES = ("#b5d4ec", "#6baed6", "#2171b5", "#08306b")                # |circulation|: weak (still seen on white) to strong
WAKE_COLOURING = ("magnitude", "signed")
GS02_SKETCH = dict(drum_radius_m=1.88, drum_origin_p=(0.417, 0.0, -3.05), levelwind_origin_p=(-1.25, 0.4, -5.3),
                   perched_wing_pos_p=(0.4, 7.8, -4.3), gsg_pos_drum=(-2.1, 0.0, 1.348))   # cases/ground/makani_gs02_norway.json
# OF-0011 rev 7 add 32 supplement 7 (opt-in): the perch drawn with a gap for the perched M600's fuselage and the panel's
# top below its wing (the runs use only the three perch contactors, not these shapes)
GS02_SKETCH_CLEAR = dict(GS02_SKETCH, perch_gap_x=(-0.35, 1.40), perch_panel_top_m=2.4)


def quaternion_matrix(q):
    """Body-to-global rotation of the unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=float)/np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def platform_pose(base_x):
    """(position of the platform's reference point, body-to-global rotation) of the 13 states, OpenFAST's frame."""
    x = np.asarray(base_x, dtype=float)
    return x[:3].copy(), quaternion_matrix(x[3:7])


def base_origin(base_x0, ground_z_m):
    """The world frame's origin in OpenFAST's frame and the deck's height in the platform's axes: the deck point of
    the platform at its first state, which lies ``ground_z_m`` above the mean sea level (``SparBase``)."""
    p, R = platform_pose(base_x0)
    deck = (float(ground_z_m) - p[2])/R[2, 2]
    return p + R@np.array([0.0, 0.0, deck]), float(deck)


def to_world(base_x, origin, points_body):
    """Points given in the platform's axes (z up, origin at its reference point), in the world frame."""
    p, R = platform_pose(base_x)
    return p + np.atleast_2d(np.asarray(points_body, dtype=float))@R.T - np.asarray(origin, dtype=float)


def revolve(profile, sides=48):
    """Points and quad faces of a body of revolution about z: ``profile`` (z, radius) from one end to the other,
    closed by a disc at each end. Body axes."""
    profile = [(float(z), float(r)) for z, r in profile]
    angles = np.linspace(0.0, 2.0*np.pi, sides, endpoint=False)
    rings = [np.column_stack([r*np.cos(angles), r*np.sin(angles), np.full(sides, z)]) for z, r in profile]
    points = np.vstack(rings + [[0.0, 0.0, profile[0][0]], [0.0, 0.0, profile[-1][0]]])
    faces = []
    for k in range(len(profile) - 1):
        for j in range(sides):
            a, b = k*sides + j, k*sides + (j + 1) % sides
            faces.append([4, a, b, b + sides, a + sides])
    top, bottom = len(profile)*sides, len(profile)*sides + 1
    for j in range(sides):
        faces.append([3, top, (j + 1) % sides, j])
        last = (len(profile) - 1)*sides
        faces.append([3, bottom, last + j, last + (j + 1) % sides])
    return points, faces


def _poly(points, faces):
    import pyvista as pv
    return pv.PolyData(np.asarray(points, dtype=float), faces=np.concatenate([np.asarray(f) for f in faces]))


def spar_polydata(base_x, origin, profile=OC3_PROFILE, sides=48):
    """The spar at the platform's pose (the profile's z is measured in the platform's axes, from its reference point)."""
    points, faces = revolve(profile, sides)
    return _poly(to_world(base_x, origin, points), faces)


def station_to_body(points_p, deck_m, azimuth_rad=0.0):
    """Points of the ground station's platform frame p (Makani's: z down, turned by the azimuth about the vertical
    through the deck point) in the floating platform's axes (z up, origin at its reference point)."""
    c, s = math.cos(azimuth_rad), math.sin(azimuth_rad)
    q = np.atleast_2d(np.asarray(points_p, dtype=float))
    in_vessel = np.column_stack([c*q[:, 0] - s*q[:, 1], s*q[:, 0] + c*q[:, 1], q[:, 2]])     # the vessel frame, z down
    return in_vessel*G_TO_WORLD + [0.0, 0.0, float(deck_m)]


def station_parts(dims=None, sides=32):
    """The sketch of the ground station in its frame p (z down): a list of (name, points, faces, colour key). A
    turntable on the deck, the drum with its end at the tether's point on it (the ground-side gimbal), the level wind
    on its post and the perch boom with its panel. After GS02's dimensions; the shapes themselves are schematic."""
    d = dict(GS02_SKETCH if dims is None else dims)
    drum, gsg = np.asarray(d["drum_origin_p"], dtype=float), np.asarray(d["gsg_pos_drum"], dtype=float)
    lw, perch = np.asarray(d["levelwind_origin_p"], dtype=float), np.asarray(d["perched_wing_pos_p"], dtype=float)
    radius = float(d["drum_radius_m"])
    parts = []
    table, faces = revolve(((0.4, 3.4), (-0.3, 3.4)), sides)                      # revolve's z: the height above the deck point
    parts.append(("turntable", table*[1.0, 1.0, -1.0], faces, "structure"))        # (the spar's top is inside it)
    half = abs(float(gsg[0]))                                                     # the drum reaches the gimbal's place along its axis
    ring, faces = revolve(((half, radius), (-half, radius)), sides)
    along_x = np.column_stack([ring[:, 2], ring[:, 1], ring[:, 0]])               # the body of revolution laid along x
    parts.append(("drum", along_x + drum, faces, "drum"))
    for side in (-1.0, 1.0):                                                       # the drum's two supports
        foot = drum + [side*half, 0.0, 0.0]
        parts.append((f"support{int(side)}", *_box(foot[0] - 0.25, foot[0] + 0.25, -1.2, 1.2, foot[2], 0.0), "structure"))
    parts.append(("levelwind-post", *_box(lw[0] - 0.18, lw[0] + 0.18, lw[1] - 0.18, lw[1] + 0.18, lw[2], 0.0), "detail"))
    parts.append(("levelwind", *_box(lw[0] - 0.5, lw[0] + 0.5, lw[1] - 0.5, lw[1] + 0.5, lw[2] - 0.5, lw[2] + 0.3), "detail"))
    if "perch_gap_x" not in d and "perch_panel_top_m" not in d:
        parts.append(("perch-boom", *_box(perch[0] - 0.3, perch[0] + 0.3, 0.0, perch[1], -0.6, 0.0), "structure"))
        parts.append(("perch-panel", *_box(perch[0] - 2.2, perch[0] + 2.2, perch[1] - 0.15, perch[1] + 0.15, perch[2] - 1.2, 0.0),
                      "structure"))
        return parts
    gap = d.get("perch_gap_x", (perch[0] - 0.3, perch[0] + 0.3))
    top = -float(d.get("perch_panel_top_m", -(perch[2] - 1.2)))           # z down: the panel's top
    lo, hi = float(gap[0]), float(gap[1])
    parts.append(("perch-boom-a", *_box(lo - 0.3, lo, 0.0, perch[1], -0.6, 0.0), "structure"))
    parts.append(("perch-boom-b", *_box(hi, hi + 0.3, 0.0, perch[1], -0.6, 0.0), "structure"))
    parts.append(("perch-panel-a", *_box(perch[0] - 2.2, lo, perch[1] - 0.15, perch[1] + 0.15, top, 0.0), "structure"))
    parts.append(("perch-panel-b", *_box(hi, perch[0] + 2.2, perch[1] - 0.15, perch[1] + 0.15, top, 0.0), "structure"))
    return parts


def station_tether_point_p(dims=None):
    """Where the tether leaves the station in crosswind (the ground-side gimbal at the drum's end, drum angle zero), p."""
    d = dict(GS02_SKETCH if dims is None else dims)
    return np.asarray(d["drum_origin_p"], dtype=float) + np.asarray(d["gsg_pos_drum"], dtype=float)


def _box(x0, x1, y0, y1, z0, z1):
    points = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=float)
    faces = [[4, 0, 1, 3, 2], [4, 4, 6, 7, 5], [4, 0, 4, 5, 1], [4, 2, 3, 7, 6], [4, 0, 2, 6, 4], [4, 1, 5, 7, 3]]
    return points, faces


def station_polydata(base_x, origin, deck_m, azimuth_rad=0.0, dims=None):
    """The station's parts at the platform's pose: a list of (name, PolyData, colour key)."""
    return [(name, _poly(to_world(base_x, origin, station_to_body(points, deck_m, azimuth_rad)), faces), key)
            for name, points, faces, key in station_parts(dims)]


def sea_square(centre_xy, half_m, heading_deg=0.0):
    """The square of sea (and seabed) drawn: its centre, and its two unit vectors in the horizontal plane - the first
    along ``heading_deg`` (the waves' heading: the crests then lie along the second, and so do the mesh lines)."""
    b = np.deg2rad(float(heading_deg))
    return np.asarray(centre_xy, dtype=float), float(half_m), np.array([math.cos(b), math.sin(b)]), np.array([-math.sin(b), math.cos(b)])


def square_polydata(z, centre_xy=(0.0, 0.0), half_m=950.0, heading_deg=0.0):
    """A level square at the height z (the flat sea, the seabed)."""
    centre, half, e1, e2 = sea_square(centre_xy, half_m, heading_deg)
    corners = [centre + a*half*e1 + b*half*e2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return _poly(np.column_stack([np.array(corners), np.full(4, float(z))]), [[4, 0, 1, 2, 3]])


def wave_surface_polydata(field, t, origin, centre_xy=(0.0, 0.0), half_m=950.0, along_m=1.0, across_m=25.0):
    """The wave surface of ``field`` (``floating.wave_field.WaveField``, OpenFAST's frame) at time t over the square
    about ``centre_xy`` (world) that lies along the waves' heading, at its true height; point data ``elevation_m``.
    The field is the same along its crests, so the mesh is ``along_m`` fine along the heading and ``across_m`` along the
    crests; every mesh point carries the field's own value (no interpolation)."""
    origin = np.asarray(origin, dtype=float)
    centre, half, e1, e2 = sea_square(centre_xy, half_m, field.direction_deg)
    s = np.linspace(-half, half, int(round(2.0*half/along_m)) + 1)
    c = np.linspace(-half, half, int(round(2.0*half/across_m)) + 1)
    eta = field.along_heading(t, s + float(field.distance(centre[0] + origin[0], centre[1] + origin[1])))
    xy = centre + s[:, None, None]*e1 + c[None, :, None]*e2                      # [len(s), len(c), 2]
    points = np.column_stack([xy.reshape(-1, 2), np.repeat(eta - origin[2], len(c))])
    index = np.arange(len(s)*len(c)).reshape(len(s), len(c))
    quads = np.column_stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()])
    surface = _poly(points, np.column_stack([np.full(len(quads), 4), quads]))
    surface.point_data["elevation_m"] = np.repeat(eta, len(c))
    return surface


def solve_line(X, Z, segment, anchor_height=0.0, first=None):
    """The upper end's forces (H, V) of one line with the spans (X, Z) from its lower end, ``anchor_height`` above the
    seabed: ``catenary.solve_leg`` from the guess ``first`` and, where that does not converge, from the free-hanging
    inextensible catenary through the two ends and from a few slack and taut guesses. Raises ValueError when none
    converges - a display helper must say so, not draw something."""
    from .floating import catenary as C
    w, L, EA = segment.w, segment.L, segment.EA
    guesses = [] if first is None else [tuple(float(v) for v in first)]
    chord = math.hypot(X, Z)
    if L > chord and X > 0.0:                                          # sinh(u)/u = sqrt(L^2 - Z^2)/X, u = X/(2a)
        ratio, low, high = math.sqrt(L*L - Z*Z)/X, 1e-9, 50.0
        for _ in range(200):
            u = 0.5*(low + high)
            low, high = (u, high) if math.sinh(u)/u < ratio else (low, u)
        guesses.append((w*X/(2.0*u), 0.5*w*(L + Z/math.tanh(u))))
    else:                                                              # taut: the chord's stretch
        pull = EA*max(chord/L - 1.0, 1e-6)
        guesses.append((pull*X/chord, pull*Z/chord + 0.5*w*L))
    guesses += [(scale*w*L, top) for scale in (0.3, 0.05, 1.0, 3.0) for top in (1.2*w*max(Z, 1.0), 0.5*w*L, w*L)]
    for guess in guesses:
        try:
            H, V, info = C.solve_leg(float(X), float(Z), [segment], float(anchor_height), guess=guess)
        except (ZeroDivisionError, ValueError, OverflowError):
            continue
        if math.isfinite(H) and math.isfinite(V) and H > 0.0 and info["residual"] <= 1e-6*max(1.0, abs(X), abs(Z)):
            return H, V, info
    raise ValueError(f"no static catenary found for a line of {L:.2f} m over the spans ({X:.2f}, {Z:.2f}) m")


def catenary_line(anchor, fairlead, length_m, weight_N_m, EA_N, points=80, anchor_height=0.0):
    """A static elastic catenary from ``anchor`` (its lower end) to ``fairlead`` (any frame with z up): the line's
    points [points, 3] and dict(H, V, lying, residual). With ``anchor_height`` zero the anchor is on the seabed, which
    is level at its height and frictionless; with a lower end ``anchor_height`` above the seabed (a line between two
    bodies in the water) the line may hang below that end, but not down to the seabed (that case is refused)."""
    from .floating import catenary as C
    anchor, fairlead = np.asarray(anchor, dtype=float), np.asarray(fairlead, dtype=float)
    span = fairlead[:2] - anchor[:2]
    X, Z = float(np.linalg.norm(span)), float(fairlead[2] - anchor[2])
    direction = span/X
    segment = C.Segment(float(length_m), float(weight_N_m), float(EA_N))
    H, V, info = solve_line(X, Z, segment, float(anchor_height), first=(0.3*weight_N_m*length_m, weight_N_m*max(Z, 1.0)*1.2))
    w, EA, L = segment.w, segment.EA, segment.L
    if anchor_height > 0.0 and info.get("contact"):
        raise ValueError("a line that reaches the seabed below its lower end is not drawn by this function")
    lying = float(info.get("lying", 0.0)) if info.get("contact") else 0.0
    s = np.linspace(0.0, L, points)
    x, z = np.empty(points), np.empty(points)
    V_bottom = 0.0 if info.get("contact") else V - w*L                 # the vertical force where the line leaves the seabed
    for i, value in enumerate(s):
        if value <= lying:
            x[i], z[i] = value*(1.0 + H/EA), 0.0
        else:
            up = value - lying
            v = V_bottom + w*up
            x[i] = lying*(1.0 + H/EA) + H/w*(math.asinh(v/H) - math.asinh(V_bottom/H)) + H*up/EA
            z[i] = H/w*(math.sqrt(1.0 + (v/H)**2) - math.sqrt(1.0 + (V_bottom/H)**2)) + (v*v - V_bottom*V_bottom)/(2.0*EA*w)
    line = np.column_stack([anchor[0] + direction[0]*x, anchor[1] + direction[1]*x, anchor[2] + z])
    return line, dict(H=float(H), V=float(V), lying_m=lying, residual_m=float(info["residual"]),
                      end_error_m=float(np.linalg.norm(line[-1] - fairlead)), lowest_m=float(z.min()))


def mooring_lines(base_x, origin, anchors, fairleads_body, length_m, weight_N_m, EA_N, points=80):
    """The lines of a mooring (anchors in OpenFAST's frame, fairleads in the platform's axes) in the world frame."""
    origin = np.asarray(origin, dtype=float)
    lines, info = [], []
    for anchor, fairlead in zip(np.asarray(anchors, dtype=float), to_world(base_x, origin, fairleads_body)):
        line, row = catenary_line(anchor - origin, fairlead, length_m, weight_N_m, EA_N, points)
        lines.append(line)
        info.append(row)
    return lines, info


def polyline_polydata(points):
    import pyvista as pv
    points = np.asarray(points, dtype=float)
    cells = np.concatenate([[len(points)], np.arange(len(points))])
    return pv.PolyData(points, lines=cells)


def tether_points(ends_g, nodes_g=None):
    """The tether from the platform to the kite in the world frame: its two ends and the nodes between (ground frame g)."""
    ends = np.asarray(ends_g, dtype=float).reshape(2, 3)
    middle = np.zeros((0, 3)) if nodes_g is None else np.asarray(nodes_g, dtype=float).reshape(-1, 3)
    return np.vstack([ends[:1], middle, ends[1:]])*G_TO_WORLD


def kite_polydata(assembly, origin_world, rotation):
    """The lifting surfaces of ``assembly`` (body axes) at the kite's pose (``rotation``: body to world)."""
    origin_world, rotation = np.asarray(origin_world, dtype=float), np.asarray(rotation, dtype=float)
    out = []
    for wing in assembly.wings:
        le = origin_world + np.asarray(wing.leading_edge)@rotation.T
        te = origin_world + np.asarray(wing.trailing_edge)@rotation.T
        strips = np.column_stack([np.arange(len(le) - 1), np.arange(1, len(le))])
        out.append(wing_polydata(le, te, strips))
    return out


def sea_colormap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("openfawe_sea", list(SEA_COLOURS))


def wake_colormap(colouring="magnitude"):
    """The wake's colours: ``'magnitude'`` - |circulation| in blues, light (but seen on white) to dark; ``'signed'`` - the
    signed circulation in the blue and red of RdBu_r about a grey."""
    from matplotlib.colors import LinearSegmentedColormap
    if colouring not in WAKE_COLOURING:
        raise ValueError(f"the wake is coloured by one of {WAKE_COLOURING}")
    return LinearSegmentedColormap.from_list(f"openfawe_wake_{colouring}", list(WAKE_BLUES if colouring == "magnitude" else WAKE_COLOURS))


def add_sea(plotter, *, sea_level_z, seabed_z=None, sea_half_m=950.0, sea_centre=(0.0, 0.0), sea_opacity=0.62, waves=None,
            time_s=None, sea_surface=None, sea_heading_deg=0.0, origin=(0.0, 0.0, 0.0)):
    """The sea (a level square at ``sea_level_z``, or the wave surface) and, with ``seabed_z``, the seabed."""
    actors = {}
    heading = float(sea_heading_deg if waves is None else waves.direction_deg)
    if waves is None and sea_surface is None:
        actors["sea"] = plotter.add_mesh(square_polydata(float(sea_level_z), sea_centre, sea_half_m, heading), color=SEA_COLOUR,
                                         opacity=sea_opacity, ambient=0.5, diffuse=0.6, specular=0.4, specular_power=30)
    else:
        surface = sea_surface if sea_surface is not None else wave_surface_polydata(waves, float(time_s), origin, sea_centre,
                                                                                    sea_half_m)
        limit = max(float(np.abs(surface.point_data["elevation_m"]).max()), 1e-9)
        actors["sea"] = plotter.add_mesh(surface, scalars="elevation_m", cmap=sea_colormap(), clim=[-limit, limit],
                                         opacity=sea_opacity, smooth_shading=True, ambient=0.35, diffuse=0.7, specular=0.5,
                                         specular_power=25, show_scalar_bar=False)
    if seabed_z is not None:
        actors["seabed"] = plotter.add_mesh(square_polydata(float(seabed_z), sea_centre, sea_half_m, heading), color=SEABED_COLOUR,
                                            ambient=0.55, diffuse=0.6)
    return actors


def add_unit(plotter, *, base_x, origin, deck_m, kite=None, wake=None, rings=None, tether=None, wake_width=1.6, wake_limit=None,
             azimuth_rad=0.0, station_dims=None, ring_width=1.0, wake_colouring="magnitude", ring_opacity=0.55, name=""):
    """One unit's actors: the spar and the station at the pose ``base_x`` (``to_world`` with ``origin``), and - already
    in the scene's frame - the kite's surfaces, the wake, the rotor rings and the tether. ``name`` prefixes the keys."""
    actors = {}
    actors[f"{name}spar"] = plotter.add_mesh(spar_polydata(base_x, origin), color=SPAR_COLOUR, smooth_shading=True, specular=0.25,
                                             ambient=0.35, diffuse=0.75)
    for part_name, part, key in station_polydata(base_x, origin, deck_m, azimuth_rad, station_dims):
        actors[f"{name}station-{part_name}"] = plotter.add_mesh(part, color=STATION_COLOURS[key], ambient=0.4, diffuse=0.7,
                                                                specular=0.2)
    if tether is not None:
        actors[f"{name}tether"] = plotter.add_mesh(polyline_polydata(tether), color=TETHER_COLOUR, line_width=2.2,
                                                   render_lines_as_tubes=True)
    for index, part in enumerate(kite or []):
        actors[f"{name}kite-{index}"] = plotter.add_mesh(part, color=KITE_COLOUR, specular=0.15, ambient=0.35, diffuse=0.7,
                                                         show_edges=False)
    if wake is not None:
        poly = wake_polydata(*wake)
        values = poly.cell_data["abs_circulation_m2_s"]
        limit = float(np.percentile(values, 95)) if wake_limit is None else float(wake_limit)
        limit = max(limit, 1e-12)
        signed = wake_colouring == "signed"
        actors[f"{name}wake"] = plotter.add_mesh(poly, scalars="circulation_m2_s" if signed else "abs_circulation_m2_s",
                                                 cmap=wake_colormap(wake_colouring), clim=[-limit if signed else 0.0, limit],
                                                 render_lines_as_tubes=True, line_width=wake_width, lighting=True, ambient=0.45,
                                                 show_scalar_bar=False)
    if rings is not None:
        actors[f"{name}rings"] = plotter.add_mesh(wake_polydata(*rings), color=RING_COLOUR, opacity=ring_opacity,
                                                  line_width=ring_width, render_lines_as_tubes=False, show_scalar_bar=False,
                                                  lighting=False)
    return actors


def add_lines(plotter, lines, name="mooring", width=2.5):
    """Mooring lines (a list of point arrays) as tubes; the actors by ``name``-1, ..."""
    return {f"{name}-{index + 1}": plotter.add_mesh(polyline_polydata(line), color=MOORING_COLOUR, line_width=width,
                                                    render_lines_as_tubes=True) for index, line in enumerate(lines or [])}


def scene(plotter, *, base_x, origin, deck_m, ground_z_m, kite=None, wake=None, rings=None, tether=None, mooring=None,
          seabed_z=None, sea_half_m=950.0, sea_centre=(0.0, 0.0), wake_width=1.6, wake_limit=None, sea_opacity=0.62,
          waves=None, time_s=None, sea_surface=None, sea_heading_deg=0.0, azimuth_rad=0.0, station_dims=None, ring_width=1.0,
          wake_colouring="magnitude", ring_opacity=0.55):
    """One unit's scene in its own world frame; ``kite``: PolyData list (the lifting surfaces; a caller that draws the
    whole airframe itself leaves it out), ``wake`` / ``rings``: (nodes, edges, gamma), ``tether``: points, ``mooring``:
    list of lines, ``waves``: a ``WaveField`` drawn at ``time_s``, or ``sea_surface``: its ``wave_surface_polydata``
    made before (without either the sea is a level square at the mean sea level, turned to ``sea_heading_deg`` as the
    seabed is). Returns the actors by name."""
    plotter.set_background(BACKGROUND)
    actors = add_unit(plotter, base_x=base_x, origin=origin, deck_m=deck_m, kite=kite, wake=wake, rings=rings, tether=tether,
                      wake_width=wake_width, wake_limit=wake_limit, azimuth_rad=azimuth_rad, station_dims=station_dims,
                      ring_width=ring_width, wake_colouring=wake_colouring, ring_opacity=ring_opacity)
    actors.update(add_sea(plotter, sea_level_z=-float(ground_z_m), seabed_z=seabed_z, sea_half_m=sea_half_m, sea_centre=sea_centre,
                          sea_opacity=sea_opacity, waves=waves, time_s=time_s, sea_surface=sea_surface,
                          sea_heading_deg=sea_heading_deg, origin=origin))
    actors.update(add_lines(plotter, mooring))
    return actors


def farm_scene(plotter, *, units, lines=None, seabed_z=None, sea_half_m=1150.0, sea_centre=(0.0, 0.0), sea_opacity=0.62, waves=None,
               time_s=None, sea_surface=None, sea_heading_deg=0.0, wake_width=1.2, wake_colouring="magnitude", wake_limit=None,
               clumps=(), line_width=2.5):
    """Several units in the farm's frame (OpenFAST's global frame: z = 0 at the mean sea level). ``units``: a list of
    dicts with ``base_x``, ``offset`` (the unit's station), ``deck_m``, and - already in the farm's frame - ``wake``,
    ``rings``, ``tether``, optionally ``azimuth_rad``. ``lines``: the mooring's lines in the farm's frame; ``clumps``:
    (centre, volume in m^3) of the clump weights on them, each drawn as a sphere of that volume."""
    plotter.set_background(BACKGROUND)
    actors = add_sea(plotter, sea_level_z=0.0, seabed_z=seabed_z, sea_half_m=sea_half_m, sea_centre=sea_centre, sea_opacity=sea_opacity,
                     waves=waves, time_s=time_s, sea_surface=sea_surface, sea_heading_deg=sea_heading_deg)
    for number, unit in enumerate(units, start=1):
        actors.update(add_unit(plotter, base_x=unit["base_x"], origin=farm_origin(unit["offset"]), deck_m=unit["deck_m"],
                               wake=unit.get("wake"), rings=unit.get("rings"), tether=unit.get("tether"), wake_width=wake_width,
                               wake_limit=wake_limit, azimuth_rad=unit.get("azimuth_rad", 0.0), wake_colouring=wake_colouring,
                               name=f"unit{number}-"))
    actors.update(add_lines(plotter, lines, width=line_width))
    import pyvista as pv
    for index, (centre, volume) in enumerate(clumps, start=1):
        radius = (3.0*float(volume)/(4.0*math.pi))**(1.0/3.0)
        actors[f"clump-{index}"] = plotter.add_mesh(pv.Sphere(radius=radius, center=tuple(float(v) for v in centre)),
                                                    color=STATION_COLOURS["drum"], ambient=0.4, diffuse=0.7)
    return actors


def farm_origin(offset):
    """The ``origin`` that makes ``to_world`` give a unit's points in the farm's frame: the unit's own OpenFAST frame
    has its station at zero, so the station ``offset`` is added (``to_world`` subtracts its ``origin``)."""
    return -np.asarray(offset, dtype=float)


def unit_to_farm(points_world, origin, offset):
    """A unit's own world frame (origin at its deck point at the start) to the farm's frame."""
    return np.asarray(points_world, dtype=float) + np.asarray(origin, dtype=float) + np.asarray(offset, dtype=float)


def clump_equilibrium(end_a, end_b, length_a, length_b, weight_N_m, EA_N, net_weight_N, depth_m, start=None, tol=1e-9):
    """Where a clump hangs between two line ends (static, no current): the point in the vertical plane through the two
    ends at which the two catenaries pull it with equal horizontal forces and carry its net weight between them.
    Returns the point and dict(H_a, H_b, V_bottom_a, V_bottom_b, residual_N, iterations). A display helper - the
    computation's clump is MoorDyn's."""
    from .floating import catenary as C
    if not net_weight_N > 0.0:
        raise ValueError("a clump that does not sink does not hang between its lines")
    end_a, end_b = np.asarray(end_a, dtype=float), np.asarray(end_b, dtype=float)
    across = end_b[:2] - end_a[:2]
    span = float(np.linalg.norm(across))
    along = across/span

    def pulls(u, z):
        point = np.array([end_a[0] + along[0]*u, end_a[1] + along[1]*u, z])
        out = []
        for end, length, reach in ((end_a, length_a, u), (end_b, length_b, span - u)):
            segment = C.Segment(float(length), float(weight_N_m), float(EA_N))
            H, V, info = solve_line(float(reach), float(end[2] - z), segment, float(z + depth_m),
                                    first=(0.5*net_weight_N, 0.5*net_weight_N + weight_N_m*length))
            if info.get("contact"):
                raise ValueError("the clump's lines reach the seabed: not a hanging clump")
            out.append((H, V - weight_N_m*length))
        return point, out

    def residual(u, z):
        _, ((H_a, V_a), (H_b, V_b)) = pulls(u, z)
        return np.array([H_a - H_b, V_a + V_b - net_weight_N])

    drop = math.sqrt(max((0.5*(length_a + length_b))**2 - (0.5*span)**2, 1.0))
    u, z = (0.5*span, 0.5*(end_a[2] + end_b[2]) - 0.9*drop) if start is None else (float(start[0]), float(start[1]))
    for iteration in range(60):
        r = residual(u, z)
        if float(np.max(np.abs(r))) <= tol*max(net_weight_N, 1.0):
            break
        h = 1e-4
        J = np.column_stack([(residual(u + h, z) - residual(u - h, z))/(2.0*h), (residual(u, z + h) - residual(u, z - h))/(2.0*h)])
        step = np.linalg.solve(J, -r)
        scale = min(1.0, 5.0/max(float(np.max(np.abs(step))), 1e-12))       # no more than 5 m a step
        u, z = u + scale*step[0], z + scale*step[1]
    point, ((H_a, V_a), (H_b, V_b)) = pulls(u, z)
    return point, dict(H_a=float(H_a), H_b=float(H_b), V_bottom_a=float(V_a), V_bottom_b=float(V_b),
                       residual_N=float(np.max(np.abs(residual(u, z)))), iterations=iteration)


def farm_mooring_lines(farm, platforms, points=80, clumps="equilibrium", rho=1025.0, g=9.81):
    """The lines of a farm's MoorDyn input (``farm``: dict(points, lines, depth_m, and the line type's diameter_m,
    mass_kg_m, EA_N); a point: dict(kind 'fixed' | 'unit' | 'free', unit, xyz, mass_kg, volume_m3)) in the farm's
    frame; ``platforms``: {unit number: (base_x, station offset)}. A 'unit' point follows its platform's pose. A 'free'
    point heavier than the water it displaces, between exactly two lines (a clump on a shared line), is put where it
    hangs in static equilibrium between those lines' other ends (``clump_equilibrium``; the file's own position is
    only MoorDyn's start), or with ``clumps='file'`` left where the file has it; any other free point stays where the
    file has it. Returns the lines, a row a line (the catenary's forces, its ends' errors, its lowest point above the
    seabed, its strain at the upper end) and the placed points {id: dict(point, file_point, ...)}. The lines' weight
    in water and the clump's are of the density ``rho`` and the gravity ``g`` (``submerged_weight``'s)."""
    from .floating.catenary import submerged_weight
    weight = submerged_weight(farm["mass_kg_m"], farm["diameter_m"], rho, g)
    placed = {}

    def place(number):
        point = farm["points"][number]
        if point["kind"] == "unit":
            base_x, offset = platforms[point["unit"]]
            return to_world(base_x, farm_origin(offset), [point["xyz"]])[0]
        if number in placed:
            return placed[number]["point"]
        return np.asarray(point["xyz"], dtype=float)

    for number, point in farm["points"].items():
        joined = [line for line in farm["lines"] if number in (line["a"], line["b"])]
        net = (point.get("mass_kg", 0.0) - rho*point.get("volume_m3", 0.0))*g
        if (clumps == "equilibrium" and point["kind"] == "free" and net > 0.0 and len(joined) == 2
                and all(farm["points"][line["b"] if line["a"] == number else line["a"]]["kind"] != "free" for line in joined)):
            ends = [place(line["b"] if line["a"] == number else line["a"]) for line in joined]
            where, row = clump_equilibrium(ends[0], ends[1], joined[0]["length_m"], joined[1]["length_m"], weight, farm["EA_N"], net,
                                           farm["depth_m"])
            placed[number] = dict(point=where, file_point=[float(v) for v in point["xyz"]], net_weight_N=float(net),
                                  lines=[line["id"] for line in joined], **row)

    lines, rows = [], []
    for line in farm["lines"]:
        a, b = place(line["a"]), place(line["b"])
        low, high = (a, b) if a[2] <= b[2] else (b, a)
        height = float(low[2] + farm["depth_m"])                       # the lower end above the seabed
        curve, row = catenary_line(low, high, line["length_m"], weight, farm["EA_N"], points, anchor_height=max(height, 0.0)
                                   if height > 1e-6 else 0.0)
        lines.append(curve)
        rows.append(dict(row, line=line["id"], between=[line["a"], line["b"]],
                         kinds=[farm["points"][line["a"]]["kind"], farm["points"][line["b"]]["kind"]],
                         top_strain=float(math.hypot(row["H"], row["V"])/farm["EA_N"]),
                         low_end_error_m=float(np.linalg.norm(curve[0] - low)), lowest_above_the_seabed_m=float(curve[:, 2].min()
                                                                                                             + farm["depth_m"])))
    return lines, rows, {number: dict(row, point=[float(v) for v in row["point"]]) for number, row in placed.items()}


def direction(elevation_deg, azimuth_deg):
    """The unit vector at an azimuth about z from +x and an elevation above the horizontal (negative: from below)."""
    e, a = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
    return np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])


def look(plotter, target, distance_m, elevation_deg, azimuth_deg, zoom=1.0):
    """Camera at ``distance_m`` from ``target``, seen from ``direction(elevation, azimuth)``."""
    target = np.asarray(target, dtype=float)
    plotter.camera_position = [target + distance_m*direction(elevation_deg, azimuth_deg), target, (0.0, 0.0, 1.0)]
    plotter.camera.zoom(zoom)
