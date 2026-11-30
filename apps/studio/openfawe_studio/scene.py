"""The 3D scene (PyVista/VTK): the airframe at its pose, the wake filaments coloured by circulation, the rotor rings,
the wind and force arrows, the ground, the ground station and the tether. Style after the owner's reference video
(OF-0007 animate_loop.py): white background, wake in blue, fuselage grey, wind green, force red.

Drawn only (not in the aerodynamics of a studio run): the fuselage, the nacelles, the bridle, the tether (a straight
line from the bridle knot to the ground station: the runs have prescribed motion and no line) and the ground station
(winch drum and platform, schematic). On the M600 the eight rotors are the generators: their power is in the records
when the rotors are on.

OF-0018 addendum 2: a floating run (``set_floating`` with its ``floating.json``) draws, at each frame's ``base_x``, the
spar and the ground station on it (``floating_render.add_unit``, the paper figures' functions), the mooring lines as
static elastic catenaries between the anchors and the fairleads the platform carries (``floating_render.mooring_lines``;
the records hold no line nodes), the sea - level, or the run's own wave field at the frame's time - and the seabed. A
fixed base keeps the land drawing."""
import json
from pathlib import Path

import numpy as np

from . import resources
from .runstore import surface_quads, wake_lines

COLOURS = dict(surface="#2b3a4a", fuselage="#b8bfc9", disc="#8f9aa8", nacelle="#5d6673", ring="#e07b2a",
               wind="#2a9d8f", force="#d1495b", wake="#1f5f9e", tether="#2b2f36", station="#6b7785", ground="#eef1f4")
ELEVATION_DEG = 30.0      # the schematic tether's elevation: the ground station sits upwind at height / tan(30 deg)
FLOATING_SEA_HALF_M = 400.0     # half the side of the drawn sea and seabed (the paper figures: 950 m)


def ground_point(spec):
    """Schematic ground station: upwind of the aircraft (fixed) or of the loop centre (circle), on the ground."""
    return np.array([-float(spec.height_m)/np.tan(np.radians(ELEVATION_DEG)), 0.0, 0.0])
MODES = {"blue": "Wake in blue (|Gamma|)", "signed": "Circulation, signed", "uniform": "Uniform"}


def _lines(points, edges):
    import pyvista as pv
    lines = np.column_stack([np.full(len(edges), 2), edges]).ravel() if len(edges) else np.zeros(0, dtype=np.int64)
    return pv.PolyData(np.asarray(points, dtype=float), lines=lines)


def _matrix(rotation, position):
    import vtk
    m = vtk.vtkMatrix4x4()
    for i in range(3):
        for j in range(3):
            m.SetElement(i, j, float(rotation[i, j]))
        m.SetElement(i, 3, float(position[i]))
    return m


def floating_parts(floating, waves, frame):
    """OF-0018 addendum 2: the platform, station, mooring and (with ``waves``) sea surface of one frame of a floating run
    (``floating``: its floating.json with a platform): {name: (PolyData, colour key)} - what the scene draws and the
    ParaView export writes (FR-3, FR-4 compare it with ``floating_render``)."""
    from openfawe import floating_render as FR
    from openfawe.floating.catenary import submerged_weight
    base_x, origin = np.asarray(frame["base_x"], float), np.asarray(floating["origin_openfast_m"], float)
    parts = dict(spar=(FR.spar_polydata(base_x, origin), "spar"))
    for name, part, key in FR.station_polydata(base_x, origin, floating["deck_m"], float(frame.get("platform_azi") or 0.0)):
        parts[f"station-{name}"] = (part, key)
    moor = floating.get("mooring")                     # OF-0018 addendum 4: an array unit has none (the farm's lines)
    if moor:
        lines, _ = FR.mooring_lines(base_x, origin, moor["anchors"], moor["fairleads"], moor["length_m"],
                                    submerged_weight(moor["mass_kg_m"], moor["diameter_m"]), moor["EA_N"])
        for index, line in enumerate(lines):
            parts[f"mooring-{index + 1}"] = (FR.polyline_polydata(line), "mooring")
    if waves is not None:
        parts["sea"] = (FR.wave_surface_polydata(waves, float(frame["time_s"]), origin, (0.0, 0.0), FLOATING_SEA_HALF_M,
                                                 along_m=4.0, across_m=50.0), "sea")
    return parts


class Scene:
    """Draws frames into a pyvista plotter (QtInteractor in the window, an off-screen Plotter for videos)."""

    def __init__(self, plotter, *, rotors=False, fuselage=True, ground=None, station=True):
        self.p = plotter
        self.station = station
        self.ground = None if ground is None else np.asarray(ground, float)
        self.tether_actor = None
        self.mode = "blue"
        self.show_wake = self.show_rings = self.show_arrows = True
        self.colour_surfaces = False
        self.follow = True
        self.body_actors = []
        self.wake_actor = self.ring_actor = self.surface_actor = None
        self.arrows = []
        self.limit = None
        self.p.set_background("white")
        self._airframe(rotors, fuselage)
        self._ground()
        self.station_drawn = False
        self.floating = None                          # OF-0018 addendum 2: set_floating
        self.floating_actors, self.sea_actors, self.waves = {}, {}, None
        self.text = self.p.add_text("", position="upper_left", font_size=9, color="#333333")
        self.note = self.p.add_text("drawn only: fuselage, nacelles, bridle, tether, ground station",
                                    position="lower_right", font_size=7, color="#888888")
        self.p.enable_anti_aliasing("ssaa") if hasattr(self.p, "enable_anti_aliasing") else None
        self.first = True

    def _airframe(self, rotors, fuselage):
        import pyvista as pv
        if fuselage:
            try:
                with np.load(resources.path(resources.FUSELAGE)) as data:
                    nodes, quads = np.asarray(data["nodes"], float), np.asarray(data["quads"], np.int64)
                mesh = pv.PolyData(nodes, faces=np.column_stack([np.full(len(quads), 4), quads]).ravel())
                self.body_actors.append(self.p.add_mesh(mesh, color=COLOURS["fuselage"], smooth_shading=True,
                                                        ambient=0.35, diffuse=0.7, specular=0.15))
            except FileNotFoundError:
                pass
        if rotors:
            data = json.loads(resources.path(resources.ROTOR_SET).read_text(encoding="utf-8"))
            radius = 0.5*float(data["diameter_m"])
            for disc in data["rotors"]:
                centre, axis = np.asarray(disc["centre_m"], float), np.asarray(disc["axis"], float)
                self.body_actors.append(self.p.add_mesh(pv.Disc(center=centre, inner=0.12, outer=radius, normal=axis,
                                                                c_res=48), color=COLOURS["disc"], opacity=0.35,
                                                        lighting=False))
                self.body_actors.append(self.p.add_mesh(pv.Cylinder(center=centre-0.45*axis, direction=axis, radius=0.16,
                                                                    height=1.0), color=COLOURS["nacelle"]))

    def _ground(self):
        import pyvista as pv
        bridle = json.loads(resources.path(resources.RIGID_BODY).read_text(encoding="utf-8"))["bridle"]
        self.bridle = (np.asarray(bridle["attachments_m"]["port"], float), np.asarray(bridle["attachments_m"]["starboard"], float),
                       np.asarray(bridle["pivot_m"], float), float(bridle["radius_m"]))


    def set_floating(self, data, folder=None):
        """The platform of a floating run (its ``floating.json``; ``folder``: the run folder, for its ``wave-field.npz``).
        A fixed base has no platform state in it and keeps the land drawing."""
        self.floating = dict(data) if data and "origin_openfast_m" in data else None
        if self.floating is None:
            return
        self.station = False                          # the station is drawn on the spar
        wave_file = None if folder is None else Path(folder)/"wave-field.npz"
        if wave_file is not None and wave_file.exists():
            from openfawe.floating.wave_field import WaveField
            self.waves = WaveField.load(wave_file)
        from openfawe import floating_render as FR
        if self.waves is None:                        # a level sea: drawn once, with the seabed
            self.sea_actors = FR.add_sea(self.p, sea_level_z=self.floating["sea_level_z_m"],
                                         seabed_z=self.floating.get("seabed_z_m"), sea_half_m=FLOATING_SEA_HALF_M)
        elif self.floating.get("seabed_z_m") is not None:
            self.sea_actors = dict(seabed=self.p.add_mesh(FR.square_polydata(float(self.floating["seabed_z_m"]), (0.0, 0.0),
                                                                             FLOATING_SEA_HALF_M, self.waves.direction_deg),
                                                          color=FR.SEABED_COLOUR, ambient=0.55, diffuse=0.6))

    def platform_parts(self, frame):
        """``floating_parts`` of this scene's run (what ``_platform`` draws)."""
        return floating_parts(self.floating, self.waves, frame)

    def _platform(self, frame):
        from openfawe import floating_render as FR
        for actor in self.floating_actors.values():
            self.p.remove_actor(actor, render=False)
        actors = {}
        for name, (part, key) in self.platform_parts(frame).items():
            if key == "spar":
                actors[name] = self.p.add_mesh(part, color=FR.SPAR_COLOUR, smooth_shading=True, specular=0.25, ambient=0.35,
                                               diffuse=0.75, render=False)
            elif key == "mooring":
                actors[name] = self.p.add_mesh(part, color=FR.MOORING_COLOUR, line_width=2.5, render_lines_as_tubes=True,
                                               render=False)
            elif key == "sea":
                limit = max(float(np.abs(part.point_data["elevation_m"]).max()), 1e-9)
                actors[name] = self.p.add_mesh(part, scalars="elevation_m", cmap=FR.sea_colormap(), clim=[-limit, limit],
                                               opacity=0.62, smooth_shading=True, show_scalar_bar=False, render=False)
            else:
                actors[name] = self.p.add_mesh(part, color=FR.STATION_COLOURS[key], ambient=0.4, diffuse=0.7, specular=0.2,
                                               render=False)
        self.floating_actors = actors

    def _station(self):
        import pyvista as pv
        if self.ground is None or self.station_drawn or not self.station:
            return
        self.station_drawn = True
        g = self.ground
        plane = pv.Plane(center=(g[0]+250.0, g[1], g[2]-0.05), direction=(0, 0, 1), i_size=900.0, j_size=600.0,
                         i_resolution=36, j_resolution=24)
        self.p.add_mesh(plane, color=COLOURS["ground"], show_edges=True, edge_color="#d5dbe1", lighting=False)
        self.p.add_mesh(pv.Cylinder(center=g+[0, 0, 1.5], direction=(0, 0, 1), radius=6.0, height=3.0),
                        color=COLOURS["station"], smooth_shading=True)                       # platform
        self.p.add_mesh(pv.Cylinder(center=g+[0, 0, 4.5], direction=(0, 1, 0), radius=1.8, height=6.0),
                        color="#4a5260", smooth_shading=True)                                # winch drum
        self.p.add_mesh(pv.Cylinder(center=g+[2.5, 0, 8.0], direction=(0, 0, 1), radius=0.4, height=10.0),
                        color="#4a5260", smooth_shading=True)                                # perch/levelwind mast
        self.p.add_point_labels([g+[0, 0, 16.0]], ["ground station (schematic)"], font_size=10, text_color="#555555",
                                shape_opacity=0.0, show_points=False, always_visible=True)

    def _tether(self, rotation, position, line=None):
        import pyvista as pv
        port, starboard, pivot, radius = self.bridle
        place = lambda pts: np.asarray(pts, float)@rotation.T+position   # noqa: E731
        if line is not None and len(line) > 1:              # the computed lumped-mass line: nodes from the ground point
            if self.tether_actor is not None:
                for actor in self.tether_actor:
                    self.p.remove_actor(actor, render=False)
            knot = np.asarray(line[-1], float)
            self.tether_actor = [self.p.add_mesh(pv.lines_from_points(np.asarray(line, float)), color=COLOURS["tether"],
                                                 line_width=2.5, render=False),
                                 self.p.add_mesh(pv.lines_from_points(np.vstack([place([port]), knot, place([starboard])])),
                                                 color=COLOURS["tether"], line_width=1.5, render=False)]
            return
        if self.ground is not None:
            direction = rotation.T@(self.ground-place([pivot])[0])
            direction /= np.linalg.norm(direction)
        else:
            direction = np.array([0., 0., -1.])
        knot = pivot+radius*direction
        points = [place([port, knot, starboard])]
        if self.ground is not None:
            points.append(np.vstack([place([knot]), self.ground[None]]))
        if self.tether_actor is not None:
            for actor in self.tether_actor:
                self.p.remove_actor(actor, render=False)
        self.tether_actor = [self.p.add_mesh(pv.lines_from_points(pts), color=COLOURS["tether"], line_width=2.0,
                                             render=False) for pts in points]

    def _colours(self, gamma):
        if self.mode == "uniform" or len(gamma) == 0:
            return None, None, None
        if self.limit is None:
            scale = float(np.percentile(np.abs(gamma), 98)) or 1.0
        else:
            scale = float(self.limit)
        if self.mode == "signed":
            return gamma, "RdBu_r", (-scale, scale)
        return np.abs(gamma), "Blues", (0.0, scale)

    def draw(self, frame, *, label=""):
        import pyvista as pv
        p = self.p
        rotation, position = frame["rotation"], frame["position"]
        for actor in self.body_actors:
            actor.SetUserMatrix(_matrix(rotation, position))
        if self.floating is not None and frame.get("base_x") is not None:    # OF-0018 addendum 2
            self._platform(frame)
        for actor in (self.wake_actor, self.ring_actor, self.surface_actor, *self.arrows):
            if actor is not None:
                p.remove_actor(actor, render=False)
        self.arrows = []
        points, quads = surface_quads(frame)
        surface = pv.PolyData(points, faces=np.column_stack([np.full(len(quads), 4), quads]).ravel())
        if self.colour_surfaces:
            surface.cell_data["bound Gamma [m2/s]"] = frame["bound_gamma"]
            self.surface_actor = p.add_mesh(surface, scalars="bound Gamma [m2/s]", cmap="viridis", show_edges=True,
                                            edge_color="#222222", render=False, show_scalar_bar=False)
        else:
            self.surface_actor = p.add_mesh(surface, color=COLOURS["surface"], show_edges=True, edge_color="#11181f",
                                            smooth_shading=False, render=False)
        edges, gamma, ring = wake_lines(frame)
        self.wake_actor = self.ring_actor = None
        if self.show_wake and np.any(~ring):
            mesh = _lines(frame["nodes"], edges[~ring])
            values, cmap, clim = self._colours(gamma[~ring])
            if values is None:
                self.wake_actor = p.add_mesh(mesh, color=COLOURS["wake"], line_width=2.0, render_lines_as_tubes=True,
                                             render=False)
            else:
                mesh.cell_data["Gamma [m2/s]"] = values
                self.wake_actor = p.add_mesh(mesh, scalars="Gamma [m2/s]", cmap=cmap, clim=clim, line_width=2.0,
                                             render_lines_as_tubes=True, render=False, scalar_bar_args=dict(title="Gamma [m2/s]", color="#333333",
                                                                                vertical=True, height=0.5,
                                                                                position_x=0.86, position_y=0.25, title_font_size=12, label_font_size=11))
        if self.show_rings and np.any(ring):
            self.ring_actor = p.add_mesh(_lines(frame["nodes"], edges[ring]), color=COLOURS["ring"], line_width=1.5,
                                         render_lines_as_tubes=True, opacity=0.8, render=False)
        ground = frame.get("ground")
        if ground is not None and np.all(np.isfinite(ground)):
            self.ground = np.asarray(ground, float)
        self._station()
        line = frame.get("line")
        computed = line is not None and len(line) > 1
        self._tether(rotation, position, line if computed else None)
        self.note.SetText(1, "drawn only: fuselage, nacelles, ground station (tether computed)" if computed else
                          "drawn only: fuselage, nacelles, bridle, tether, ground station")
        extent = [frame["nodes"], position[None]] + ([self.ground[None]] if self.ground is not None else [])
        extent = np.vstack(extent)
        self.extent = (extent.min(axis=0), extent.max(axis=0))
        if self.show_arrows:
            span = float(np.ptp(frame["leading_edge"][:, 1])) or 25.0
            force = np.asarray(frame["force"], float)
            if np.linalg.norm(force) > 0:
                self.arrows.append(p.add_mesh(pv.Arrow(start=position, direction=force/np.linalg.norm(force),
                                                       scale=0.25*span, tip_radius=0.06, shaft_radius=0.02),
                                              color=COLOURS["force"], render=False))
            wind = np.asarray(frame.get("wind", (1.0, 0.0, 0.0)), float).reshape(3)       # ST-07: the run's wind direction
            direction = wind/np.linalg.norm(wind) if np.linalg.norm(wind) > 0 else np.array([1.0, 0.0, 0.0])
            upstream = position-0.6*span*direction
            self.arrows.append(p.add_mesh(pv.Arrow(start=upstream-0.3*span*direction, direction=tuple(direction),
                                                   scale=0.25*span, tip_radius=0.06, shaft_radius=0.02),
                                          color=COLOURS["wind"], render=False))
        self.text.SetText(2, f"{label}t = {frame['time_s']:.2f} s   step {frame['step']}")
        if self.first:
            self.view("iso", position)
            self.first = False
        elif self.follow:
            camera = p.camera
            focal = np.asarray(camera.focal_point)
            shift = position-focal
            camera.focal_point = tuple(position)
            camera.position = tuple(np.asarray(camera.position)+shift)
        p.render()

    def view(self, name, centre=None):
        p = self.p
        centre = np.asarray(p.camera.focal_point if centre is None else centre, float)
        distance = 70.0
        if name == "far" and getattr(self, "extent", None) is not None:   # wake, aircraft, tether and ground station
            low, high = self.extent
            d = np.array([-1.0, -1.2, 0.8])/np.linalg.norm([-1.0, -1.2, 0.8])
            p.camera.focal_point = tuple(0.5*(low+high))
            p.camera.position = tuple(0.5*(low+high)+1000.0*d)
            p.camera.up = (0.0, 0.0, 1.0)
            pad = 0.08*(high-low)+5.0
            p.renderer.ResetCamera(*np.ravel(np.column_stack([low-pad, high+pad])))
            p.render()
            return
        if name == "near":                       # the filaments next to the surfaces
            distance = 18.0
            name = "iso"
        directions = dict(iso=(-1.0, -1.2, 0.8), top=(0.0, 0.0, 1.0), side=(0.0, -1.0, 0.0), front=(-1.0, 0.0, 0.0),
                          rear=(1.0, 0.0, 0.3))
        d = np.asarray(directions[name], float)
        d /= np.linalg.norm(d)
        p.camera.focal_point = tuple(centre)
        p.camera.position = tuple(centre+distance*d)
        p.camera.up = (0.0, 1.0, 0.0) if name == "top" else (0.0, 0.0, 1.0)
        p.render()


def array_parts(run, frame, *, farm_lines=True):
    """OF-0018 addendum 4: the whole field of one frame of an array run (``runstore.ArrayRun``; ``frame``: its
    ``frame(step)``), in the farm's frame (OpenFAST's axes, z up, the mean sea level at z = 0): {name: (PolyData, colour
    key)} - each unit's kite surfaces, tether, spar and station, and the farm's mooring lines (``floating_render
    .farm_mooring_lines``, the clumps where they hang). What ``ArrayScene`` draws and ``export_array_paraview`` writes."""
    import pyvista as pv
    from openfawe import floating_render as FR
    parts, platforms = {}, {}
    for n, f in sorted(frame["units"].items(), key=lambda item: int(item[0])):
        fl = run.floating[n]
        origin, offset = np.asarray(fl["origin_openfast_m"], float), np.asarray(run.array["offsets_m"][n], float)
        to_farm = lambda points: FR.unit_to_farm(np.atleast_2d(np.asarray(points, float)), origin, offset)  # noqa: E731
        points, quads = surface_quads(f)
        parts[f"surfaces-{n}"] = (pv.PolyData(to_farm(points), faces=np.column_stack([np.full(len(quads), 4), quads]).ravel()),
                                  "surface")
        line = np.asarray(f.get("line", np.zeros((0, 3))), float)
        ground = np.asarray(f.get("ground", np.full(3, np.nan)), float)
        if len(line) < 2 and np.all(np.isfinite(ground)):
            line = np.vstack([ground[None], np.asarray(f["position"], float)[None]])
        if len(line) >= 2:
            parts[f"tether-{n}"] = (FR.polyline_polydata(to_farm(line)), "tether")
        in_farm = dict(fl, origin_openfast_m=[float(v) for v in FR.farm_origin(offset)], mooring=None)
        for name, (part, key) in floating_parts(in_farm, None, f).items():
            parts[f"{name}-{n}"] = (part, key)
        platforms[int(n)] = (np.asarray(f["base_x"], float), offset)
    if farm_lines and len(platforms) == len(run.array["units"]):
        lines, _, _ = FR.farm_mooring_lines(run.layout, platforms)
        for index, line in enumerate(lines):
            parts[f"mooring-{index + 1}"] = (FR.polyline_polydata(line), "mooring")
    return parts


class ArrayScene:
    """OF-0018 addendum 4: the whole field of an array run - every unit's airframe at its pose in the farm's frame, its
    surfaces, tether, spar and station, and the farm's mooring lines (``array_parts``); a level sea and the seabed."""

    def __init__(self, plotter, run, *, rotors=True, fuselage=True):
        from openfawe import floating_render as FR
        self.p, self.run = plotter, run
        self.p.set_background("white")
        self.mode = "blue"
        self.show_wake = self.show_rings = self.show_arrows = True
        self.colour_surfaces = False
        self.follow = False
        self.dynamic, self.body = {}, {}
        for n in run.floating:
            self.body[n] = self._airframe(rotors, fuselage)
        offsets = np.array([run.array["offsets_m"][n] for n in run.array["units"]], float)
        centre = offsets[:, :2].mean(axis=0)
        half = float(np.abs(offsets[:, :2] - centre).max()) + 1150.0
        depth = float(run.array["farm"]["depth_m"])
        self.sea_actors = FR.add_sea(self.p, sea_level_z=0.0, seabed_z=-depth, sea_half_m=half, sea_centre=tuple(centre))
        self.centre = np.array([centre[0], centre[1], 0.0])
        self.text = self.p.add_text("", position="upper_left", font_size=9, color="#333333")
        self.p.add_text("drawn only: fuselage, nacelles, ground station; the farm's clumps placed where they hang",
                        position="lower_right", font_size=7, color="#888888")
        self.first = True

    def _airframe(self, rotors, fuselage):
        import pyvista as pv
        actors = []
        if fuselage:
            try:
                with np.load(resources.path(resources.FUSELAGE)) as data:
                    nodes, quads = np.asarray(data["nodes"], float), np.asarray(data["quads"], np.int64)
                mesh = pv.PolyData(nodes, faces=np.column_stack([np.full(len(quads), 4), quads]).ravel())
                actors.append(self.p.add_mesh(mesh, color=COLOURS["fuselage"], smooth_shading=True, ambient=0.35,
                                              diffuse=0.7, specular=0.15))
            except FileNotFoundError:
                pass
        if rotors:
            data = json.loads(resources.path(resources.ROTOR_SET).read_text(encoding="utf-8"))
            radius = 0.5*float(data["diameter_m"])
            for disc in data["rotors"]:
                centre, axis = np.asarray(disc["centre_m"], float), np.asarray(disc["axis"], float)
                actors.append(self.p.add_mesh(pv.Disc(center=centre, inner=0.12, outer=radius, normal=axis, c_res=48),
                                              color=COLOURS["disc"], opacity=0.35, lighting=False))
        return actors

    def parts(self, frame):
        return array_parts(self.run, frame)

    def draw(self, frame, *, label=""):
        from openfawe import floating_render as FR
        for actor in self.dynamic.values():
            self.p.remove_actor(actor, render=False)
        actors = {}
        for name, (part, key) in self.parts(frame).items():
            if key == "spar":
                actors[name] = self.p.add_mesh(part, color=FR.SPAR_COLOUR, smooth_shading=True, specular=0.25, ambient=0.35,
                                               diffuse=0.75, render=False)
            elif key == "mooring":
                actors[name] = self.p.add_mesh(part, color=FR.MOORING_COLOUR, line_width=2.5, render_lines_as_tubes=True,
                                               render=False)
            elif key == "surface":
                actors[name] = self.p.add_mesh(part, color=COLOURS["surface"], show_edges=True, edge_color="#11181f",
                                               render=False)
            elif key == "tether":
                actors[name] = self.p.add_mesh(part, color=COLOURS["tether"], line_width=2.5, render=False)
            else:
                actors[name] = self.p.add_mesh(part, color=FR.STATION_COLOURS[key], ambient=0.4, diffuse=0.7, specular=0.2,
                                               render=False)
        self.dynamic = actors
        for n, f in frame["units"].items():
            fl = self.run.floating[n]
            position = FR.unit_to_farm(np.asarray(f["position"], float)[None], np.asarray(fl["origin_openfast_m"], float),
                                       np.asarray(self.run.array["offsets_m"][n], float))[0]
            for actor in self.body.get(n, ()):
                actor.SetUserMatrix(_matrix(np.asarray(f["rotation"], float), position))
        flying = ", ".join(f"{n}: {f.get('mode', '')}" for n, f in sorted(frame["units"].items(), key=lambda i: int(i[0])))
        self.text.SetText(2, f"{label}t = {frame['time_s']:.2f} s   period {frame['step']}   {flying}")
        if self.first:
            self.view("far")
            self.first = False
        self.p.render()

    def view(self, name, centre=None):
        p = self.p
        directions = dict(iso=(-1.0, -1.2, 0.8), far=(-1.0, -1.2, 0.8), near=(-1.0, -1.2, 0.8), top=(0.0, 0.0, 1.0),
                          side=(0.0, -1.0, 0.0), front=(-1.0, 0.0, 0.0), rear=(1.0, 0.0, 0.3))
        d = np.asarray(directions.get(name, directions["iso"]), float)
        d /= np.linalg.norm(d)
        target = self.centre + np.array([0.0, 0.0, 150.0]) if centre is None else np.asarray(centre, float)
        distance = 2600.0 if name == "far" else 900.0 if name == "near" else 1600.0
        p.camera.focal_point = tuple(target)
        p.camera.position = tuple(target + distance*d)
        p.camera.up = (0.0, 1.0, 0.0) if name == "top" else (0.0, 0.0, 1.0)
        p.render()
