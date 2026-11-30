# SPDX-License-Identifier: Apache-2.0
# Buoy::Init and Buoy::UpdateDerivedPositionAndAttitudeStates follow google/makani commit 1d66923 (Apache-2.0):
# sim/models/rigid_bodies/buoy.cc lines 61-93 and 169-206. Modifications (2026): Python, for the closed loop of OF-0011.
"""A floating base for ``ground.turnkey.run_turnkey`` (OF-0011 revision 6 addendum 73, F3a; opt-in).

``run_turnkey(..., floating=base)`` couples the ground station GS02 to a body that moves: the base's states are
integrated in the same RK4 as the wing, the tether and GS02; at every evaluation of the right-hand side the base's
state gives the vessel frame, which GS02 takes as the parent of its platform (``GroundStationV2.set_vessel_frame``; the
perch panel and the tether anchor move with it), and after the tether the base receives the tether's force at the
anchor - the order of F2-Ma's ``CRig.connections`` (full_system.cc's connection levels), which was checked against
Makani's C++ (OF-0011 revision 6 addendum 65). The controller sees the base through its ground estimate
(``GroundEstimateMessage``: the platform's attitude, rates, position and velocity in g) filled from the true state,
as the onshore estimate is (ideal sensors).

Two bases:

* ``MakaniBuoyBase`` - Makani's spar buoy and sea (``floating.makani_buoy``, F1a), its 13 states;
* ``FrozenBase`` - no motion: the vessel frame is the ground frame, the state derivatives are zero and the ground
  estimate is the onshore one. With it the coupled code runs with every value as onshore (F3-R2 checks that the
  records are those of the run without a base).

A base has ``STATES``, ``x0`` (the initial state), ``ground_z_g_m`` (the controller's ground_z: the mean sea level for
the buoy), ``body`` (the wing's rigid body to use, or None for the land default), ``frame(x)`` (the vessel frame, a
``ground.gs02.Frame``, or None for the ground frame itself), ``rates(t, x, tether)`` (the state derivative; ``tether``
the tether's evaluation of ``PerchedSystem.tether_evaluation`` or None) and ``message(api, x, sensors)`` (a
``GroundEstimateMessage`` or None for the onshore one).
"""
import math

import numpy as np

from openfawe.flight.makani_interface import G_TO_WORLD


def buoy_frame(params, xb):
    """Buoy::UpdateDerivedPositionAndAttitudeStates (buoy.cc:169-206), as ``f2m_ma.buoy_frame``: the DCM g -> v, the
    vessel origin's position and velocity in g and the angular velocity in g. Ground frame heading 0 (the offshore
    site), so the vessel frame's parent transform is the identity."""
    from openfawe.floating import makani_buoy as MB
    q, omega, xcm, vcm = tuple(xb[0:4]), tuple(xb[4:7]), tuple(xb[7:10]), tuple(xb[10:13])
    R = MB.quat_to_dcm(q)
    Xg = MB.sub(xcm, MB.mat_t_vec(R, params.cm))
    Vv = MB.sub(MB.mat_vec(R, vcm), MB.cross(omega, params.cm))
    Vg = MB.mat_t_vec(R, Vv)
    omega_g = MB.mat_t_vec(R, omega)
    return R, Xg, Vg, omega_g


def _quat_from_zyx(yaw, pitch, roll):
    """AngleToQuat (quaternion.c) for the ZYX order: q = qz(yaw) qy(pitch) qx(roll), scalar first."""
    cy, sy = math.cos(0.5*yaw), math.sin(0.5*yaw)
    cp, sp = math.cos(0.5*pitch), math.sin(0.5*pitch)
    cr, sr = math.cos(0.5*roll), math.sin(0.5*roll)
    return (cy*cp*cr + sy*sp*sr, cy*cp*sr - sy*sp*cr, cy*sp*cr + sy*cp*sr, sy*cp*cr - cy*sp*sr)


def _zyx_from_dcm(R):
    """DcmToAngle (geometry.c) for the ZYX order: (yaw, pitch, roll) of the g -> v DCM."""
    yaw = math.atan2(R[0][1], R[0][0])
    pitch = -math.asin(max(-1.0, min(1.0, R[0][2])))
    roll = math.atan2(R[1][2], R[2][2])
    return yaw, pitch, roll


def makani_initial_state(params, buoy_sim, ground_heading=0.0):
    """Buoy::Init (buoy.cc:61-93): the initial yaw replaced by the mooring's equilibrium heading; the centre of mass's
    position and velocity from the vessel origin's (``Xg_0``, ``Vg_0``) and ``omega_0`` (vessel axes)."""
    from openfawe.floating import makani_buoy as MB
    yaw0, pitch0, roll0 = _zyx_from_dcm(MB.quat_to_dcm(tuple(buoy_sim["q_0"])))
    del yaw0
    q = _quat_from_zyx(params.mooring["yaw_equilibrium_heading"] - ground_heading, pitch0, roll0)
    R = MB.quat_to_dcm(q)
    omega_v = tuple(float(v) for v in buoy_sim["omega_0"])
    omega_g = MB.mat_t_vec(R, omega_v)
    offset_g = MB.mat_t_vec(R, params.cm)                       # ReferenceFrame(frame, cm): the CM frame's origin
    xcm = MB.add(tuple(buoy_sim["Xg_0"]), offset_g)
    vcm = MB.add(tuple(buoy_sim["Vg_0"]), MB.cross(omega_g, offset_g))
    return [float(v) for v in (*q, *omega_v, *xcm, *vcm)]


def _platform_message(api, dcm_g2v, omega_v, Xg, Vg, sensors):
    """The perfect ``GroundEstimateMessage`` on a moving vessel: the platform frame is the vessel frame turned about
    its z axis by the platform azimuth (``CalcDcmVesselToPlatform``), with the same origin."""
    import ctypes
    message = api.GroundEstimateMessage()
    message.attitude_valid = message.position_valid = True
    dcm_v2p = api.Mat3()
    api.CalcDcmVesselToPlatform(float(sensors.platform_azimuth_rad), ctypes.byref(dcm_v2p))
    v2p = np.array([[dcm_v2p.d[i][j] for j in range(3)] for i in range(3)], dtype=float)
    g2p = v2p@np.asarray(dcm_g2v, dtype=float)
    for i in range(3):
        for j in range(3):
            message.dcm_g2p.d[i][j] = float(g2p[i, j])
    pqr = v2p@np.asarray(omega_v, dtype=float) + np.array([0.0, 0.0, float(sensors.platform_azimuth_rate_rad_s)])
    message.pqr.x, message.pqr.y, message.pqr.z = (float(v) for v in pqr)
    message.Xg.x, message.Xg.y, message.Xg.z = (float(v) for v in Xg)
    message.Vg.x, message.Vg.y, message.Vg.z = (float(v) for v in Vg)
    return message


class FrozenBase:
    """No motion: every value as onshore (F3-R2)."""

    STATES = 13
    name = "frozen"

    def __init__(self, ground_z_g_m=6.122, body=None):
        self.x0 = [1.0] + [0.0]*12
        self.ground_z_g_m = float(ground_z_g_m)
        self.body = body

    def frame(self, x):
        return None

    def rates(self, t, x, tether):
        return np.zeros(self.STATES)

    def message(self, api, x, sensors):
        return None

    def record(self, x):
        return dict(base_x=[float(v) for v in x])


class MakaniBuoyBase:
    """Makani's buoy (``floating.makani_buoy.Buoy``) as the base; ``x0`` defaults to ``makani_initial_state``."""

    STATES = 13
    name = "makani_buoy"

    def __init__(self, buoy, buoy_sim, body=None, x0=None):
        self.buoy, self.p = buoy, buoy.p
        self.x0 = list(x0) if x0 is not None else makani_initial_state(buoy.p, buoy_sim)
        self.ground_z_g_m = float(buoy.p.msl_pos_z_g)
        self.body = body

    def frame(self, x):
        from openfawe.ground.gs02 import Frame
        R, Xg, Vg, omega_g = buoy_frame(self.p, [float(v) for v in x])
        return Frame(np.array(R, dtype=float), np.array(Xg, dtype=float), np.array(Vg, dtype=float),
                     np.array(omega_g, dtype=float))

    def rates(self, t, x, tether):
        if tether is None:
            load = None
        else:                                           # F2-Ma's tuple: the start force and the anchor, both in g
            force_g = G_TO_WORLD@np.asarray(tether["start"], dtype=float)
            anchor_g = G_TO_WORLD@np.asarray(tether["start_point"], dtype=float)
            load = (tuple(float(v) for v in force_g), (0.0, 0.0, 0.0), tuple(float(v) for v in anchor_g))
        dx, _ = self.buoy.evaluate(float(t), [float(v) for v in x], tether=load)
        return np.asarray(dx, dtype=float)

    def message(self, api, x, sensors):
        R, Xg, Vg, _ = buoy_frame(self.p, [float(v) for v in x])
        return _platform_message(api, R, x[4:7], Xg, Vg, sensors)

    def record(self, x):
        R, Xg, _, _ = buoy_frame(self.p, [float(v) for v in x])
        yaw, pitch, roll = _zyx_from_dcm(R)
        return dict(base_x=[float(v) for v in x], vessel_Xg_m=[float(v) for v in Xg],
                    vessel_yaw_pitch_roll_rad=[yaw, pitch, roll])


class SparBase:
    """A rigid floating platform with HydroDyn and MoorDyn as the base (OF-0011 revision 6 addendum 83, F3b): the
    arithmetic of F2-S (``f2s.deck_frame``, ``SparRig.tether_load`` and its ``deriv``, the per-sample work of
    ``run_spar``), judged there (addenda 79, 81, 82).

    ``platform``: a ``floating.platform_body.RigidPlatform`` with ``added_mass='step'`` and its HydroDyn; ``hydrodyn`` and
    ``mooring``: the HydroDyn object (``update``) and a MoorDyn platform (``init``, ``step``); ``x0``: the platform's 13
    states (OpenFAST's global frame: z up, origin at the mean sea level); ``deck_m``: GS02's parent frame origin, the
    deck point (0, 0, deck) of the platform. ``origin``: the g frame's origin in OpenFAST's frame; None: the deck point at
    ``x0`` (Makani's convention: the vessel and ground frames coincide at initialisation, ``buoy_sim.py`` lines
    59-62); F2-S's own g has the origin (0, 0, 0). ``ground_z_g_m`` is the mean sea level in g (z down).

    Besides the base's four methods it has two period hooks that ``run_turnkey`` calls when a base has them:
    ``period_start(t, x)`` holds HydroDyn's added mass at the period's start; ``period_end(t, dt, x, rate)`` advances
    HydroDyn's states and MoorDyn over [t, t + dt] (the platform's acceleration from ``rate``, the derivative at the
    period's end) and holds the mooring loads for the next period. Not resumable: HydroDyn's radiation memory is inside
    its library (``RESUMABLE = False``)."""

    STATES = 13
    RESUMABLE = False
    name = "spar"
    extra_load = None          # OF-0011 rev 7 add 38 supp 1: (force, point, couple) in g from a locked wing (None: as before)

    def __init__(self, platform, hydrodyn, mooring, x0, deck_m, body=None, origin=None, hold_loads=False, balance=False):
        from openfawe.floating.platform_body import RigidPlatform
        self.plat, self.hd, self.moor = platform, hydrodyn, mooring
        self.balance = bool(balance)                    # OF-0011 rev 7 add 10 (C1-V3): see balance_fields
        self._stash, self._arm = None, False
        if hold_loads:                                  # OF-0011 rev 7 add 9 (G-4): HydroDyn's loads held per period
            if platform.added_mass != "step":
                raise ValueError("hold_loads needs the platform's added_mass='step'")
            platform.hold_loads = True
        self.x0 = [float(v) for v in x0]
        self.deck = float(deck_m)
        x = np.asarray(self.x0, dtype=float)
        p0, R0, _, _ = RigidPlatform.pose(x)
        if origin is None:
            origin = p0 + R0.T@np.array([0.0, 0.0, self.deck])
        self.origin = np.asarray(origin, dtype=float)               # OpenFAST frame
        self.origin_g = G_TO_WORLD@self.origin                      # the same point in g's axes from the sea level origin
        self.ground_z_g_m = float(self.origin[2])                   # the sea level is this far below g's origin
        self.held_mooring = mooring.init(p0, R0)
        self.body = body

    def _pose(self, x):
        from openfawe.floating.platform_body import RigidPlatform
        return RigidPlatform.pose(np.asarray(x, dtype=float))

    def frame_parts(self, x):
        """(DCM g -> v, vessel origin in g, its velocity in g, angular velocity in g) - ``f2s.deck_frame``."""
        p, R, v, w = self._pose(x)
        d = R.T@np.array([0.0, 0.0, self.deck])
        return (G_TO_WORLD@R@G_TO_WORLD, G_TO_WORLD@(p + d) - self.origin_g, G_TO_WORLD@(v + np.cross(w, d)),
                G_TO_WORLD@w)

    def frame(self, x):
        from openfawe.ground.gs02 import Frame
        return Frame(*self.frame_parts(x))

    def rates_g(self, t, x, force_g, anchor_g):
        """The platform's derivative under the tether's force at the anchor (both in g) and the held mooring loads."""
        F = G_TO_WORLD@np.asarray(force_g, dtype=float)
        X = G_TO_WORLD@(np.asarray(anchor_g, dtype=float) + self.origin_g)
        fm, mm = self.held_mooring
        self.plat.external = [lambda t_, p, R, v, w: (fm, mm), lambda t_, p, R, v, w: (F, np.cross(X - p, F))]
        if self.extra_load is not None:                 # addendum 38 supplement 1: the locked wing's loads
            fe, xe, ce = (np.asarray(v, dtype=float) for v in self.extra_load)
            Fe, Xe, Ce = G_TO_WORLD@fe, G_TO_WORLD@(xe + self.origin_g), G_TO_WORLD@ce
            self.plat.external.append(lambda t_, p, R, v, w: (Fe, np.cross(Xe - p, Fe) + Ce))
        rate = self.plat.derivative(t, np.asarray(x, dtype=float))
        if self._arm:                                   # addendum 10: the period's first evaluation, read only
            self._arm = False
            self._stash = self._balance(t, np.asarray(x, dtype=float), np.asarray(force_g, dtype=float),
                                        np.asarray(anchor_g, dtype=float), F, X, fm, mm)
        return rate

    def _balance(self, t, x, force_g, anchor_g, F, X, fm, mm):
        """Addendum 10 (C1-V3): the loads of this evaluation and their powers on the platform (OpenFAST frame, about
        the PRP), its kinetic and gravitational potential energy."""
        p, R, v, w = self._pose(x)
        plat, last = self.plat, self.plat.last
        r = R.T@plat.cm
        Fg = np.array([0.0, 0.0, -plat.mass*plat.g])
        f6 = np.zeros(6) if last.get("f6") is None else np.asarray(last["f6"], dtype=float)
        acc = np.asarray(last["acc"], dtype=float)
        A = np.asarray(last["A"], dtype=float)
        v6 = np.concatenate([v, w])
        Mt = np.cross(X - p, F)
        I_g = R.T@plat.inertia_cm@R
        v_cm = v + np.cross(w, r)
        powers = dict(tether=float(F@v + Mt@w), hydro=float(f6[0:3]@v + f6[3:6]@w),
                      mooring=float(np.asarray(fm)@v + np.asarray(mm)@w), gravity=float(Fg@v_cm),
                      added_mass=float(-(A@acc)@v6))
        return dict(t=float(t), tether_force_g_N=[float(c) for c in force_g], tether_point_g_m=[float(c) for c in anchor_g],
                    hydro_f6=[float(c) for c in f6], mooring_force_N=[float(c) for c in fm],
                    mooring_moment_Nm=[float(c) for c in mm], acceleration=[float(c) for c in acc], powers_W=powers,
                    kinetic_J=float(0.5*plat.mass*(v_cm@v_cm) + 0.5*w@I_g@w),
                    potential_J=float(plat.mass*plat.g*(p + r)[2]))

    def balance_fields(self):
        """Addendum 10: the stash of this period's first evaluation (None if there was none), cleared for the next."""
        out, self._stash = self._stash, None
        return out

    def rates(self, t, x, tether):
        if tether is None:
            raise ValueError("the spar base needs the tether's evaluation")
        return self.rates_g(t, x, G_TO_WORLD@np.asarray(tether["start"], dtype=float),
                            G_TO_WORLD@np.asarray(tether["start_point"], dtype=float))

    def period_start(self, t, x):
        self.plat.hold_added_mass(t, np.asarray(x, dtype=float))
        if self.balance and self._stash is None:        # addendum 10: arm once a period (not again for couple_every)
            self._arm = True

    def period_end(self, t, dt, x, rate):
        from openfawe.floating.platform_body import RigidPlatform
        x = np.asarray(x, dtype=float)
        pos, vel = self.plat.openfast_motion(x)
        self.hd.update(t, t + dt, list(pos), list(vel), list(np.concatenate([rate[7:10], rate[10:13]])))
        p, R, _, _ = RigidPlatform.pose(x)
        self.held_mooring = self.moor.step(t, dt, p, R)

    def message(self, api, x, sensors):
        R_gv, Xg, Vg, omega_g = self.frame_parts(x)
        return _platform_message(api, R_gv, R_gv@omega_g, Xg, Vg, sensors)

    def record(self, x):
        R_gv, Xg, _, _ = self.frame_parts(x)
        yaw, pitch, roll = _zyx_from_dcm(R_gv)
        fm, mm = self.held_mooring
        return dict(base_x=[float(v) for v in x], vessel_Xg_m=[float(v) for v in Xg],
                    vessel_yaw_pitch_roll_rad=[yaw, pitch, roll], mooring_force_N=[float(v) for v in fm],
                    mooring_moment_Nm=[float(v) for v in mm], **self.wave_fields())

    WAVE_CHANNEL = "Wave1Elev"                          # SeaState's elevation at the platform's reference point

    def wave_fields(self):
        """OF-0011 revision 7 addendum 30 supplement 2 (``record_waves``; without it nothing): the wave elevation at
        the platform's reference point that HydroDyn gave at this period's start, and that call's time."""
        if not getattr(self, "record_waves", False):
            return {}
        held = self.plat.step_channels
        if held is None or self.WAVE_CHANNEL not in held[1]:
            raise RuntimeError(f"record_waves: HydroDyn gave no {self.WAVE_CHANNEL} at the period's start")
        return dict(wave_elevation_m=float(held[1][self.WAVE_CHANNEL]), wave_elevation_t_s=float(held[0]))


def load_makani_buoy_base(params_json, body=None, solver=None, still_water=True, components=None):
    """The Makani buoy of a ``params_norway.json``-shaped file (``system`` with ``buoy``, ``sim`` with ``buoy_sim`` and
    ``sea_sim``). Still water (addendum 73), or with ``still_water=False`` Makani's own sea (addendum 76): the
    frequencies, amplitudes and wave numbers computed here (``Sea::Init``) must equal those of the C++ ``components``
    export bit for bit, and the phases are the export's (as F1a and F2-Ma's C-2)."""
    import json
    from pathlib import Path
    from openfawe.floating import makani_buoy as MB
    params = MB.Params.from_json(params_json)
    if still_water:
        if components is not None:
            raise ValueError("the C++ components are for the waves (still_water=False)")
        sea_p = dict(params.sea, use_waves=False)
        w, H, c = MB.wave_components(sea_p, params.g)
        sea = MB.Sea(params, w, H, c, [0.0]*len(w), use_waves=False)
    else:
        if components is None:
            raise ValueError("the waves need the C++ components export (their phases)")
        if not params.sea["use_waves"]:
            raise ValueError("the parameters turn Makani's waves off (sea_sim.use_waves)")
        comp = json.loads(Path(components).read_text(encoding="utf-8"))
        w, H, c = MB.wave_components(dict(params.sea), params.g)
        for ours, key in ((w, "w_i"), (H, "H_i"), (c, "c_i")):
            if [float(v) for v in ours] != [float(v) for v in comp[key][:len(ours)]]:
                raise ValueError(f"the sea's {key} differ from the C++ export's")
        sea = MB.Sea(params, w, H, c, list(comp["phi_i"]), use_waves=True)
    buoy = MB.Buoy(params, sea, solver or MB.numpy_solver)
    raw = json.loads(Path(params_json).read_text(encoding="utf-8"))
    return MakaniBuoyBase(buoy, raw["sim"]["buoy_sim"], body=body)
