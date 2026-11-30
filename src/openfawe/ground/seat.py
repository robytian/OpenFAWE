# SPDX-License-Identifier: Apache-2.0
"""The seat: after the landing touch, the wing pulled onto its place on the perch (OF-0011 revision 7 addendum 37;
opt-in, ``ground.turnkey.run_turnkey(seat=...)``).

A model of our own standing for a capture mechanism on the perch, not Makani's. The seat is the wing's place on the
perch before take-off: the centre of mass and the attitude in GS02's platform frame at period ``REFERENCE_PERIOD`` of
the same flight (all three contactors closed). From the first period end in HoverDescend with a contactor closed
(``engage_decision``) a spring and damper on the centre of mass pull the wing towards a target that moves in
``PATH_S`` seconds from the wing's place at that moment to the seat along a minimum-jerk path (position on the straight
line, attitude on the geodesic); natural frequency ``FREQUENCY_HZ``, critical damping, the wing's own mass and inertia
(force m (w^2 e + 2 w e'), moment I_p (w^2 e_r + 2 w e_r'), velocities against the platform). When the three
contactors are closed and each is at most ``LOCK_SPEED_M_S`` fast against the platform (``latch_decision``), the
addendum 28 park carries the wing; ``HOLD_PERIODS`` later the flight ends ``seated``; without a latch within
``LIMIT_PERIODS`` of the engagement it ends ``seat_timeout``. The numbers are fixed in the addendum, not tuned.

Frames: Makani's NED root ``g`` (``gs02.Frame``), the plant's z-up world (``flight.makani_interface.G_TO_WORLD``), the
plant's body axes. Platform-frame vectors are in GS02's platform axes.
"""
import math

import numpy as np

REFERENCE_PERIOD = 1000
PATH_S = 5.0
FREQUENCY_HZ = 1.0
LOCK_SPEED_M_S = 0.05
HOLD_PERIODS = 200
LIMIT_PERIODS = 6000
CLOSING_SPEED_BOUND_M_S = 0.3        # SE-2, SE-3: each contactor's speed against the platform at its first closing


def path(tau):
    """Minimum-jerk path: (s, ds/dtau) at ``tau`` clipped to [0, 1]; s(0) = 0, s(1) = 1, zero slope at both ends."""
    tau = min(max(float(tau), 0.0), 1.0)
    s = tau**3*(10.0 - 15.0*tau + 6.0*tau*tau)
    ds = 30.0*tau*tau*(1.0 - tau)**2
    return s, ds


def rotation_log(rotation):
    """The rotation vector of a rotation matrix (axis times angle, angle in [0, pi])."""
    r = np.asarray(rotation, dtype=float)
    cos = min(max((float(np.trace(r)) - 1.0)*0.5, -1.0), 1.0)
    angle = math.acos(cos)
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-6:
        return 0.5*skew                                  # first order: R ~ I + [v]x
    if math.pi - angle < 1e-6:
        raise ValueError("rotation_log: a half-turn is not expected here")
    return skew*(angle/(2.0*math.sin(angle)))


def rotation_exp(vector):
    v = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(v))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    if angle < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + math.sin(angle)/angle*k + (1.0 - math.cos(angle))/angle**2*(k@k)


def platform_state(system, state, gsx):
    """The wing against GS02's platform at a state: (centre of mass in platform axes, its velocity against the
    platform, DCM plant body -> platform axes, angular velocity against the platform in platform axes, the platform
    frame). With a floating base the vessel frame must be the present one."""
    from openfawe.flight.makani_interface import G_TO_WORLD
    platform = system.gs.frames(gsx).platform
    c_g = G_TO_WORLD@state.position_cm_m             # G_TO_WORLD is its own inverse (a half-turn about x)
    c_p = platform.from_root("position", c_g)
    fixed = platform.child(c_p)
    v_p = platform.dcm@(G_TO_WORLD@state.velocity_cm_m_s - fixed.vel)
    a_p = platform.dcm@G_TO_WORLD@state.rotation
    w_p = platform.dcm@(G_TO_WORLD@(state.rotation@state.angular_velocity_body_rad_s) - platform.omega)
    return c_p, v_p, a_p, w_p, platform


def reference_pose(system, state, gsx):
    """The seat: (centre of mass in platform axes, DCM plant body -> platform axes) at a state."""
    c_p, _, a_p, _, _ = platform_state(system, state, gsx)
    return np.array(c_p, dtype=float), np.array(a_p, dtype=float)


def engage_decision(in_descend, report, engaged):
    """Engage at the first period end in HoverDescend with at least one contactor closed (``contact_report``'s rows)."""
    return bool(in_descend) and not engaged and any(row["closed"] for row in report)


def latch_decision(report, lock_speed_m_s=LOCK_SPEED_M_S):
    """(latch?, closed count, the fastest closed contactor's speed against the platform or None): all three closed and
    each at most ``lock_speed_m_s``."""
    speeds = [float(np.linalg.norm(row["relative_velocity_g_m_s"])) for row in report if row["closed"]]
    fastest = max(speeds) if speeds else None
    return bool(len(speeds) == len(report) and fastest <= lock_speed_m_s), len(speeds), fastest


class Capture:
    """The engaged pull: the target path from the place at engagement to the seat, and the load it gives."""

    def __init__(self, t0_s, start_pose, seat_pose, *, path_s=PATH_S, frequency_hz=FREQUENCY_HZ):
        self.t0 = float(t0_s)
        self.p0, self.a0 = (np.array(v, dtype=float) for v in start_pose)
        self.ps, self.a_s = (np.array(v, dtype=float) for v in seat_pose)
        self.phi = rotation_log(self.a0.T@self.a_s)        # body-at-engagement axes
        self.path_s = float(path_s)
        self.omega = 2.0*math.pi*float(frequency_hz)

    def target(self, time_s):
        """(position, velocity, DCM body -> platform, angular velocity) of the target, platform axes."""
        s, ds = path((float(time_s) - self.t0)/self.path_s)
        rate = ds/self.path_s
        a_t = self.a0@rotation_exp(s*self.phi)
        return self.p0 + s*(self.ps - self.p0), rate*(self.ps - self.p0), a_t, rate*(a_t@self.phi)

    def platform_load(self, system, state, gsx):
        """(force, moment about the centre of mass) in platform axes, the position error and the rotation error (platform
        axes), and the platform frame."""
        c_p, v_p, a_p, w_p, platform = platform_state(system, state, gsx)
        p_t, v_t, a_t, w_t = self.target(state.time_s)
        w, m = self.omega, system.body.mass_kg
        e_p, e_v = p_t - c_p, v_t - v_p
        e_r = rotation_log(a_t@a_p.T)
        e_w = w_t - w_p
        inertia_p = a_p@system.body.inertia_body_kg_m2@a_p.T
        force = m*(w*w*e_p + 2.0*w*e_v)
        moment = inertia_p@(w*w*e_r + 2.0*w*e_w)
        return force, moment, e_p, e_r, platform

    def load(self, system, state, gsx):
        """(force, moment about the centre of mass) in the plant's world axes."""
        from openfawe.flight.makani_interface import G_TO_WORLD
        force, moment, _, _, platform = self.platform_load(system, state, gsx)
        to_world = G_TO_WORLD@platform.dcm.T
        return to_world@force, to_world@moment
