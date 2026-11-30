"""Our partitioned coupling of Makani's buoy with HydroDyn (OF-0011 F1b; revision 4 section 4.1, addenda 2-6).

The buoy is a rigid body integrated here, with Makani's mass, inertia and centre of mass and the same 13 states as
``makani_buoy`` (q ground-to-vessel, omega in the vessel frame, Xg and Vg of the centre of mass), so that the two models
are compared state for state. Loads:

* hydrodynamics from HydroDyn (``hydrodyn_spar``), evaluated at the platform reference point (PRP) = Makani's
  vessel-frame origin, with its added-mass matrix moved to the left-hand side (``hydrodyn_calcOutput_and_addedMass``);
* gravity at the centre of mass;
* Makani's quadratic damping (heave at the buoyancy centre, torsional) and Makani's equivalent mooring spring, both
  from ``makani_buoy`` (verified against Makani's C++ in F1a), as external loads - so that F1b compares the strip-theory
  hydrodynamics only (revision 4 addendum 6);
* an optional tether force.

Equations of motion at the PRP O, in Makani's ground frame (r = position of the centre of mass from O):
    [[m I, -m [r]x], [m [r]x, I_O]] [a_O; alpha] + A [a_O; alpha] =
        [F - m w x (w x r);  M_O - w x (I_O w)]
with I_O = I_cm + m (r.r I - r r^T); then a_cm = a_O + alpha x r + w x (w x r), d(omega_v)/dt = R alpha.

Frames: Makani's ground frame (z down, still-water level at z_g = msl) and OpenFAST's inertial frame (z up, origin
at the still-water level) differ by P = diag(1, -1, -1) (a rotation by pi about x) and the offset; the same P maps
Makani's vessel axes to the OpenFAST body axes, so the DCM passed to HydroDyn is P R P. HydroDyn takes ZYX Euler
angles of that DCM in OpenFAST's ``EulerConstructZYX`` convention.
"""
import math

import numpy as np

from . import makani_buoy as MB
from .frames import dcm_from_euler_zyx, euler_zyx_from_dcm, skew  # noqa: F401  (moved to frames; names kept here)

P = np.diag([1.0, -1.0, -1.0])


def _t3(v):
    """Plain floats for the F1a functions (they mirror C scalar arithmetic; numpy scalars would change ``sign``)."""
    return (float(v[0]), float(v[1]), float(v[2]))


def _t33(m):
    return tuple(_t3(row) for row in m)


class CoupledBuoy:
    """Makani's buoy with HydroDyn hydrodynamics. ``hydro``: a ``hydrodyn_spar.HydroDynSpar`` whose PRP starts at
    Makani's vessel origin; ``reference``: the ``makani_buoy.Buoy`` that supplies parameters, damping and mooring."""

    def __init__(self, reference, hydro, frame_yaw=0.0, mass=None, makani_mooring=True):
        """Opt-in for F1c (revision 4 addendum 15): ``mass`` replaces Makani's buoy mass (inertia tensor and centre of
        mass kept); ``makani_mooring=False`` drops Makani's equivalent mooring (spring, its damping, torsional
        stiffness), and ``held_loads`` (force, moment about the PRP, Makani's ground frame) - e.g. MoorDyn's, set
        before each step - are added instead. The defaults give the F1b model unchanged."""
        self.ref, self.hd, self.p = reference, hydro, reference.p
        self.msl = self.p.msl_pos_z_g
        self.m = self.p.mass if mass is None else float(mass)
        self.makani_mooring = makani_mooring
        self.held_loads = None
        self.I_cm = np.array(self.p.inertia, float)
        self.c = np.array(self.p.cm, float)
        c, s = math.cos(frame_yaw), math.sin(frame_yaw)
        self.Y = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])      # OpenFAST global turned by frame_yaw about z
        self.T = self.Y @ P                                                    # Makani g -> OpenFAST global (turned)
        self.last = {}

    def to_of(self, v):
        return self.T @ np.asarray(v, float)

    def from_of(self, v):
        return self.T.T @ np.asarray(v, float)

    def evaluate(self, t, x, tether=None):
        p = self.p
        q = tuple(x[0:4])
        R = np.array(MB.quat_to_dcm(q))                                        # dcm g -> vessel
        omega_v, Xcm, Vcm = np.array(x[4:7]), np.array(x[7:10]), np.array(x[10:13])
        r_g = R.T @ self.c                                                    # PRP -> centre of mass, ground frame
        X_O = Xcm - r_g
        w_g = R.T @ omega_v
        V_O = Vcm - np.cross(w_g, r_g)
        # HydroDyn inputs (OpenFAST frame); body DCM global->body = T R T^T with the vessel axes mapped by P
        R_of = (self.T @ R.T @ P).T                                            # (body_of axes in of global)^T
        ang = euler_zyx_from_dcm(R_of)
        pos = list(self.to_of(X_O - np.array([0.0, 0.0, self.msl]))) + list(ang)
        vel = list(self.to_of(V_O)) + list(self.to_of(w_g))
        f_of, A_of, _ = self.hd.loads_and_added_mass(t, pos, vel)
        TT = np.zeros((6, 6))
        TT[0:3, 0:3] = self.T.T
        TT[3:6, 3:6] = self.T.T
        F_hd = TT @ f_of                                                      # Makani g frame, at the PRP
        A = TT @ A_of @ TT.T
        # Makani's damping and mooring (from the F1a reproduction), in g at the PRP
        damp_f_g, damp_m_g = self._makani_damping(R, omega_v, Vcm, X_O, x, t)
        if self.makani_mooring:
            (moor_f_v, moor_m_v), _ = self.ref._mooring(_t33(R), _t3(X_O), _t3(V_O), _t3(w_g))
            moor_f_g, moor_m_g = R.T @ np.array(moor_f_v), R.T @ np.array(moor_m_v)
        else:
            moor_f_g, moor_m_g = np.zeros(3), np.zeros(3)
        grav = self.m * np.array(p.g_g)
        F = F_hd[0:3] + damp_f_g + moor_f_g + grav
        M = F_hd[3:6] + damp_m_g + moor_m_g + np.cross(r_g, grav)
        if self.held_loads is not None:
            F = F + np.asarray(self.held_loads[0], float)
            M = M + np.asarray(self.held_loads[1], float)
        if tether is not None:
            tf, tm, tp = (np.asarray(v, float) for v in tether)
            F = F + tf
            M = M + tm + np.cross(tp - X_O, tf)
        I_g = R.T @ self.I_cm @ R
        I_O = I_g + self.m * (np.dot(r_g, r_g) * np.eye(3) - np.outer(r_g, r_g))
        Mrb = np.zeros((6, 6))
        Mrb[0:3, 0:3] = self.m * np.eye(3)
        Mrb[0:3, 3:6] = -self.m * skew(r_g)
        Mrb[3:6, 0:3] = self.m * skew(r_g)
        Mrb[3:6, 3:6] = I_O
        rhs = np.concatenate([F - self.m * np.cross(w_g, np.cross(w_g, r_g)), M - np.cross(w_g, I_O @ w_g)])
        acc = np.linalg.solve(Mrb + A, rhs)
        a_O, alpha = acc[0:3], acc[3:6]
        a_cm = a_O + np.cross(alpha, r_g) + np.cross(w_g, np.cross(w_g, r_g))
        domega_v = R @ alpha
        q_omega = (0.0, 0.5 * omega_v[0], 0.5 * omega_v[1], 0.5 * omega_v[2])
        dq_phys = MB.quat_multiply(q, q_omega)
        k = 1.0 * (1.0 - (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
        dq = [a + b * k for a, b in zip(dq_phys, q)]
        self.last = dict(F_hd=F_hd, A=A, pos=pos, vel=vel, a_O=a_O, alpha=alpha)
        return dq + list(domega_v) + list(Vcm) + list(a_cm), dict(F_hd=F_hd, A=A)

    def advance(self, t, t_next, x, tether=None):
        """HydroDyn's UpdateStates over a completed step [t, t_next], with the state ``x`` at t_next (OF-0011 revision 6
        addendum 66): the PRP's position, velocity and acceleration in the OpenFAST frame, as ``o2.py`` passes them.
        HydroDyn's discrete states - the radiation convolution's velocity history with potential flow (RdtnMod 1) -
        advance only here; strip theory (Morison members) has none. ``evaluate`` alone never advances them, so a
        time integration with potential flow calls this once after every completed step. ``tether`` as in
        ``evaluate`` (it enters the acceleration)."""
        self.evaluate(t_next, x, tether=tether)
        last = self.last
        acc = list(self.to_of(last["a_O"])) + list(self.to_of(last["alpha"]))
        self.hd.update(t, t_next, list(last["pos"]), list(last["vel"]), acc)

    def prp_pose_of(self, x):
        """The PRP position and the body DCM (global to body), OpenFAST's frame, for the state x - as in ``evaluate``."""
        R = np.array(MB.quat_to_dcm(tuple(x[0:4])))
        X_O = np.array(x[7:10]) - R.T @ self.c
        return self.to_of(X_O - np.array([0.0, 0.0, self.msl])), (self.T @ R.T @ P).T

    def loads_to_g(self, f_of, m_of):
        """A force and a moment from OpenFAST's frame to Makani's ground frame (T is a rotation)."""
        return self.from_of(f_of), self.from_of(m_of)

    def _makani_damping(self, R, omega_v, Vcm, X_O, x, t):
        """Makani's heave damping (at Makani's buoyancy centre) and torsional damping, in g at the PRP - the F1a functions
        ``Buoy.wet_geometry`` and ``Buoy.damping_loads``."""
        Rt = _t33(R)
        _, _, bc_v, _ = self.ref.wet_geometry(t, Rt, _t3(X_O))
        f_v, m_v = self.ref.damping_loads(Rt, _t3(omega_v), _t3(Vcm), bc_v)
        return R.T @ np.array(f_v), R.T @ np.array(m_v)
