"""A rigid floating platform in OpenFAST's frame (OF-0011 revision 6, section 6.2: our rigid-body equations, the mass
properties from ElastoDyn's platform parameters, HydroDyn and the mooring through their bindings). The mooring of our
own models is MoorDyn-C (``moordyn_mooring.MoorDynCPlatform``, revision 6 addendum 30); MoorDyn-F (``moordyn_f``) is used
only in checks against OpenFAST (O-1b, O-2).

Frame and conventions as OpenFAST: inertial frame z up, origin at the still-water level; the platform reference point
(PRP) at the origin at zero displacement; DCM R global-to-body, the angles passed to HydroDyn and MoorDyn are ZYX Euler
angles of ``EulerConstructZYX`` (as ElastoDyn's platform DOFs, ``ED_CalcOutput``); angular velocity in global axes.

States x (13): PRP position p (3), unit quaternion q = (w, x, y, z) of the body-to-global rotation (R = R(q)^T),
PRP velocity v (3), angular velocity w (3), all global.

Equations of motion at the PRP O (as ``coupled_buoy``, which F1b verified; r = R^T c the centre of mass from O):
    [[m I, -m [r]x], [m [r]x, I_O]] [a_O; alpha] + A [a_O; alpha] = [F - m w x (w x r);  M_O - w x (I_O w)]
with I_O = I_g + m (r.r I - r r^T), I_g = R^T I_cm R; A the added mass HydroDyn returns (moved to the left-hand side).
Loads: gravity at the centre of mass, HydroDyn at the PRP, and any number of external loads (force, moment about the
PRP), e.g. the mooring's, a tether.

Added mass (``added_mass``, OF-0011 revision 6 addendum 17): "stage" (the default) takes HydroDyn's added-mass matrix at
every evaluation (``loads_and_added_mass``; the C binding finds it by 12 extra perturbed CalcOutputs); "step" takes it
once per step at the step's start (``rk4``) and holds it over the stages, the loads of every stage then coming from
HydroDyn's plain ``loads`` with zero accelerations - the same loads, a quarter of the HydroDyn calls.

ElastoDyn's parameters (``from_elastodyn``): PtfmMass; PtfmRIner, PtfmPIner, PtfmYIner (about the platform CM, the
platform axes; products of inertia PtfmXYIner, PtfmYZIner, PtfmXZIner when present); PtfmCMxt, PtfmCMyt, PtfmCMzt
(CM from the origin of the global frame at zero displacement) and PtfmRefzt (PRP height); offshore (not seabed-fixed
MHK) convention.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .frames import euler_zyx_from_dcm, skew


def quat_to_rot(q):
    """Body-to-global rotation matrix of the unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(M):
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method)."""
    M = np.asarray(M, float)
    tr = np.trace(M)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(M)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + M[i, i] - M[j, j] - M[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (M[k, j] - M[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (M[j, i] + M[i, j]) / s
        q[1 + k] = (M[k, i] + M[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def quat_multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@dataclass
class RigidPlatform:
    mass: float
    inertia_cm: np.ndarray                      # (3, 3) about the CM, body axes
    cm: np.ndarray                              # CM from the PRP, body axes
    g: float = 9.80665
    hydro: object = None                        # loads_and_added_mass(t, pos6, vel6) -> (f6, A6x6, channels)
    external: list = field(default_factory=list)   # callables (t, p, R, v, w) -> (F, M about the PRP), global
    added_mass: str = "stage"                   # "stage" (default) or "step" (held over a step; addendum 17)
    last: dict = field(default_factory=dict)
    step_channels: object = None                # (t, HydroDyn's output channels) of the last hold_added_mass; read only
    _A_step: object = None
    hold_loads: bool = False                    # OF-0011 rev 7 add 9 (G-4): with added_mass "step", the loads held too
    _f6_step: object = None

    @classmethod
    def from_elastodyn(cls, f, **kw):
        """From an ``openfast_text.OpenFASTText`` of an ElastoDyn file (platform only)."""
        def num(name, default=None):
            if name in f.scalars:
                return f.number(name)
            if default is None:
                raise KeyError(name)
            return default
        I = np.diag([num("PtfmRIner"), num("PtfmPIner"), num("PtfmYIner")])
        for (a, b), name in (((0, 1), "PtfmXYIner"), ((1, 2), "PtfmYZIner"), ((0, 2), "PtfmXZIner")):
            v = num(name, 0.0)
            I[a, b] = I[b, a] = -v                  # products of inertia enter the tensor with a minus sign
        cm = np.array([num("PtfmCMxt"), num("PtfmCMyt"), num("PtfmCMzt") - num("PtfmRefzt")])
        return cls(mass=num("PtfmMass"), inertia_cm=I, cm=cm, **kw)

    # ------------------------------------------------------------------ state
    @staticmethod
    def state(p, R, v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0)):
        """State from a PRP position, DCM R (global to body) and velocities."""
        return np.concatenate([np.asarray(p, float), rot_to_quat(np.asarray(R, float).T), np.asarray(v, float),
                               np.asarray(w, float)])

    @staticmethod
    def pose(x):
        """(p, R global-to-body, v, w) of a state."""
        q = x[3:7] / np.linalg.norm(x[3:7])
        return x[0:3], quat_to_rot(q).T, x[7:10], x[10:13]

    def openfast_motion(self, x):
        """Position [x, y, z, ZYX angles] and velocity [v, w] of the PRP, as HydroDyn and MoorDyn take them."""
        p, R, v, w = self.pose(x)
        return np.concatenate([p, euler_zyx_from_dcm(R)]), np.concatenate([v, w])

    # ------------------------------------------------------------------ dynamics
    def derivative(self, t, x):
        p, R, v, w = self.pose(x)
        r = R.T @ self.cm
        F = np.array([0.0, 0.0, -self.mass * self.g])
        M = np.cross(r, F)
        A = np.zeros((6, 6))
        f6 = None
        if self.hydro is not None:
            pos, vel = self.openfast_motion(x)
            if self.added_mass == "step":
                if self._A_step is None:
                    raise RuntimeError("added_mass='step': hold_added_mass(t, x) first (rk4 does it)")
                if self.hold_loads:                     # G-4: the loads of the step's start, held with the added mass
                    f6 = self._f6_step
                else:
                    f6, _ = self.hydro.loads(t, list(pos), list(vel), [0.0] * 6)
                A = self._A_step
            else:
                f6, A, _ = self.hydro.loads_and_added_mass(t, list(pos), list(vel))
            F = F + np.asarray(f6[0:3], float)
            M = M + np.asarray(f6[3:6], float)
            A = np.asarray(A, float)
        for load in self.external:
            fe, me = load(t, p, R, v, w)
            F = F + np.asarray(fe, float)
            M = M + np.asarray(me, float)
        I_g = R.T @ self.inertia_cm @ R
        I_O = I_g + self.mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        Mrb = np.zeros((6, 6))
        Mrb[0:3, 0:3] = self.mass * np.eye(3)
        Mrb[0:3, 3:6] = -self.mass * skew(r)
        Mrb[3:6, 0:3] = self.mass * skew(r)
        Mrb[3:6, 3:6] = I_O
        rhs = np.concatenate([F - self.mass * np.cross(w, np.cross(w, r)), M - np.cross(w, I_O @ w)])
        acc = np.linalg.solve(Mrb + A, rhs)
        q = x[3:7]
        dq = 0.5 * quat_multiply(np.concatenate([[0.0], w]), q)
        dq = dq + (1.0 - float(q @ q)) * q                  # keeps |q| = 1 (as coupled_buoy)
        self.last = dict(F=F, M=M, A=A, f6=f6, acc=acc)        # f6, acc: OF-0011 rev 7 add 10 (C1-V3), read only
        return np.concatenate([v, dq, acc[0:3], acc[3:6]])

    def hold_added_mass(self, t, x):
        """added_mass='step': HydroDyn's added mass at (t, x), held until the next call."""
        pos, vel = self.openfast_motion(x)
        f6, A, channels = self.hydro.loads_and_added_mass(t, list(pos), list(vel))
        self.step_channels = (float(t), channels)       # OF-0011 rev 7 add 30 supplement 2: for a base that records them
        self._A_step = np.asarray(A, float).copy()
        if self.hold_loads:                             # OF-0011 rev 7 add 9 (G-4)
            self._f6_step = np.asarray(f6, float).copy()

    def rk4(self, t, x, dt):
        if self.added_mass == "step" and self.hydro is not None:
            self.hold_added_mass(t, x)
        k1 = self.derivative(t, x)
        k2 = self.derivative(t + 0.5 * dt, x + 0.5 * dt * k1)
        k3 = self.derivative(t + 0.5 * dt, x + 0.5 * dt * k2)
        k4 = self.derivative(t + dt, x + dt * k3)
        return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
