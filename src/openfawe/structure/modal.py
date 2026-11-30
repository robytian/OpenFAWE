"""The elastic modes of a free aircraft in mean axes (OF-0012 addendum 17): one equation a mode,

    q_i'' + 2 zeta_i omega_i q_i' + omega_i^2 q_i = Q_i        (mode shapes normalised to unit modal mass),

beside rigid-body equations that stay as they are. Needs numpy only: the mode shapes are data (``ModalBasis.load`` of a
file written once from the structural model, ``docs/tasks/OF-0012-aeroelastic20261111/b5_modes.py``); nothing here
imports PyChrono.

* ``ModalBasis`` - frequencies, the modes' displacement and rotation at every structural node (the structure's axes),
  the centrifugal matrices and the damping ratios; ``generalised_force`` (nodal forces and moments to Q, by virtual
  work), ``displacement`` / ``rotation`` (q to the nodes), ``centrifugal`` (the body's angular velocity to Q).
* ``advance`` - the state (q, q') after a time in which Q does not change, in closed form (under-damped, critical and
  over-damped), so the step size does not enter the accuracy.
* ``energy`` - 1/2 q'^2 + 1/2 omega^2 q^2 of every mode.

A uniform gravity and the rigid body's linear and angular acceleration do no work on a free-free elastic mode (its linear
and angular momentum are zero - the mean-axes conditions, checked when the file is made); the body's rotation does,
through the centripetal acceleration omega x (omega x r): Q_i = omega^T (tr(B_i) I - B_i) omega with B_i the integral of
phi_i r^T over the mass.
"""
from dataclasses import dataclass

import numpy as np

FORMAT = "openfawe-modal-basis-1"


def advance(q, v, force, omega, zeta, dt):
    """(q, q') after ``dt`` with the generalised force held; all arrays of one length (one entry a mode)."""
    q, v, force, omega, zeta = (np.asarray(a, dtype=float) for a in (q, v, force, omega, zeta))
    if np.any(omega <= 0.0) or np.any(zeta < 0.0) or not dt >= 0.0:
        raise ValueError("omega > 0, zeta >= 0 and dt >= 0 are needed")
    static = force/omega**2
    x = q - static                                         # the homogeneous part
    decay = zeta*omega
    q_new, v_new = np.empty_like(x), np.empty_like(x)
    under, over = zeta < 1.0, zeta > 1.0
    critical = ~under & ~over
    if under.any():
        w, a, x0, v0 = omega[under], decay[under], x[under], v[under]
        wd = w*np.sqrt(1.0 - zeta[under]**2)
        c, s, e = np.cos(wd*dt), np.sin(wd*dt), np.exp(-a*dt)
        b = (v0 + a*x0)/wd
        q_new[under] = e*(x0*c + b*s)
        v_new[under] = e*(v0*c - (a*b + wd*x0)*s)
    if critical.any():
        a, x0, v0 = decay[critical], x[critical], v[critical]
        e = np.exp(-a*dt)
        q_new[critical] = e*(x0 + (v0 + a*x0)*dt)
        v_new[critical] = e*(v0 - a*(v0 + a*x0)*dt)
    if over.any():
        w, a, x0, v0 = omega[over], decay[over], x[over], v[over]
        root = w*np.sqrt(zeta[over]**2 - 1.0)
        r1, r2 = -a + root, -a - root                      # both negative
        c1 = (v0 - r2*x0)/(r1 - r2)
        c2 = x0 - c1
        e1, e2 = np.exp(r1*dt), np.exp(r2*dt)
        q_new[over] = c1*e1 + c2*e2
        v_new[over] = c1*r1*e1 + c2*r2*e2
    return q_new + static, v_new


def energy(q, v, omega):
    q, v, omega = (np.asarray(a, dtype=float) for a in (q, v, omega))
    return 0.5*v**2 + 0.5*(omega*q)**2


def centrifugal_matrices(shapes, positions, masses):
    """B_i = sum over point masses of m phi_i r^T for lumped masses (``shapes`` [modes, points, 3]); the file's matrices
    come from the structure's full mass matrix instead, this is the same thing for point masses (used in the tests)."""
    return np.einsum("p,ipa,pb->iab", np.asarray(masses, float), np.asarray(shapes, float), np.asarray(positions, float))


@dataclass(frozen=True)
class ModalBasis:
    """The first modes of a structure: ``frequency_hz`` [modes]; ``translation``, ``rotation`` [modes, nodes, 3] at the
    nodes ``labels`` at ``positions`` [nodes, 3] (the structure's axes, undeformed); ``centrifugal`` [modes, 3, 3];
    ``zeta`` [modes]; ``components`` [nodes] (the part each node belongs to); ``meta`` (what it was made from)."""
    frequency_hz: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    labels: np.ndarray
    positions: np.ndarray
    components: np.ndarray
    centrifugal: np.ndarray
    zeta: np.ndarray
    meta: dict

    def __post_init__(self):
        n, k = len(self.frequency_hz), len(self.labels)
        shapes = dict(translation=(n, k, 3), rotation=(n, k, 3), positions=(k, 3), centrifugal=(n, 3, 3), zeta=(n,),
                      components=(k,))
        for name, shape in shapes.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have the shape {shape}")
        if not (np.all(np.isfinite(self.frequency_hz)) and np.all(np.asarray(self.frequency_hz) > 0.0)
                and np.all(np.diff(self.frequency_hz) >= 0.0)):
            raise ValueError("the frequencies must be positive and in rising order")
        if len(set(np.asarray(self.labels).tolist())) != k:
            raise ValueError("node labels repeat")

    @property
    def modes(self):
        return len(self.frequency_hz)

    @property
    def omega(self):
        return 2.0*np.pi*np.asarray(self.frequency_hz, dtype=float)

    def first(self, count):
        """The basis of the first ``count`` modes."""
        if not 1 <= int(count) <= self.modes:
            raise ValueError(f"1 to {self.modes} modes are stored")
        c = int(count)
        return ModalBasis(self.frequency_hz[:c], self.translation[:c], self.rotation[:c], self.labels, self.positions,
                          self.components, self.centrifugal[:c], self.zeta[:c], dict(self.meta, modes_used=c))

    def with_stiffness(self, factor):
        """The same structure with every stiffness multiplied by ``factor`` (the shapes stay, omega grows with its root;
        the stiffness-proportional damping constant stays, so zeta grows alike). For the rigid limit only."""
        if not factor > 0.0:
            raise ValueError("a positive factor")
        root = float(np.sqrt(factor))
        return ModalBasis(self.frequency_hz*root, self.translation, self.rotation, self.labels, self.positions,
                          self.components, self.centrifugal, self.zeta*root, dict(self.meta, stiffness_factor=float(factor)))

    def index(self, labels):
        """The rows of the nodes ``labels``."""
        where = {int(label): row for row, label in enumerate(np.asarray(self.labels).tolist())}
        try:
            return np.array([where[int(label)] for label in np.atleast_1d(labels)], dtype=int)
        except KeyError as error:
            raise ValueError(f"no node {error.args[0]} in the basis") from None

    def generalised_force(self, forces, moments=None):
        """Q [modes] of nodal forces [nodes, 3] and moments [nodes, 3] (the structure's axes), by virtual work."""
        forces = np.asarray(forces, dtype=float)
        if forces.shape != self.positions.shape:
            raise ValueError("one force a node")
        q = np.einsum("ikc,kc->i", self.translation, forces)
        if moments is not None:
            moments = np.asarray(moments, dtype=float)
            if moments.shape != self.positions.shape:
                raise ValueError("one moment a node")
            q = q + np.einsum("ikc,kc->i", self.rotation, moments)
        return q

    def displacement(self, q):
        """The nodes' displacement [nodes, 3] and (small) rotation vector [nodes, 3] at the modal coordinates q."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.modes,):
            raise ValueError("one coordinate a mode")
        return np.einsum("i,ikc->kc", q, self.translation), np.einsum("i,ikc->kc", q, self.rotation)

    def centrifugal_force(self, angular_velocity):
        """Q [modes] of the body's angular velocity (the structure's axes): omega^T (tr(B) I - B) omega."""
        w = np.asarray(angular_velocity, dtype=float).reshape(3)
        trace = np.einsum("iaa->i", self.centrifugal)
        return trace*(w @ w) - np.einsum("a,iab,b->i", w, self.centrifugal, w)

    def save(self, path):
        import json
        np.savez_compressed(path, format=np.array(FORMAT), frequency_hz=self.frequency_hz, translation=self.translation,
                            rotation=self.rotation, labels=self.labels, positions=self.positions,
                            components=np.asarray(self.components, dtype=str), centrifugal=self.centrifugal, zeta=self.zeta,
                            meta=np.array(json.dumps(self.meta, sort_keys=True, default=float)))

    @classmethod
    def load(cls, path):
        import json
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != FORMAT:
                raise ValueError(f"{path} is not a modal basis of the format {FORMAT}")
            return cls(np.array(data["frequency_hz"], dtype=float), np.array(data["translation"], dtype=float),
                       np.array(data["rotation"], dtype=float), np.array(data["labels"], dtype=int),
                       np.array(data["positions"], dtype=float), np.array(data["components"], dtype=str),
                       np.array(data["centrifugal"], dtype=float), np.array(data["zeta"], dtype=float),
                       json.loads(str(data["meta"])))


class ModalState:
    """The modal coordinates of a flight: ``step(force, dt)`` holds Q over ``dt`` (``advance``)."""

    def __init__(self, basis):
        self.basis = basis
        self.q = np.zeros(basis.modes)
        self.v = np.zeros(basis.modes)
        self.time_s = 0.0

    def step(self, force, dt):
        force = np.asarray(force, dtype=float)
        if force.shape != (self.basis.modes,) or not np.all(np.isfinite(force)):
            raise ValueError("one finite generalised force a mode")
        self.q, self.v = advance(self.q, self.v, force, self.basis.omega, self.basis.zeta, dt)
        self.time_s += float(dt)
        return self.q, self.v

    def energy(self):
        return energy(self.q, self.v, self.basis.omega)
