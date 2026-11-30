"""OpenFAST's MoorDyn-F as the mooring of a rigid floating platform (OF-0011 revision 6, O-1; addenda 1 and 2).

The library is MoorDyn-F's C binding built from the same OpenFAST v5.0.0 source as the ``openfast`` executable and
the ``moordyn_driver`` (sha256 in revision 6 addendum 2). By default it is our build with a double-precision C
interface (``third_party/openfast-moordyn-c-binding-dp``: ``c_float`` -> ``c_double`` in the binding's arguments, nothing
else; addendum 3), because the stock binding's single precision turns into tension noise EA eps / L_seg on stiff end
segments, which OpenFAST itself (double precision throughout) does not have. The stock single-precision library can be
chosen with ``precision="single"``. The ctypes declarations follow OpenFAST's own Python interface (pyOpenFAST
``MoorDynLib``, ``glue-codes/python/pyOpenFAST/moordyn.py``, Apache-2.0). The MoorDyn input file is OpenFAST's (v2
format) and is read by MoorDyn itself, unchanged.

What the binding does (``modules/moordyn/src/MoorDyn_C_Binding.f90``):

* it takes one 6-DOF platform motion - position, ZYX Euler angles of OpenFAST's ``EulerConstructZYX`` (DCM global to
  body), velocity and angular velocity (global axes), accelerations - and maps it rigidly onto MoorDyn's coupled objects
  with OpenFAST's mesh mapping; it returns the force and moment of the mooring on the platform at the motion node and
  MoorDyn's output channels (stock: all in single precision);
* ``MD_C_UpdateStates(t, t + dt, input at t + dt)`` shifts its input buffer (inputs at t and t + dt, linear in time);
  a call with the same start time again is a correction step (OpenFAST's predictor-corrector);
* all its data are module-level: one live instance per process (``MoorDynF`` enforces it).

The platform reference point (PRP) is at the origin of the file's coordinates at zero displacement (PtfmRefzt = 0, as
in KiteFAST and in the OpenFAST floating models used here): MoorDyn's coupled ("Vessel") points are at p + O^T r_file
for a PRP pose (p, O).

PtfmInit (addendum 2): ``MD_Init`` puts the coupled points at p0 + O0^T r_file for the initial pose q0 = (p0, angles
of O0) and finds the initial equilibrium there (MoorDyn.f90 lines 2494-2507), as in OpenFAST. The binding's motion
mesh, however, is referenced at p0 with orientation O0, so its mapping gives p' + O'^T O0 (r_file - p0) for an input
(p', O'); the two agree only for q0 = 0. ``binding_input`` therefore passes O' = O0 O and p' = p + O^T p0 (with the
matching velocity and acceleration), which puts the points exactly at p + O^T r_file; the moment returned about p' is
moved back to p. For q0 = 0 the transformation is the identity.
"""
import ctypes
import math
import os
from pathlib import Path

import numpy as np

from .frames import dcm_from_euler_zyx, euler_zyx_from_dcm
from .openfast_libs import DEV_ROOT

MOORDYN_LIBRARY_SINGLE = os.environ.get("OPENFAWE_MOORDYN_F_LIB",
                                        str(DEV_ROOT/"build-openfast-v5/modules/moordyn/libmoordyn_c_binding.so"))
MOORDYN_LIBRARY_DOUBLE = os.environ.get("OPENFAWE_MOORDYN_F_DP_LIB",
                                        str(DEV_ROOT/"build-moordyn-dp/libmoordyn_c_binding_dp.so"))
MOORDYN_LIBRARY = MOORDYN_LIBRARY_DOUBLE
LIBRARIES = {"double": MOORDYN_LIBRARY_DOUBLE, "single": MOORDYN_LIBRARY_SINGLE}

_LIVE = {"instance": None}
_ERROR_LEVELS = {0: "None", 1: "Info", 2: "Warning", 3: "Severe Error", 4: "Fatal Error"}


def f32(v):
    """Values as the stock binding sees them (``c_float``), back in double."""
    return np.asarray(v, float).astype(np.float32).astype(float)


class _Binding:
    """ctypes calls of MoorDyn_C_Binding.f90 (as in pyOpenFAST's ``MoorDynLib``), with the real type of the arguments
    that the library was built with: ``c_float`` (stock) or ``c_double`` (our build)."""
    ERRMSG = 8197
    CHANNELS = 256 * 1000

    def __init__(self, path, real):
        self.lib = ctypes.CDLL(str(path))
        self.real = real
        R, I = ctypes.POINTER(real), ctypes.POINTER(ctypes.c_int)
        D, C = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_char)
        self.lib.MD_C_Init.argtypes = [I, ctypes.POINTER(ctypes.c_char_p), I, D, R, R, R, R, I, I, C, C, I, C]
        self.lib.MD_C_CalcOutput.argtypes = [D, R, R, R, R, R, I, C]
        self.lib.MD_C_UpdateStates.argtypes = [D, D, R, R, R, I, C]
        self.lib.MD_C_End.argtypes = [I, C]
        for f in ("MD_C_Init", "MD_C_CalcOutput", "MD_C_UpdateStates", "MD_C_End"):
            getattr(self.lib, f).restype = ctypes.c_int
        self.status = ctypes.c_int(0)
        self.message = ctypes.create_string_buffer(self.ERRMSG)
        self.names = ctypes.create_string_buffer(self.CHANNELS)
        self.units = ctypes.create_string_buffer(self.CHANNELS)
        self.n_channels = ctypes.c_int(0)
        self.ended = False

    def _array(self, values, n):
        a = (self.real * n)()
        for i, v in enumerate(values):
            a[i] = float(v)
        return a

    def check(self, where):
        if self.status.value == 0:
            return
        text = f"MoorDyn {where}: {_ERROR_LEVELS.get(self.status.value)}: {self.message.value.decode('ascii', 'replace')}"
        if self.status.value >= 4:
            self.end()
            raise RuntimeError(text)
        print(text)

    def init(self, input_file, dt, g, rho, depth, ptfm_init, interp_order):
        s = str(input_file).encode("utf-8")
        self.lib.MD_C_Init(ctypes.byref(ctypes.c_int(0)), ctypes.c_char_p(s), ctypes.byref(ctypes.c_int(len(s))),
                           ctypes.byref(ctypes.c_double(dt)), ctypes.byref(self.real(g)), ctypes.byref(self.real(rho)),
                           ctypes.byref(self.real(depth)), self._array(ptfm_init, 6),
                           ctypes.byref(ctypes.c_int(interp_order)), ctypes.byref(self.n_channels), self.names,
                           self.units, ctypes.byref(self.status), self.message)
        self.check("init")
        return [n.decode("utf-8") for n in self.names.value.split()]

    def calc_output(self, t, pos, vel, acc):
        forces = self._array([0.0] * 6, 6)
        out = self._array([0.0] * self.n_channels.value, self.n_channels.value)
        self.lib.MD_C_CalcOutput(ctypes.byref(ctypes.c_double(t)), self._array(pos, 6), self._array(vel, 6),
                                 self._array(acc, 6), forces, out, ctypes.byref(self.status), self.message)
        self.check("calc_output")
        return [forces[i] for i in range(6)], [out[i] for i in range(self.n_channels.value)]

    def update_states(self, t, t_next, pos, vel, acc):
        self.lib.MD_C_UpdateStates(ctypes.byref(ctypes.c_double(t)), ctypes.byref(ctypes.c_double(t_next)),
                                   self._array(pos, 6), self._array(vel, 6), self._array(acc, 6),
                                   ctypes.byref(self.status), self.message)
        self.check("update_states")

    def end(self):
        if not self.ended:
            self.ended = True
            self.lib.MD_C_End(ctypes.byref(self.status), self.message)


def binding_input(q0, p, O, v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), a=(0.0, 0.0, 0.0), alpha=(0.0, 0.0, 0.0)):
    """The binding's 6-DOF input for a true PRP pose (p, O) with velocity v, angular velocity w (global), accelerations
    a, alpha, when MoorDyn was initialised with PtfmInit = q0. Returns (position[6], velocity[6], acceleration[6], d)
    with d = p' - p, the shift of the motion node (moments come back about p' = p + d)."""
    q0 = np.asarray(q0, float)
    p, O = np.asarray(p, float), np.asarray(O, float)
    v, w, a, alpha = (np.asarray(x, float) for x in (v, w, a, alpha))
    O0 = dcm_from_euler_zyx(*q0[3:6])
    d = O.T @ q0[0:3]
    angles = euler_zyx_from_dcm(O0 @ O)
    pos = np.concatenate([p + d, angles])
    vel = np.concatenate([v + np.cross(w, d), w])
    acc = np.concatenate([a + np.cross(alpha, d) + np.cross(w, np.cross(w, d)), alpha])
    return pos, vel, acc, d


class MoorDynF:
    """MoorDyn-F for one platform. ``input_file``: OpenFAST's MoorDyn file (read by MoorDyn); ``work_dir``: MoorDyn's
    own output files (``MDroot.*``) go there; ``dt``: coupling step; ``g``, ``rho``, ``depth``: as OpenFAST passes them
    (the .fst file's Gravity, WtrDens, WtrDpth); ``interp_order``: 1 as in OpenFAST's default and the driver;
    ``precision``: "double" (our build, default) or "single" (the stock binding)."""

    def __init__(self, input_file, work_dir, dt, g=9.81, rho=1025.0, depth=220.0, interp_order=1,
                 precision="double", library=None):
        self.input_file = Path(input_file).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.dt = float(dt)
        self.g, self.rho, self.depth = float(g), float(rho), float(depth)
        self.interp_order = int(interp_order)
        self.precision = precision
        self.library = library or LIBRARIES[precision]
        self.real = ctypes.c_double if precision == "double" else ctypes.c_float
        self.lib = None
        self.q0 = None
        self.channels = []
        self.outputs = {}
        self.force = None                         # (F, M about the true PRP) of the last output
        self.p = None

    # ---------------------------------------------------------------- set-up
    def init(self, q0=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)):
        """Initialise MoorDyn with PtfmInit = q0 (initial PRP position and ZYX angles); MoorDyn finds its initial
        equilibrium with the coupled points at p0 + O0^T r_file."""
        if _LIVE["instance"] is not None:
            raise RuntimeError("one MoorDyn-F instance per process: the C binding keeps its data at module level; "
                               "close() the other one first")
        self.lib = _Binding(self.library, self.real)
        self.q0 = f32(q0) if self.precision == "single" else np.asarray(q0, float).copy()
        cwd = os.getcwd()
        os.chdir(self.work_dir)
        try:
            from .openfast_libs import library_file_name   # OF-0018 W3-a: the absolute path when it is plain ASCII
            self.channels = self.lib.init(library_file_name(self.input_file, self.work_dir), self.dt, self.g, self.rho,
                                          self.depth, self.q0, self.interp_order)
        finally:
            os.chdir(cwd)
        _LIVE["instance"] = self
        return self

    # ---------------------------------------------------------------- calls
    def _input(self, p, O, v, w, a, alpha):
        return binding_input(self.q0, p, O, v, w, a, alpha)

    def calc_output(self, t, p, O, v=(0.0,) * 3, w=(0.0,) * 3, a=(0.0,) * 3, alpha=(0.0,) * 3):
        """Loads at time t for the PRP pose (p, O): force and moment about p (global axes, N and N m)."""
        pos, vel, acc, d = self._input(p, O, v, w, a, alpha)
        forces, out = self.lib.calc_output(t, pos, vel, acc)
        F = np.array(forces[0:3], float)
        M = np.array(forces[3:6], float) + np.cross(d, F)
        self.outputs = dict(zip(self.channels, out))
        self.force = (F, M)
        self.p = np.asarray(p, float)
        return F, M

    def update_states(self, t, t_next, p1, O1, v1=(0.0,) * 3, w1=(0.0,) * 3, a1=(0.0,) * 3, alpha1=(0.0,) * 3):
        """Advance MoorDyn from t to t_next with the input at t_next (the input at t is the previous call's)."""
        pos, vel, acc, _ = self._input(p1, O1, v1, w1, a1, alpha1)
        self.lib.update_states(t, t_next, pos, vel, acc)

    def raw_calc_output(self, t, pos, vel, acc):
        """The binding as it is, without ``binding_input`` (for the tests of addendum 2)."""
        forces, out = self.lib.calc_output(t, pos, vel, acc)
        self.outputs = dict(zip(self.channels, out))
        return np.array(forces, float)

    def raw_update_states(self, t, t_next, pos, vel, acc):
        self.lib.update_states(t, t_next, pos, vel, acc)

    def close(self):
        if self.lib is not None:
            self.lib.end()
            self.lib = None
        if _LIVE["instance"] is self:
            _LIVE["instance"] = None


class MoorDynFMooring:
    """MoorDyn-F with the interface of ``moordyn_mooring.MoorDynMooring`` (staggered explicit coupling, revision 4
    addendum 15): ``init(p, R)``, ``step(t, dt, p1, R1)``, ``loads(p)``, ``line_end_tensions()``, ``close()``.

    ``input_file``: the MoorDyn file with the coupled points in the body axes of the PRP (PRP at the origin at zero
    displacement). ``step`` passes the pose at t + dt and, unless given, the secant velocity over the step (what
    MoorDyn-C uses in ``MoorDynMooring``); the angular velocity from the relative rotation over the step."""

    def __init__(self, input_file, work_dir, dt, g=9.81, rho=1025.0, depth=220.0, fair_channels=None,
                 anchor_channels=None, precision="double"):
        self.md = MoorDynF(input_file, work_dir, dt, g=g, rho=rho, depth=depth, precision=precision)
        self.fair_channels = fair_channels
        self.anchor_channels = anchor_channels
        self.p_prev = None
        self.R_prev = None

    def init(self, p, R):
        p = np.asarray(p, float)
        R = np.asarray(R, float)
        q0 = np.concatenate([p, euler_zyx_from_dcm(R)])
        self.md.init(q0)
        F, M = self.md.calc_output(0.0, p, R)
        self.p_prev, self.R_prev = p, R
        return F, M

    def step(self, t, dt, p1, R1, v1=None, w1=None):
        p1, R1 = np.asarray(p1, float), np.asarray(R1, float)
        if v1 is None:
            v1 = (p1 - self.p_prev) / dt
        if w1 is None:
            # global rotation taking the previous body axes to the new ones: x_g1 = R1^T R_prev x_g0
            Q = R1.T @ self.R_prev
            c = max(-1.0, min(1.0, 0.5 * (np.trace(Q) - 1.0)))
            ang = math.acos(c)
            ax = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]])
            w1 = np.zeros(3) if ang < 1e-15 else ax * (ang / (2.0 * math.sin(ang))) / dt
        self.md.update_states(t, t + dt, p1, R1, v1, w1)
        F, M = self.md.calc_output(t + dt, p1, R1, v1, w1)
        self.p_prev, self.R_prev = p1, R1
        return F, M

    def loads(self, p):
        F, M = self.md.force
        return F, M + np.cross(self.md.p - np.asarray(p, float), F)

    def line_end_tensions(self):
        o = self.md.outputs
        fair = [o[c] for c in (self.fair_channels or [k for k in self.md.channels if k.upper().startswith("FAIRTEN")])]
        anch = [o[c] for c in (self.anchor_channels or [k for k in self.md.channels if k.upper().startswith("ANCHTEN")])]
        return fair, anch

    def close(self):
        self.md.close()
