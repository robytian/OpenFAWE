"""Makani's spar buoy, sea and simplified mooring in Python (OF-0011 F1a, the reference model R-M).

A reproduction of Makani's ``sim/models/rigid_bodies/buoy.cc`` and ``sim/models/sea.cc`` (snapshot 1d66923,
Apache-2.0) with the parameters Makani's own configuration gives at the offshore test site (``params_norway.json``
written by ``docs/tasks/OF-0011-floating20261105/f1a_reference/gen_sub_params.py``). It is checked against Makani's
C++ compiled unchanged (OF-0011 revision 3, criteria A1-A3).

Written to follow the C++ operation by operation - the same order of floating-point operations and the same libm
functions (``math``, scalar, not numpy's vectorised transcendental functions, whose results may differ in the last
bit; ``hypot`` from libm through ctypes, see ``_libm_hypot``) - so that the values agree bit for bit. Makani's behaviour is kept as it is, including what looks like errors;
they are listed in ``MAKANI_AS_IS`` and reported, not corrected:

* the integration of the spectrum over each frequency band (``TrapzIntegral``) adds the first sample three times
  (its loop starts at j = 0);
* the "A12" block used for the hydrodynamic Coriolis matrix is the lower-left block of the added mass, i.e. Fossen's
  A21; for this added mass the coupling block is antisymmetric, so the sign of that coupling is reversed;
* the translational acceleration is [M + A]^-1 F without the gyroscopic and Coriolis terms (those enter the angular
  acceleration only).

The wave phases come from ``std::mt19937`` seeded with ``std::hash<std::string>`` of the model name, which the C++
standard library implementation defines; they are not physics, so they are taken from the C++ export
(``reference_driver components``). The 6x6 linear solve is Makani's own ``MatVecLeftDivide`` (GSL's QR with column
pivoting) when a Makani library is given (``solver``), else ``numpy.linalg.solve``.

State vector (as Makani's ``Buoy``): q (4, ground to vessel), omega (3, vessel frame), Xg of the centre of mass (3),
Vg of the centre of mass (3). The ground frame heading is 0 at the offshore site, so the ground frame coincides with
Makani's NED root frame and the frame transforms reduce to the operations below (checked: ``heading == 0`` is
required here).
"""
import ctypes
import ctypes.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

def _libm_hypot():
    """glibc's hypot, which Makani's C calls; CPython's ``math.hypot`` is its own implementation and differs from it
    in the last bit for about 1 in 8 000 argument pairs (checked on the cloud machine). Falls back to ``math.hypot``."""
    try:
        f = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6").hypot
        f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double, ctypes.c_double]
        return f, "libm"
    except (OSError, AttributeError):
        return math.hypot, "math"


PI = math.pi
DBL_EPSILON = 2.220446049250313e-16
DBL_MIN = 2.2250738585072014e-308
N_SEGMENTS = 10                                      # buoy.cc line 769
HYPOT, HYPOT_SOURCE = _libm_hypot()
MAKANI_AS_IS = ("trapz-first-sample-thrice", "added-mass-coupling-block-transposed", "translational-acceleration-without-gyroscopic-terms")


# ----- c_math, operation by operation ---------------------------------------------------------------------------------
def saturate(x, low, high):
    return min(max(x, low), high) if not (math.isnan(x)) else x       # fmin(fmax(x, low), high); NaN never reaches here


def sign(x):
    return (0.0 < x) - (x < 0.0)


def acos_sat(x):
    return math.acos(min(max(x, -1.0), 1.0))


def square(x):
    return x * x


def third_power(x):
    return x * x * x


def fourth_power(x):
    x *= x
    x *= x
    return x


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def mult(a, b):
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    return HYPOT(a[0], HYPOT(a[1], a[2]))


def xy_norm(a):
    return HYPOT(a[0], a[1])


def normalize(a):
    v_max = max(abs(a[0]), max(abs(a[1]), abs(a[2])))
    if v_max > 0.0:
        denom = math.sqrt((a[0] / v_max) * (a[0] / v_max) + (a[1] / v_max) * (a[1] / v_max) + (a[2] / v_max) * (a[2] / v_max))
        return ((a[0] / v_max) / denom, (a[1] / v_max) / denom, (a[2] / v_max) / denom)
    return (0.0, 0.0, 0.0)


def mat_vec(m, v):                                    # Mat3Vec3Mult
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def mat_t_vec(m, v):                                  # Mat3TransVec3Mult
    return (m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2])


def skew(v):                                          # Mat3Cross
    return ((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0))


def quat_mod(q):
    return HYPOT(HYPOT(q[0], q[1]), HYPOT(q[2], q[3]))


def quat_to_dcm(q):
    m = quat_mod(q)
    if m == 0.0 or not math.isfinite(m) or not math.isfinite(1.0 / m):
        raise ValueError("quaternion not normalizable in the typical branch of QuatNormalize")
    inv = 1.0 / m                                                   # QuatNormalize: QuatScale(q, 1.0 / quat_mod)
    q0, q1, q2, q3 = inv * q[0], inv * q[1], inv * q[2], inv * q[3]
    return ((q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)),
            (2.0 * (q1 * q2 - q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 + q0 * q1)),
            (2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3))


def quat_multiply(q, r):
    return (q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3],
            q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
            q[0] * r[2] + q[2] * r[0] + q[3] * r[1] - q[1] * r[3],
            q[0] * r[3] + q[3] * r[0] + q[1] * r[2] - q[2] * r[1])


def signed_angle(a, b, n):                            # SignedAngleBetweenVectors
    a_n, b_n, n_n = normalize(a), normalize(b), normalize(n)
    angle = acos_sat(dot(a_n, b_n))
    return angle * sign(dot(n_n, cross(a_n, b_n)))


def mix(x0, x1, c):
    c_sat = saturate(c, 0.0, 1.0)
    return (1.0 - c_sat) * x0 + c_sat * x1


def crossfade(y0, y1, x, x_low, x_high):
    return mix(y0, y1, (x - x_low) / max(x_high - x_low, DBL_MIN))


def mat_mult(a, b):                                   # MatArrGemm, alpha = 1, beta = 0
    n, m, p = len(a), len(b), len(b[0])
    out = []
    for i in range(n):
        row = []
        for j in range(p):
            s = 0.0
            for k in range(m):
                s += a[i][k] * b[k][j]
            row.append(1.0 * s)
        out.append(row)
    return out


def mat_vec_n(a, v):
    out = []
    for i in range(len(a)):
        s = 0.0
        for k in range(len(v)):
            s += a[i][k] * v[k]
        out.append(1.0 * s)
    return out


# ----- the linear solve -----------------------------------------------------------------------------------------------
class _Vec(ctypes.Structure):
    _fields_ = [("length", ctypes.c_int32), ("d", ctypes.POINTER(ctypes.c_double)), ("variable_len", ctypes.c_int32),
                ("max_length", ctypes.c_int32)]


class _Mat(ctypes.Structure):
    _fields_ = [("nr", ctypes.c_int32), ("nc", ctypes.c_int32), ("d", ctypes.POINTER(ctypes.c_double)),
                ("variable_dim", ctypes.c_int32), ("max_size", ctypes.c_int32)]


class MakaniSolver:
    """Makani's ``MatVecLeftDivide`` (common/c_math/linalg.c: GSL QR with column pivoting) from a Makani library."""

    def __init__(self, library):
        self.library = str(library)
        self._lib = ctypes.CDLL(self.library)
        self._f = self._lib.MatVecLeftDivide
        self._f.argtypes = [ctypes.POINTER(_Mat), ctypes.POINTER(_Vec), ctypes.POINTER(_Vec)]
        self._f.restype = ctypes.c_int32

    def __call__(self, a, b):
        n = len(b)
        ad = (ctypes.c_double * (n * n))(*[a[i][j] for i in range(n) for j in range(n)])
        bd = (ctypes.c_double * n)(*b)
        xd = (ctypes.c_double * n)()
        m = _Mat(n, n, ctypes.cast(ad, ctypes.POINTER(ctypes.c_double)), 0, n * n)
        bv = _Vec(n, ctypes.cast(bd, ctypes.POINTER(ctypes.c_double)), 0, n)
        xv = _Vec(n, ctypes.cast(xd, ctypes.POINTER(ctypes.c_double)), 0, n)
        err = self._f(ctypes.byref(m), ctypes.byref(bv), ctypes.byref(xv))
        if err:
            raise ArithmeticError(f"MatVecLeftDivide error {err}")
        return [xd[i] for i in range(n)]


def numpy_solver(a, b):
    return list(np.linalg.solve(np.array(a, float), np.array(b, float)))


# ----- parameters and the sea -----------------------------------------------------------------------------------------
@dataclass
class Params:
    mass: float
    inertia: tuple
    cm: tuple
    bottom_z_v: float
    top_z_v: float
    spar_height: float
    spar_diameter: float
    g: float
    g_g: tuple
    heading: float
    hydro: dict
    mooring: dict
    msl_pos_z_g: float
    sea: dict

    @classmethod
    def from_json(cls, path):
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        system, sim = p["system"], p["sim"]
        buoy, buoy_sim = system["buoy"], sim["buoy_sim"]
        if system["ground_frame"]["heading"] != 0.0:
            raise ValueError("the reproduction assumes the ground frame heading 0 (offshore site)")
        mass_unc = buoy_sim["mass_prop_uncertainties"]
        mass = buoy["mass"] * mass_unc["mass_scale"]                         # ManageUncertainties
        cm = tuple(c + o for o, c in zip(mass_unc["center_of_mass_offset"], buoy["center_of_mass_pos"]))
        s = mass_unc["moment_of_inertia_scale"]
        inertia = tuple(tuple(buoy["inertia_tensor"]["d"][i][j] * math.sqrt(max(s[i] * s[j], 0.0)) for j in range(3))
                        for i in range(3))
        h, hu = buoy_sim["hydrodynamics"], buoy_sim["hydrodynamics"]["uncertainties"]
        hydro = dict(torsional_damping=(h["torsional_damping_x"] * hu["torsional_damping_x_scale"],
                                        h["torsional_damping_y"] * hu["torsional_damping_y_scale"],
                                        h["torsional_damping_z"] * hu["torsional_damping_z_scale"]),
                     buoyancy_damping_coeff=h["buoyancy_damping_coeff"] * hu["buoyancy_damping_coeff_scale"],
                     Cd=h["Cd"], Ca=h["Ca"] * hu["Ca_scale"], Dh=h["Dh"] * hu["Dh_scale"], ki=h["ki"] * hu["ki_scale"])
        m, mu = buoy_sim["mooring_lines"], buoy_sim["mooring_lines"]["uncertainties"]
        yaw_eq = m["yaw_equilibrium_heading"] + mu["yaw_equilibrium_heading_delta"] * (PI / 180.0)
        wrap0 = math.fmod(yaw_eq - (-PI), PI - (-PI))
        yaw_eq = wrap0 + (-PI) if wrap0 >= 0.0 else wrap0 + PI
        mooring = dict(yaw_equilibrium_heading=yaw_eq,
                       torsional_stiffness_z=m["torsional_stiffness_z"] * mu["torsional_stiffness_z_scale"],
                       attach_v=(m["mooring_attach_v"][0] + mu["mooring_attach_pos_x_delta"],
                                 m["mooring_attach_v"][1] + mu["mooring_attach_pos_y_delta"],
                                 m["mooring_attach_v"][2] + mu["mooring_attach_pos_z_delta"]),
                       kt0=m["kt0"] * mu["kt0_scale"], kt1=m["kt1"] * mu["kt1_scale"], ct=m["ct"] * mu["ct_scale"])
        return cls(mass=mass, inertia=inertia, cm=cm, bottom_z_v=buoy["bottom_deck_pos_z_v"], top_z_v=buoy["top_deck_pos_z_v"],
                   spar_height=buoy["spar_height"], spar_diameter=buoy["spar_diameter"], g=system["phys"]["g"],
                   g_g=tuple(system["phys"]["g_g"]), heading=0.0, hydro=hydro, mooring=mooring,
                   msl_pos_z_g=buoy_sim["msl_pos_z_g"], sea=dict(sim["sea_sim"]))


def jonswap(sea, w):
    tp, hs, gamma = sea["peak_period"], sea["significant_height"], sea["gamma"]
    wp = 2.0 * PI / tp
    sigma_w = 0.07 if w < wp else 0.09
    if gamma <= 0:
        if tp / math.sqrt(hs) <= 3.6:
            gamma = 5
        elif tp / math.sqrt(hs) <= 5:
            gamma = math.exp(5.75 - 1.15 * tp / math.sqrt(hs))
        else:
            gamma = 1.0
    return ((1.0 - 0.287 * math.log(gamma)) * 5.0 / 16.0 * square(hs) * fourth_power(wp / w) / w
            * math.exp(-5.0 / 4.0 * fourth_power(wp / w))
            * math.pow(gamma, math.exp(-0.5 * (square(w - wp) / square(sigma_w * wp)))))


def trapz(sea, x_start, x_end, n_samples):
    x_spacing = (x_end - x_start) / n_samples
    integral = jonswap(sea, x_start) + jonswap(sea, x_end)
    for j in range(n_samples):                         # from j = 0, as Makani (the first sample counts three times)
        x_sample = x_start + j * x_spacing
        integral += 2.0 * jonswap(sea, x_sample)
    return (x_spacing / 2.0) * integral


def newton(f, df, x0, x_min, x_max, f_tol, max_iter):     # common/c_math/optim.c
    x = saturate(x0, x_min, x_max)
    for i in range(max_iter):
        f_value = f(x)
        if abs(f_value) < f_tol:
            break
        df_value = df(x)
        sign_df = (1 if i % 2 == 0 else -1) if abs(df_value) < DBL_EPSILON else sign(df_value)
        x_step = sign_df * f_value / max(abs(df_value), DBL_EPSILON)
        x_step = sign(x_step) * max(abs(x_step), abs(x) * DBL_EPSILON)
        x_step = sign(x_step) * min(abs(x_step), (x_max - x_min) / 2.0)
        x = saturate(x - x_step, x_min, x_max)
    return x


def wave_components(sea, g):
    """Frequencies, amplitudes and wave numbers as Sea::Init computes them (the phases are not drawn here)."""
    n = sea["number_of_waves"]
    if not sea["use_waves"]:
        return [0.0] * n, [0.0] * n, [0.0] * n
    w, H, c = [0.0] * n, [0.0] * n, [0.0] * n
    dw = sea["initial_frequency_sampling_delta"]
    w[0] = sea["initial_frequency"]
    H[0] = math.sqrt(2.0 * trapz(sea, w[0] - 0.5 * dw, w[0] + 0.5 * dw, 100))
    c[0] = square(w[0]) / g
    w0, wc, dw0 = sea["initial_frequency"], sea["cutoff_frequency"], sea["initial_frequency_sampling_delta"]

    def f(kw):
        return (wc - w0) / dw0 - (math.pow(kw, n - 1) - 1) / (kw - 1)

    def df(kw):
        return (math.pow(kw, n - 1) - 1) / square(kw - 1) - math.pow(kw, n - 2) * (n - 1) / (kw - 1)
    kw = newton(f, df, 1.1, 1, 2, 1e-6, 10)
    for i in range(1, n):
        w[i] = w[i - 1] + dw
        w_start = w[i] - 0.5 * dw
        w_end = w[i] + 0.5 * dw
        H[i] = math.sqrt(2.0 * trapz(sea, w_start, w_end, 100))
        dw = dw * kw
        c[i] = square(w[i]) / g
    return w, H, c


@dataclass
class Sea:
    params: Params
    w: list
    H: list
    c: list
    phi: list
    use_waves: bool = True
    heading_g: float = field(init=False)

    def __post_init__(self):
        self.heading_g = self.params.sea["wave_heading_ned"] - self.params.heading
        self._cos_h, self._sin_h = math.cos(self.heading_g), math.sin(self.heading_g)

    def wave_height(self, t, x, y):
        if not self.use_waves:
            return 0.0
        xy = x * math.cos(self.heading_g) + y * math.sin(self.heading_g)
        h = 0
        for wi, Hi, ci, pi in zip(self.w, self.H, self.c, self.phi):
            h += Hi * math.cos(wi * t - ci * xy + pi)
        return h

    def elevation(self, t, x, y):
        return self.params.msl_pos_z_g - self.wave_height(t, x, y)

    def kinematics(self, t, pos):
        if not self.use_waves:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        x, y = pos[0], pos[1]
        z = self.params.msl_pos_z_g - pos[2]
        if self.elevation(t, x, y) > pos[2]:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        xy = x * self._cos_h + y * self._sin_h
        u = w_ = u_dot = w_dot = 0.0
        for wi, Hi, ci, pi in zip(self.w, self.H, self.c, self.phi):
            phase = wi * t - ci * xy + pi
            cos_phase, sin_phase = math.cos(phase), math.sin(phase)
            e = 1.0 if z > 0.0 else math.exp(ci * z)
            u += wi * Hi * e * cos_phase
            w_ -= wi * Hi * e * sin_phase
            u_dot -= square(wi) * Hi * e * sin_phase
            w_dot -= square(wi) * Hi * e * cos_phase
        return (u * self._cos_h, u * self._sin_h, -w_), (u_dot * self._cos_h, u_dot * self._sin_h, -w_dot)


# ----- the buoy -------------------------------------------------------------------------------------------------------
class Buoy:
    def __init__(self, params, sea, solver=numpy_solver):
        self.p, self.sea, self.solver = params, sea, solver
        self.water_density = params.sea["water_density"]

    def evaluate(self, t, x, tether=None):
        """Derivative of the 13 states and the published terms at time t, as Makani's simulator evaluates the model
        (connections at t, then CalcDeriv). ``tether``: (force_g, moment_g, pos_g) or None (zero)."""
        p, sea, rho = self.p, self.sea, self.water_density
        q, omega, Xcm, Vcm = tuple(x[0:4]), tuple(x[4:7]), tuple(x[7:10]), tuple(x[10:13])
        qn = abs(quat_mod(q) - 1.0)
        if qn > 1e-3:
            raise ValueError("|QuatMod(q) - 1.0| too large")
        R = quat_to_dcm(q)                                                   # dcm_g2v
        # UpdateDerivedPositionAndAttitudeStates
        Xg = sub(Xcm, mat_t_vec(R, p.cm))
        Vv_cm = mat_vec(R, Vcm)
        Vv = sub(Vv_cm, cross(omega, p.cm))
        Vg = mat_t_vec(R, Vv)
        omega_g = mat_t_vec(R, omega)
        wet_height, wet_volume, bc_v, wl_v = self.wet_geometry(t, R, Xg)
        # UpdateForceMoments -> GetExternalForceMoment (all at the vessel origin, vessel frame)
        fm_hydro = self._hydro(t, R, Xg, Vg, omega, Vcm, wet_volume, wet_height, bc_v, wl_v)
        if tether is None:
            tether = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        tf, tm, tp = tether
        t_moment_g = add(tm, cross(tf, sub(Xg, tp)))                         # ForceMomentPosRef to Xg
        fm_tether = (mat_vec(R, tf), mat_vec(R, t_moment_g))
        neg_cm = scale(p.cm, -1.0)
        grav_v = mat_vec(R, scale(p.g_g, p.mass))
        fm_gravity = (grav_v, add((0.0, 0.0, 0.0), cross(grav_v, neg_cm)))
        fm_mooring, yaw_from_eq = self._mooring(R, Xg, Vg, omega_g)
        f1 = (add(fm_hydro[0], fm_tether[0]), add(fm_hydro[1], fm_tether[1]))
        f2 = (add(f1[0], fm_gravity[0]), add(f1[1], fm_gravity[1]))
        fm_total = (add(f2[0], fm_mooring[0]), add(f2[1], fm_mooring[1]))
        # CalcDerivHelper
        q_omega = (0.0, 0.5 * omega[0], 0.5 * omega[1], 0.5 * omega[2])
        dq_phys = quat_multiply(q, q_omega)
        k = 1.0 * (1.0 - (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
        dq = tuple(a + b for a, b in zip(dq_phys, (q[0] * k, q[1] * k, q[2] * k, q[3] * k)))
        disp_v = mat_vec(R, sub(Xcm, Xg))
        F_cm = (fm_total[0], add(fm_total[1], cross(fm_total[0], disp_v)))
        D = p.spar_diameter
        b = norm(sub(bc_v, p.cm))
        Iadd = rho * wet_volume * (b * b + D * D / 16.0 + wet_height * wet_height / 12.0)
        Ca = p.hydro["Ca"]
        A = [[0.0] * 6 for _ in range(6)]
        A[0][0] = Ca * rho * wet_volume
        A[1][1] = Ca * rho * wet_volume
        A[2][2] = Ca / 12.0 * rho * PI * third_power(p.hydro["Dh"])
        A[3][3] = Ca * p.hydro["ki"] * Iadd
        A[4][4] = Ca * p.hydro["ki"] * Iadd
        A[0][4] = -b * Ca * rho * wet_volume
        A[4][0] = -b * Ca * rho * wet_volume
        A[1][3] = b * Ca * rho * wet_volume
        A[3][1] = b * Ca * rho * wet_volume
        M = [[0.0] * 6 for _ in range(6)]
        for i in range(3):
            M[i][i] = p.mass
            for j in range(3):
                M[3 + i][3 + j] = p.inertia[i][j]
        total = [[M[i][j] + A[i][j] for j in range(6)] for i in range(6)]
        F = [F_cm[0][0], F_cm[0][1], F_cm[0][2], F_cm[1][0], F_cm[1][1], F_cm[1][2]]
        vel = [Vv_cm[0], Vv_cm[1], Vv_cm[2], omega[0], omega[1], omega[2]]
        S = [[0.0] * 6 for _ in range(6)]
        sk = skew(omega)
        for i in range(3):
            for j in range(3):
                S[i][j] = sk[i][j]
                S[3 + i][3 + j] = sk[i][j]
        A11 = [row[0:3] for row in A[0:3]]
        A12 = [row[0:3] for row in A[3:6]]                       # Makani: MatSubmatSet(&added_mass, 3, 0, ...) (as is)
        A21 = [row[3:6] for row in A[0:3]]
        A22 = [row[3:6] for row in A[3:6]]
        ca12 = scale(add(mat_vec(A11, Vv_cm), mat_vec(A12, omega)), -1.0)
        ca22 = scale(add(mat_vec(A21, Vv_cm), mat_vec(A22, omega)), -1.0)
        CA = [[0.0] * 6 for _ in range(6)]
        s12, s22 = skew(ca12), skew(ca22)
        for i in range(3):
            for j in range(3):
                CA[i][3 + j] = s12[i][j]
                CA[3 + i][j] = s12[i][j]
                CA[3 + i][3 + j] = s22[i][j]
        gyro = mat_mult(S, M)
        total_gyro = [[gyro[i][j] + CA[i][j] for j in range(6)] for i in range(6)]
        gyro_force = mat_vec_n(total_gyro, vel)
        F_tot = [F[i] - gyro_force[i] for i in range(6)]
        acc_v = self.solver(total, F_tot)
        domega = (acc_v[3], acc_v[4], acc_v[5])
        acc_i = self.solver(total, F)
        dVcm = mat_t_vec(R, (acc_i[0], acc_i[1], acc_i[2]))
        dx = list(dq) + list(domega) + list(Vcm) + list(dVcm)
        published = dict(fm_hydro=fm_hydro, fm_tether=fm_tether, fm_gravity=fm_gravity, fm_mooring=fm_mooring,
                         fm_total=fm_total, wet_height=wet_height, wet_volume=wet_volume, water_line_pos_z_v=wl_v[2],
                         yaw_angle_from_eq=yaw_from_eq)
        return dx, published

    def wet_geometry(self, t, R, Xg):
        """Buoy::UpdateWetVolume: wet height and volume, buoyancy centre and water line in the vessel frame (the water
        level taken at the one point on the axis where the water line is at rest)."""
        p, sea, rho = self.p, self.sea, self.water_density
        bottom_g = add(mat_t_vec(R, (0.0, 0.0, p.bottom_z_v)), Xg)
        top_g = add(mat_t_vec(R, (0.0, 0.0, p.top_z_v)), Xg)
        rest_wet_height = p.mass / PI / square(p.spar_diameter / 2.0) / rho
        b2t = normalize(sub(top_g, bottom_g))
        rest_line = (1.0 * bottom_g[0] + rest_wet_height * b2t[0], 1.0 * bottom_g[1] + rest_wet_height * b2t[1],
                     1.0 * bottom_g[2] + rest_wet_height * b2t[2])
        water_level = sea.elevation(t, rest_line[0], rest_line[1])
        normal, plane = (0.0, 0.0, -1.0), (0.0, 0.0, water_level)
        unit = normalize(sub(top_g, bottom_g))
        l_dot_n = dot(unit, normal)
        if abs(l_dot_n) < 1e-10:
            wet_height, bc_v, wl_v = p.spar_height, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        else:
            d = dot(sub(plane, bottom_g), normal) / l_dot_n
            intersect = add(scale(unit, d), bottom_g)
            wet_height = norm(sub(intersect, bottom_g))
            bc_g = add(bottom_g, scale(unit, wet_height / 2.0))
            bc_v = mat_vec(R, sub(bc_g, Xg))
            wl_v = mat_vec(R, sub(intersect, Xg))
        wet_volume = PI * square(p.spar_diameter / 2.0) * wet_height
        return wet_height, wet_volume, bc_v, wl_v

    def damping_loads(self, R, omega, Vcm, bc_v):
        """Makani's quadratic damping at the vessel origin, vessel frame: the heave term (added to the buoyancy force
        at the buoyancy centre) and the torsional term (buoy.cc lines 612-623 and 740-742)."""
        p = self.p
        damp_v = mat_vec(R, (0.0, 0.0, -p.hydro["buoyancy_damping_coeff"] * Vcm[2] * abs(Vcm[2])))
        on = xy_norm(omega)
        moment = mult((on, on, abs(omega[2])), mult(p.hydro["torsional_damping"], omega))
        return damp_v, add(cross(damp_v, scale(bc_v, -1.0)), moment)

    def _hydro(self, t, R, Xg, Vg, omega, Vcm, wet_volume, wet_height, bc_v, wl_v):
        p, rho = self.p, self.water_density
        buoy_g = scale(p.g_g, -rho * wet_volume)                            # GetBuoyancyForce
        damp_g = (0.0, 0.0, -p.hydro["buoyancy_damping_coeff"] * Vcm[2] * abs(Vcm[2]))
        buoy_g = add(buoy_g, damp_g)
        fb_v = mat_vec(R, buoy_g)
        fb_origin = (fb_v, add((0.0, 0.0, 0.0), cross(fb_v, scale(bc_v, -1.0))))
        on = xy_norm(omega)
        omega_abs = (on, on, abs(omega[2]))
        damp_m = mult(omega_abs, mult(p.hydro["torsional_damping"], omega))
        fm_damping = ((0.0, 0.0, 0.0), damp_m)
        fm_wave = self._wave(t, R, Xg, Vg, omega, wet_height, wl_v)
        h1 = (add(fb_origin[0], fm_damping[0]), add(fb_origin[1], fm_damping[1]))
        return (add(h1[0], fm_wave[0]), add(h1[1], fm_wave[1]))

    def _wave(self, t, R, Xg, Vg, omega, wet_height, wl_v):
        p, rho = self.p, self.water_density
        force, moment = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        water_line_g = add(Xg, mat_t_vec(R, wl_v))
        bottom_g = add(Xg, mat_t_vec(R, (0.0, 0.0, p.bottom_z_v)))
        axial = normalize(sub(water_line_g, bottom_g))
        seg_h = wet_height / N_SEGMENTS
        seg_area = PI * square(p.spar_diameter / 2.0)
        for i in range(N_SEGMENTS):
            rel = i / N_SEGMENTS + 1.0 / 2.0 / N_SEGMENTS
            centre = tuple(crossfade(bottom_g[k], water_line_g[k], rel, 0.0, 1.0) for k in range(3))
            fluid_vel, fluid_acc = self.sea.kinematics(t, centre)
            perp_acc = sub(fluid_acc, scale(axial, dot(fluid_acc, axial)))
            o2s_v = mat_vec(R, sub(centre, Xg))
            vel_seg_g = add(Vg, mat_t_vec(R, cross(omega, o2s_v)))
            rel_vel = sub(fluid_vel, vel_seg_g)
            perp_rel = sub(rel_vel, scale(axial, dot(rel_vel, axial)))
            inertial = scale(perp_acc, rho * seg_h * seg_area * (1.0 + p.hydro["Ca"]))
            drag = scale(perp_rel, 0.5 * rho * seg_h * p.spar_diameter * p.hydro["Cd"] * norm(perp_rel))
            f_v = mat_vec(R, add(inertial, drag))
            c2o_v = mat_vec(R, sub(Xg, centre))
            seg_moment = add((0.0, 0.0, 0.0), cross(f_v, c2o_v))
            force, moment = add(f_v, force), add(seg_moment, moment)
        return force, moment

    def _mooring(self, R, Xg, Vg, omega_g):
        p, m = self.p, self.p.mooring
        offset_root = mat_t_vec(R, m["attach_v"])                          # vessel RotateToRoot
        X_attach = add(offset_root, Xg)                                     # InversePoseTransform: R^T r + Xg
        V_attach = add(add(mat_t_vec(R, (0.0, 0.0, 0.0)), Vg), cross(omega_g, offset_root))
        kt = m["kt0"] + m["kt1"] * xy_norm(X_attach)
        restore = scale(X_attach, -kt)
        restore = (restore[0], restore[1], 0.0)
        damp = scale(V_attach, -m["ct"] * xy_norm(V_attach))
        damp = (damp[0], damp[1], 0.0)
        forward_g = mat_t_vec(R, (1.0, 0.0, 0.0))
        forward_h = (forward_g[0], forward_g[1], 0.0)
        eq_ned = (math.cos(m["yaw_equilibrium_heading"]), math.sin(m["yaw_equilibrium_heading"]), 0.0)
        h = p.heading
        dcm_ned2g = ((math.cos(h), math.sin(h), 0.0), (-math.sin(h), math.cos(h), 0.0), (0.0, 0.0, 1.0))
        eq_g = mat_vec(dcm_ned2g, eq_ned)
        yaw = signed_angle(forward_h, eq_g, (0.0, 0.0, -1.0))
        moment_axial = mult((0.0, 0.0, m["torsional_stiffness_z"]), (0.0, 0.0, -yaw))
        total_g = add(restore, damp)
        f_v = mat_vec(R, total_g)
        neg_attach = scale(m["attach_v"], -1.0)
        return (f_v, add(moment_axial, cross(f_v, neg_attach))), yaw


def rk4(buoy, x0, dt, steps, every=1, t0=0.0):
    """Fixed-step classical RK4, the same scheme as ``reference_driver rk4`` (time t = s * dt)."""
    x = list(x0)
    out = []
    n = len(x)
    for s in range(steps + 1):
        t = t0 + s * dt if t0 else s * dt
        if s % every == 0:
            out.append((t, list(x)))
        if s == steps:
            break
        k1, _ = buoy.evaluate(t, x)
        y = [x[i] + 0.5 * dt * k1[i] for i in range(n)]
        k2, _ = buoy.evaluate(t + 0.5 * dt, y)
        y = [x[i] + 0.5 * dt * k2[i] for i in range(n)]
        k3, _ = buoy.evaluate(t + 0.5 * dt, y)
        y = [x[i] + dt * k3[i] for i in range(n)]
        k4, _ = buoy.evaluate(t + dt, y)
        x = [x[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
    return out


def load(params_json, components_json, solver=numpy_solver, still_water=False):
    """The buoy and sea of a reference export: parameters from ``params_norway.json``; frequencies, amplitudes and wave
    numbers computed here; phases from the C++ ``components`` export (``still_water`` gives Makani's use_waves = false)."""
    params = Params.from_json(params_json)
    comp = json.loads(Path(components_json).read_text(encoding="utf-8"))
    sea_p = dict(params.sea, use_waves=params.sea["use_waves"] and not still_water)
    w, H, c = wave_components(sea_p, params.g)
    sea = Sea(params, w, H, c, list(comp["phi_i"]) if sea_p["use_waves"] else [0.0] * len(w), use_waves=sea_p["use_waves"])
    return Buoy(params, sea, solver), sea, comp
