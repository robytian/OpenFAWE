"""Frame conventions shared by our floating models (OF-0011; revision 6 addendum 32: moved here unchanged from
``coupled_buoy`` so that the product modules do not import the F-series verification code).

OpenFAST's inertial frame: z up, origin at the still-water level; DCM global to body; ZYX Euler angles as OpenFAST's
``EulerConstructZYX`` (NWTC_Num.f90).
"""
import math

import numpy as np


def euler_zyx_from_dcm(M):
    """Angles (x, y, z) whose DCM (global to body) is OpenFAST's ``EulerConstructZYX`` (NWTC_Num.f90 lines 1997-2036):
    M(1,3) = -sin y, M(2,3) = sin x cos y, M(3,3) = cos x cos y, M(1,2) = sin z cos y, M(1,1) = cos y cos z.
    (The matrix printed in the note at the top of pyOpenFAST's ``hydrodyn.py`` is not this one; it agrees with it only
    to first order in the angles - revision 4 addendum 13.)"""
    theta_y = -math.asin(max(-1.0, min(1.0, M[0][2])))
    theta_x = math.atan2(M[1][2], M[2][2])
    theta_z = math.atan2(M[0][1], M[0][0])
    return theta_x, theta_y, theta_z


def dcm_from_euler_zyx(tx, ty, tz):
    """OpenFAST's ``EulerConstructZYX`` (global to body), row by row."""
    cx, sx, cy, sy, cz, sz = math.cos(tx), math.sin(tx), math.cos(ty), math.sin(ty), math.cos(tz), math.sin(tz)
    return np.array([[cy * cz, sz * cy, -sy],
                     [sx * sy * cz - sz * cx, sx * sy * sz + cx * cz, sx * cy],
                     [sx * sz + sy * cx * cz, -sx * cz + sy * sz * cx, cx * cy]])


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
