"""SeaState through its own C binding (OpenFAST v5.0.0, ``modules/seastate/src/SeaState_C_Binding.f90``; OF-0011
revision 6 addendum 8, O-1c): the same SeaState input file as the SeaState driver reads, wave elevation and kinematics
anywhere (for display and for MoorDyn's water kinematics).

The binding keeps its data in module variables, so one instance per process. Its interface is single precision for
values (positions, elevations, velocities, output channels) and double for time. Signatures as in the Fortran source:

* ``SeaSt_C_PreInit(g, rho, depth, msl2swl: float; DebugLevel: int; OutVTKDir: char[1025]; WrVTK: int; WrVTK_DT:
  double; ErrStat: int*; ErrMsg: char[8197])``;
* ``SeaSt_C_Init(InputFile, OutRootName: char[1025]; TimeInterval, TMax, WaveTimeShift: double; NumChannels: int*;
  names, units: char[20 * 117 + 1]; ErrStat, ErrMsg)``;
* ``SeaSt_C_CalcOutput(t: double; values: float[NumChannels]; ErrStat, ErrMsg)`` - the SeaState output channels
  (``y%WriteOutput``) at time t, as the driver writes them;
* ``SeaSt_C_GetSurfElev(t: double; xy: float[2]; elev: float*; ...)``, ``SeaSt_C_GetFluidVelAcc(t: double; xyz:
  float[3]; vel, acc: float[3]; in_water: int*; ...)``, ``SeaSt_C_End(ErrStat, ErrMsg)``.
"""
import ctypes
from ctypes import POINTER, byref, c_char, c_double, c_float, c_int
from pathlib import Path

import numpy as np

from .openfast_libs import DEV_ROOT

LIBRARY = str(DEV_ROOT/"build-openfast-v5/modules/seastate/libseastate_c_binding.so")
INTF_STR_LEN = 1025
ERR_MSG_LEN = 8197
CHAN_LEN = 20
MAX_OUT_PTS = 117
_LIVE = []


def _cstr(text):
    b = str(text).encode()
    if len(b) >= INTF_STR_LEN:
        raise ValueError(f"string longer than {INTF_STR_LEN - 1} bytes: {text}")
    return ctypes.create_string_buffer(b, INTF_STR_LEN)


class SeaStateBinding:
    def __init__(self, library=LIBRARY):
        if _LIVE:
            raise RuntimeError("SeaState's binding holds module data: one instance per process")
        self.lib = lib = ctypes.CDLL(str(library))
        F, D, I = POINTER(c_float), c_double, POINTER(c_int)
        C = POINTER(c_char)
        lib.SeaSt_C_PreInit.argtypes = [POINTER(c_float)] * 4 + [POINTER(c_int), C, POINTER(c_int), POINTER(c_double),
                                                                  I, C]
        lib.SeaSt_C_Init.argtypes = [C, C, POINTER(D), POINTER(D), POINTER(D), I, C, C, I, C]
        lib.SeaSt_C_CalcOutput.argtypes = [POINTER(D), F, I, C]
        lib.SeaSt_C_GetSurfElev.argtypes = [POINTER(D), F, F, I, C]
        lib.SeaSt_C_GetFluidVelAcc.argtypes = [POINTER(D), F, F, F, I, I, C]
        lib.SeaSt_C_End.argtypes = [I, C]
        self.err = c_int(0)
        self.msg = ctypes.create_string_buffer(ERR_MSG_LEN)
        self.channels, self.units, self.n = [], [], 0
        _LIVE.append(self)

    def _check(self, what):
        if self.err.value >= 3:                         # ErrID_Severe / ErrID_Fatal
            raise RuntimeError(f"{what}: {self.msg.value.decode(errors='replace').strip()}")

    def init(self, input_file, out_root, dt, t_max, gravity, rho, depth, msl2swl=0.0, wave_time_shift=0.0):
        """PreInit then Init with the SeaState input file (by name); returns the output channel names."""
        self.lib.SeaSt_C_PreInit(byref(c_float(gravity)), byref(c_float(rho)), byref(c_float(depth)),
                                 byref(c_float(msl2swl)), byref(c_int(0)), _cstr(""), byref(c_int(0)),
                                 byref(c_double(0.0)), byref(self.err), self.msg)
        self._check("SeaSt_C_PreInit")
        n = c_int(0)
        names = ctypes.create_string_buffer(CHAN_LEN * MAX_OUT_PTS + 1)
        units = ctypes.create_string_buffer(CHAN_LEN * MAX_OUT_PTS + 1)
        Path(out_root).parent.mkdir(parents=True, exist_ok=True)
        self.lib.SeaSt_C_Init(_cstr(Path(input_file)), _cstr(out_root), byref(c_double(dt)), byref(c_double(t_max)),
                              byref(c_double(wave_time_shift)), byref(n), names, units, byref(self.err), self.msg)
        self._check("SeaSt_C_Init")
        self.n = n.value
        raw_n, raw_u = names.raw.decode(errors="replace"), units.raw.decode(errors="replace")
        self.channels = [raw_n[k * CHAN_LEN:(k + 1) * CHAN_LEN].strip() for k in range(self.n)]
        self.units = [raw_u[k * CHAN_LEN:(k + 1) * CHAN_LEN].strip() for k in range(self.n)]
        return self.channels

    def calc_output(self, t):
        out = (c_float * max(self.n, 1))()
        self.lib.SeaSt_C_CalcOutput(byref(c_double(t)), out, byref(self.err), self.msg)
        self._check("SeaSt_C_CalcOutput")
        return np.array(out[:self.n], dtype=np.float32)

    def surface_elevation(self, t, x, y):
        pos = (c_float * 2)(x, y)
        elev = c_float(0.0)
        self.lib.SeaSt_C_GetSurfElev(byref(c_double(t)), pos, byref(elev), byref(self.err), self.msg)
        self._check("SeaSt_C_GetSurfElev")
        return np.float32(elev.value)

    def velocity_acceleration(self, t, x, y, z):
        pos = (c_float * 3)(x, y, z)
        vel, acc, wet = (c_float * 3)(), (c_float * 3)(), c_int(0)
        self.lib.SeaSt_C_GetFluidVelAcc(byref(c_double(t)), pos, vel, acc, byref(wet), byref(self.err), self.msg)
        self._check("SeaSt_C_GetFluidVelAcc")
        return np.array(vel[:], np.float32), np.array(acc[:], np.float32), bool(wet.value)

    def end(self):
        self.lib.SeaSt_C_End(byref(self.err), self.msg)
        if self in _LIVE:
            _LIVE.remove(self)
        self._check("SeaSt_C_End")
