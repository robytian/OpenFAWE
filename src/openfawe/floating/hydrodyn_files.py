"""HydroDyn and SeaState from OpenFAST input files, unchanged (OF-0011 revision 6, O-1a).

The same library and Python interface as ``hydrodyn_spar`` (OpenFAST v5.0.0 ``libhydrodyn_c_binding.so`` through
pyOpenFAST ``HydroDynLib``, Apache-2.0), but the SeaState and HydroDyn input files are given by name: HydroDyn and
SeaState open and read them themselves (``HD_InputFilePassed = 0``, ``SeaSt_InputFilePassed = 0`` in
``HydroDyn_C_Init``), so relative paths inside them (potential-flow files, wave files) resolve as in OpenFAST, against
the directory of the file that names them.

The environment (gravity, water density, water depth, MSL2SWL) is what OpenFAST takes from the .fst file's
ENVIRONMENTAL CONDITIONS; ``read_fst_environment`` reads it from an .fst file. The platform reference point is given
as the initial node pose [x, y, z, Rx, Ry, Rz] (ZYX Euler angles of ``EulerConstructZYX``), as in ``hydrodyn_spar``.

The interface is single precision (``c_float``), as in F1b-V; the hydrodynamic loads are smooth functions of the
motion, so the rounding enters at about 1e-7 of the loads (F1b-V: within 1e-6).
"""
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .openfast_libs import HYDRODYN_LIBRARY, PYOPENFAST, _ErrorLevel

_LIVE = {}            # library file (real path) -> its live instance (OF-0011 rev 6 add 86: one per library file)


def read_fst_environment(path):
    """Gravity, WtrDens, WtrDpth and MSL2SWL from an OpenFAST v5 .fst file (value first, then the name, as OpenFAST
    reads them)."""
    want = {"gravity": "Gravity", "rho": "WtrDens", "depth": "WtrDpth", "msl2swl": "MSL2SWL"}
    found = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            for key, name in want.items():
                if parts[1] == name and key not in found:
                    found[key] = float(parts[0].replace("d", "e").replace("D", "e"))
    missing = [want[k] for k in want if k not in found]
    if missing:
        raise ValueError(f"{path}: {', '.join(missing)} not found")
    return found


@dataclass
class HydroDynFiles:
    """HydroDyn + SeaState for one rigid platform from OpenFAST input files. ``prp``: initial PRP pose."""
    seastate_file: str
    hydrodyn_file: str
    prp: tuple
    dt: float = 0.01
    t_max: float = 600.0
    gravity: float = 9.80665
    rho: float = 1025.0
    depth: float = 200.0
    msl2swl: float = 0.0
    ptfm_ref_xy: tuple = (0.0, 0.0)
    out_root: str = "openfawe_hd"
    library: str = HYDRODYN_LIBRARY
    lib: object = field(init=False, default=None)

    def __post_init__(self):
        self._key = os.path.realpath(self.library)
        if _LIVE.get(self._key) is not None:
            raise RuntimeError("one HydroDyn instance per library file and process: the C binding keeps its data at "
                               "module level (a copy of the library at another path gives a separate instance)")
        if PYOPENFAST not in sys.path:
            sys.path.insert(0, PYOPENFAST)
        from pyOpenFAST.hydrodyn import HydroDynLib
        self.lib = HydroDynLib(self.library)
        self.lib.abort_error_level = _ErrorLevel(4)
        self.lib.seastate_inputs_passed_as_string = False
        self.lib.hydrodyn_inputs_passed_as_string = False
        self.lib.gravity = self.gravity
        self.lib.defWtrDens = self.rho
        self.lib.defWtrDpth = self.depth
        self.lib.defMSL2SWL = self.msl2swl
        self.lib.ptfmRefPt_x = float(self.ptfm_ref_xy[0])
        self.lib.ptfmRefPt_y = float(self.ptfm_ref_xy[1])
        self.lib.numNodePts = 1
        self.lib.initNodePos = np.array([list(self.prp)], dtype=float)
        self.lib.dt = self.dt
        self.lib.tmax = self.t_max
        self.lib.t_start = 0.0
        self.lib.InterpOrder = 1
        self.lib.outRootName = self.out_root
        seastate, hydrodyn = Path(self.seastate_file).resolve(), Path(self.hydrodyn_file).resolve()
        if str(seastate).isascii() and str(hydrodyn).isascii() and str(self.out_root).isascii():
            self.lib.hydrodyn_init([str(seastate)], [str(hydrodyn)])
        else:                                          # OF-0018 W3-a: names relative to the HydroDyn file's folder
            from .openfast_libs import library_file_name
            if not str(self.out_root).isascii():
                self.lib.outRootName = library_file_name(self.out_root, hydrodyn.parent)
            cwd = os.getcwd()
            os.chdir(hydrodyn.parent)
            try:
                self.lib.hydrodyn_init([library_file_name(seastate, hydrodyn.parent)],
                                       [library_file_name(hydrodyn, hydrodyn.parent)])
            finally:
                os.chdir(cwd)
        _LIVE[self._key] = self
        self.channels = list(self.lib.output_channel_names)

    def loads(self, t, pos, vel, acc):
        frc = np.zeros((1, 6))
        out = np.zeros(self.lib.numChannels)
        self.lib.hydrodyn_calcOutput(t, np.array([pos], float), np.array([vel], float), np.array([acc], float), frc, out)
        return frc[0].copy(), dict(zip(self.channels, out))

    def loads_and_added_mass(self, t, pos, vel):
        frc = np.zeros((1, 6))
        adm = np.zeros((6, 6))
        out = np.zeros(self.lib.numChannels)
        self.lib.hydrodyn_calcOutput_and_addedMass(t, np.array([pos], float), np.array([vel], float), frc, adm, out)
        return frc[0].copy(), adm.copy(), dict(zip(self.channels, out))

    def update(self, t, t_next, pos, vel, acc):
        frc = np.zeros((1, 6))
        self.lib.hydrodyn_updateStates(t, t_next, np.array([pos], float), np.array([vel], float), np.array([acc], float),
                                       frc)

    def end(self):
        if self.lib is not None and not self.lib.ended:
            self.lib.hydrodyn_end()
        if _LIVE.get(self._key) is self:
            del _LIVE[self._key]
