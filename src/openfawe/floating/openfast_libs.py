"""Where OpenFAST's libraries and its Python interface are, and the error level used with pyOpenFAST (OF-0011;
revision 6 addendum 32: moved here unchanged from ``hydrodyn_spar`` so that the product modules do not import the F-series
verification code).
"""
import ctypes
import os
from pathlib import Path



def _development_root():
    """The folder that holds the source tree (a checkout's parent folder): where the development machine keeps its
    OpenFAST builds. The defaults below are found there unless the ``OPENFAWE_*`` variables name the libraries, as
    OpenFAWE Studio and the job scripts do (OF-0018 addendum 15: no machine path written in the published source)."""
    here = Path(__file__).resolve()
    return here.parents[4] if len(here.parents) > 4 else here.parents[-1]


DEV_ROOT = _development_root()
PYOPENFAST = os.environ.get("OPENFAWE_PYOPENFAST",
                            str(DEV_ROOT/"ext/openfast-v5.0.0-main-20260710-src/openfast-main/glue-codes/python"))
HYDRODYN_LIBRARY = os.environ.get("OPENFAWE_HYDRODYN_LIB",
                                  str(DEV_ROOT/"build-openfast-v5/modules/hydrodyn/libhydrodyn_c_binding.so"))


class _ErrorLevel(ctypes.c_int):
    """pyOpenFAST's ``HydroDynLib.check_error`` compares ``int < c_int`` (``hydrodyn.py`` line 484), which raises a
    TypeError whenever HydroDyn returns a non-zero status; this level compares by value, so warnings print and fatal
    errors raise as intended."""

    def _v(self, other):
        return other.value if isinstance(other, ctypes.c_int) else other

    def __gt__(self, other):
        return self.value > self._v(other)

    def __ge__(self, other):
        return self.value >= self._v(other)

    def __lt__(self, other):
        return self.value < self._v(other)

    def __le__(self, other):
        return self.value <= self._v(other)


def library_file_name(path, folder):
    """OF-0018 W3-a: the name under which a library that opens files through a narrow-character interface (gfortran's
    and the C runtime's on Windows) can open ``path`` while the process works in ``folder``: the absolute path, as
    before, when it is plain ASCII; else the path relative to ``folder`` (ValueError when that is not plain ASCII
    either). A path with Chinese characters cannot be opened by the Windows builds of HydroDyn, SeaState and MoorDyn."""
    absolute = str(Path(path).resolve())
    if absolute.isascii():
        return absolute
    relative = os.path.relpath(absolute, str(Path(folder).resolve()))
    if not relative.isascii():
        raise ValueError(f"the offshore libraries cannot open {absolute!r}: it has non-ASCII characters, and so has its "
                         f"path relative to {folder!s} (OF-0018 W3-a)")
    return relative
