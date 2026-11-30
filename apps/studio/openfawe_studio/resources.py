"""Where the studio finds the OpenFAWE package and its data: the repository in development, the bundle when frozen."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def data_root():
    """The folder that holds ``cases/`` (and ``docs/tasks/.../mesh`` for the fuselage)."""
    if os.environ.get("OPENFAWE_STUDIO_DATA"):
        return Path(os.environ["OPENFAWE_STUDIO_DATA"]).resolve()
    if getattr(sys, "frozen", False):                       # PyInstaller: data next to the executable's internals
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)).resolve()
    return HERE.parents[2]                                  # apps/studio/openfawe_studio -> the repository


def ensure_library():
    """Make ``import openfawe`` work from a source checkout (the repository's src/)."""
    try:
        import openfawe  # noqa: F401
        return
    except ImportError:
        pass
    source = data_root()/"src"
    if source.is_dir():
        sys.path.insert(0, str(source))


RELEASE_FILE = "studio_release.json"          # OF-0013 addendum 4: only in a packaged studio, at the data root
DEFAULT_CONTROLLER_BUILD = "third_party/makani-controller-win-full"
DEFAULT_OFFSHORE_CONTROLLER_BUILD = "third_party/makani-controller-win-full-norway"     # OF-0018 addendum 2


def release_settings():
    """The packaged studio's settings (``studio_release.json`` at the data root), or {} in a source checkout."""
    import json
    file = data_root()/RELEASE_FILE
    if not file.is_file():
        return {}
    return json.loads(file.read_text(encoding="utf-8"))


def controller_build():
    """The bundled Makani controller folder (with lib/): the release file's ``controller_build`` when there is one (the
    packaged studio: the library without GSL), else DEFAULT_CONTROLLER_BUILD, as before OF-0013."""
    return data_root()/release_settings().get("controller_build", DEFAULT_CONTROLLER_BUILD)


def offshore_controller_build():
    """OF-0018 addendum 2: the Makani controller folder with the offshore (Norway) configuration that the floating flights
    of F3d run with: the release file's ``controller_build_offshore``, else DEFAULT_OFFSHORE_CONTROLLER_BUILD."""
    return data_root()/release_settings().get("controller_build_offshore", DEFAULT_OFFSHORE_CONTROLLER_BUILD)


def path(relative):
    full = data_root()/relative
    if not full.exists():
        raise FileNotFoundError(f"studio data file missing: {relative}")
    return full


# OF-0010 revision 19 addendum 26 (ARC-01): the whole-flight vortex hook, the power-system settings and the energy account
# live in task folders. The folders the studio puts on sys.path, and every repository file outside src/ that importing
# them and building the hook reads (turnkey_vortex.case_files() loads six check scripts of four task folders at run time).
# A packaged studio ships TASK_FILES as data at these relative paths, so the scripts' TASK.parents[2] is data_root().
# tests/test_studio_task_files.py keeps the list complete.
TASK_FOLDERS = ("docs/tasks/OF-0008-g5control20261006", "docs/tasks/OF-0010-platform20261022")
TASK_FILES = (
    "docs/tasks/OF-0007-g4motion20261002/a3_pitch.py",
    "docs/tasks/OF-0007-g4motion20261002/a5_loop.py",
    "docs/tasks/OF-0007-wingfull20261001/alpha_sweep.py",
    "docs/tasks/OF-0008-g5control20261006/closed_loop_checks.py",
    "docs/tasks/OF-0008-g5control20261006/drag_checks.py",
    "docs/tasks/OF-0008-g5control20261006/pylon_loop_checks.py",
    "docs/tasks/OF-0008-g5control20261006/turnkey_checks.py",
    "docs/tasks/OF-0008-g5control20261006/turnkey_vortex.py",
    "docs/tasks/OF-0008-g5control20261006/turnkey_whole_vortex.py",
    "docs/tasks/OF-0010-platform20261022/platform_flight.py",
    "cases/qualification/m600_makani_reconstructed_pylons_profile_drag.json",
    "cases/qualification/m600_makani_xfoil_polars_pylons.json",
    "docs/tasks/OF-0006-body20260930/mesh/fuselage-s030-r16.npz",
)


def task_modules():
    """Put TASK_FOLDERS on sys.path (each at the front, in this order, unless it is there already) so that
    ``turnkey_whole_vortex``, ``turnkey_checks`` and ``platform_flight`` import by name."""
    for folder in TASK_FOLDERS:
        folder = str(path(folder))
        if folder not in sys.path:
            sys.path.insert(0, folder)


FLOATING_TASK_FOLDER = "docs/tasks/OF-0011-floating20261105"     # OF-0018 addendum 2: f3a, f3b, f3d, floating_view
# OF-0018 addendum 8: what the floating and array whole flights read besides TASK_FILES, cases/, the controller folders
# and the OpenFAST package (results/probe/offshore-files.json, less pyproject.toml and the locks: provenance hashes them
# only when they are there). A packaged 2.0 studio ships them at these paths (stage_bundle's offshore option).
OFFSHORE_TASK_FILES = (
    "docs/tasks/OF-0008-g5control20261006/power_energy_checks.py",
    "docs/tasks/OF-0011-floating20261105/f2s.py",
    "docs/tasks/OF-0011-floating20261105/f3a.py",
    "docs/tasks/OF-0011-floating20261105/f3b.py",
    "docs/tasks/OF-0011-floating20261105/f3d.py",
    "docs/tasks/OF-0011-floating20261105/f4c.py",
    "docs/tasks/OF-0011-floating20261105/floating_view.py",
    "docs/tasks/OF-0011-floating20261105/imam_layout.py",
    "docs/tasks/OF-0011-floating20261105/imam_run.py",
    "docs/tasks/OF-0011-floating20261105/o2.py",
    "docs/tasks/OF-0011-floating20261105/results/f2s-s1-c6f79564/static-f2s-8.75.json",
    "docs/tasks/OF-0011-floating20261105/results/f4c/f4c-m0-r2.json",
    "docs/tasks/OF-0011-floating20261105/results/imam-layout/designs.json",
    "docs/tasks/OF-0011-floating20261105/results/o2-c3703499/o2.json",
    "tests/test_turnkey.py",
)
OPENFAST_PACKAGE = "third_party/openfast-v5-hydrodyn-linux"       # where f3d looks for the OpenFAST libraries and r-test


def floating_modules():
    """Put the floating task folder on sys.path (at the front, unless it is there) so that ``f3d`` imports by name."""
    folder = str(path(FLOATING_TASK_FOLDER))
    if folder not in sys.path:
        sys.path.insert(0, folder)


ROTOR_SET = "cases/rotors/m600_rotors_makani.json"
ROTOR_TABLE = "cases/rotors/makani/rotor_rev4.json"
FUSELAGE = "docs/tasks/OF-0006-body20260930/mesh/fuselage-s015-r24.npz"
RIGID_BODY = "cases/aircraft/m600_makani_rigid_body.json"
PLAYBOOK = "cases/flight/m600_crosswind_playbook_land.json"


# OF-0018 addendum 5 (RS-5): what a floating or array whole flight writes, measured in the cloud (addendum 5): the
# studio's records about 9.6 KB a period, an array unit's compressed records about 1.3 KB a period more, a 3D frame
# without a wake about 13 KB.
RECORD_BYTES, ARRAY_RECORD_BYTES, FRAME_BYTES = 9_600, 1_300, 13_000
WHOLE_FLIGHT_PERIODS = 144_000
DISK_MARGIN = 1.25


def run_disk_estimate(spec):
    """Bytes a floating or array whole flight will write (0 for the other motions: they are not checked)."""
    if spec.motion not in ("floating_flight", "array_flight"):
        return 0
    periods = int(spec.max_periods) or WHOLE_FLIGHT_PERIODS
    units = 1
    per_period = RECORD_BYTES
    if spec.motion == "array_flight":
        from .spec import ARRAY_LAYOUTS
        units = ARRAY_LAYOUTS[spec.array_layout]["units"]
        per_period = RECORD_BYTES + ARRAY_RECORD_BYTES
    frames = periods//max(1, int(spec.flight_frame_every)) + 1
    return units*(periods*per_period + frames*FRAME_BYTES)


def disk_problem(spec, folder, free_bytes=None):
    """A sentence saying why the run would not fit on the disk of ``folder`` (its nearest existing ancestor), or None.
    ``free_bytes``: the free space to judge with (a check's stand-in); else ``shutil.disk_usage``'s."""
    import shutil
    need = run_disk_estimate(spec)
    if not need:
        return None
    if free_bytes is None:
        place = Path(folder)
        while not place.exists() and place != place.parent:
            place = place.parent
        free_bytes = shutil.disk_usage(place).free
    if free_bytes < DISK_MARGIN*need:
        return (f"this run writes about {need/1e9:.1f} GB and the disk has {free_bytes/1e9:.1f} GB free "
                f"(at least {DISK_MARGIN:g} times the estimate is asked for); free some space or shorten the run")
    return None


def farmwave_problem(spec, windows=None):
    """OF-0018 addendum 11: a sentence saying why an array in waves cannot be computed here - the farm-wave HydroDyn
    library (``f3d.farmwave_library``) is missing, not the checked build, or (on Windows) not a Windows library - else
    None. Single flights and arrays in still water are not concerned (None without importing anything). ``windows``:
    whether to judge as on Windows (a check's stand-in); else ``os.name``."""
    if getattr(spec, "motion", None) != "array_flight" or (getattr(spec, "sea", None) or "still") == "still":
        return None
    ensure_library()
    task_modules()
    floating_modules()
    import f3d
    try:
        found = Path(f3d.farmwave_library())
    except (FileNotFoundError, RuntimeError) as error:
        reason = str(error)
    else:
        if not (os.name == "nt" if windows is None else windows) or found.read_bytes()[:2] == b"MZ":
            return None
        reason = f"{found.name} there is not a Windows library"
    return ("an array in waves needs the farm-wave HydroDyn library, which this installation does not have "
            f"({reason}); arrays in still water can be computed, and the array examples in waves can be replayed")
