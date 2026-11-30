"""OF-0011 revision 7 addendum 1, F3d: the OC3 spar of F3b on the vortex flight path (``platform_flight.py --floating
oc3-spar | oc3-spar-regular | oc3-spar-jonswap | oc3-spar-fixed``; ``land-fixed`` for the check V2 only) - conference
paper 1's C1-R1-R4 and C1-V2.

  f3d.py t3 OUT_DIR
      F3d-T3: the three seas' bases are built (the SeaState file as HydroDyn reads it, compared with addendum 1's values)
      and HydroDyn is run 60 s with the platform held at its static pose (still: the horizontal force constant; regular:
      its period and direction; JONSWAP: its direction). OUT/f3d-t3.json.
  f3d.py judge-t1 F3D_RUN F3B_T_RECORDS OUT.json | judge-t2a FIXED_RUN SPAR_RUN OUT.json | judge-t2b PLAIN_RUN FROZEN_RUN OUT.json
      F3d-T1 and T2 (addendum 1 and its supplement) on the runs' folders.

  f3d.py judge-p2a FIELD_RUN PLAIN_RUN OUT.json | judge-p2c EOG_RUN NWP_RUN OUT.json | judge-p2v FIELD_RUN PLAIN_RUN OUT.json
      Addendum 6 (P2-a, P2-c): wind fields with an F3d base.

  f3d.py c2s OUT_DIR
      Addendum 24 supplement 1 (C2-S1, C2-S2): conference paper 2's two seas (--sea-hs, --sea-tp) and the wave seed
      (--wave-seed) as HydroDyn reads them; OUT/f3d-c2s.json.

  f3d.py sw OUT_DIR
      Addendum 23 (SW-1, SW-2): the regular and the JONSWAP sea at a station (the farm-wave HydroDyn build) against the
      origin; OUT/f3d-sw.json. Also a runner job (``sw``).

  f3d.py judge-rp VORTEX_RUN TABLES_RUN PLAIN_RUN OUT.json P
      Addendum 20 (RP-1, RP-2): --return-period P on platform_flight.py against the table driver and against no option.

  f3d.py landing RUN ... | whole RUN ... | peaks RUN ...     (runner jobs; RUN a sibling job folder, or RUN/unit-N)
      Addendum 19: the landing and recovery readings; addendum 21: a vortex-path whole flight judged from its records;
      addendum 26: the peak loads and the modes they occur in (``peaks_read``; report only). The modes' names by number
      are a table flight's final file's or - a vortex-path folder - the records' own (addendum 26 supplement 1).

  f3d.py tables / gate: the runner jobs of addendum 2 (``main``; see there). ``tables`` takes (addendum 6, P2) one wind
  field: --wind-shear-exponent A | --turbulence PATH [--turbulence-t0 T] [--turbulence-ramp START:RAMP (rev 7 add 45:
  the uniform wind, then ramped in to the field; etm_run.ramped_turbulent_wind)] | --iec CASE [--iec-start T] (with the ECD
  also [--iec-ecd-gust V]: the gust amplitude V_cg in m/s, not IEC's 15; revision 7 addendum 33), and
  --wind-speed V (phys_sim.wind_speed; not with --turbulence); (addendum 7, P4) --return-period P; (addendum 9, G-4)
  --hydro-hold period; (addendum 10, C1-V3) --balance; (OF-0016 revision 7) --air-density RHO (the inflow's
  phys_sim.air_density, 0.5-2.0 kg/m^3; the controller's compiled phys.rho stays). judge-v3 RUN OUT.json reads it.

The library part (``variant``, ``make_base``, ``swap_crosswind``) is imported by ``platform_flight.child``. Which HydroDyn library and r-test
inputs: the cloud's own build when it is there (the one F2-S and F3b used), else ``third_party/openfast-v5-hydrodyn-linux``
(node 3, as ``node3_f3b.py``) - set before ``openfawe.floating.openfast_libs`` is first imported.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO/"src", HERE, REPO/"docs/tasks/OF-0008-g5control20261006", REPO/"tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PACKAGE = REPO/"third_party/openfast-v5-hydrodyn-linux"
CLOUD_LIBRARY = REPO.parent/"build-openfast-v5/modules/hydrodyn/libhydrodyn_c_binding.so"   # the development machine's
CLOUD_RTEST = REPO.parent/"ext/rtest-dd5feaa/glue-codes/openfast"                         # builds, beside the checkout
NORWAY = REPO/"cases/ground/makani_gs02_norway.json"
LAND = REPO/"cases/ground/makani_gs02_parker_ranch.json"
BUOY = REPO/"cases/floating/makani_norway_params.json"
SERIAL05 = REPO/"cases/aircraft/m600_makani_rigid_body_serial05.json"
SPAR = ("oc3-spar", "oc3-spar-regular", "oc3-spar-jonswap")
VARIANTS = dict(**{"oc3-spar": "still", "oc3-spar-regular": "regular", "oc3-spar-jonswap": "jonswap"},
                **{"oc3-spar-fixed": "fixed", "land-fixed": "land-fixed"})
LAND_GROUND_Z = 6.122                                  # Parker Ranch (openfawe.ground.turnkey.GROUND_Z_G)
WAVE_DT = 0.25                                         # r-test's WaveDT, unchanged
SEEDS = ("123456789", '"RANLUX"')                     # r-test's WaveSeed(1), WaveSeed(2), unchanged


def package_libraries_only():
    """OF-0018 addendum 8 (opt-in): with OPENFAWE_F3D_PACKAGE_LIBRARIES=1 the cloud's own HydroDyn libraries and r-test
    are not used, only the package's (to check a packaged studio's data root in the cloud); unset, as before."""
    return os.environ.get("OPENFAWE_F3D_PACKAGE_LIBRARIES") == "1"


def machine_paths():
    """The r-test folder (glue-codes/openfast) of this machine; on node 3 the package's library and pyOpenFAST are put in
    the environment (unless set) for ``openfast_libs``."""
    if CLOUD_LIBRARY.exists() and CLOUD_RTEST.exists() and not package_libraries_only():
        return CLOUD_RTEST
    os.environ.setdefault("OPENFAWE_HYDRODYN_LIB", str(PACKAGE/"lib/libhydrodyn_c_binding.so"))
    os.environ.setdefault("OPENFAWE_PYOPENFAST", str(PACKAGE))
    loaded = sys.modules.get("openfawe.floating.openfast_libs")
    if loaded is not None and loaded.HYDRODYN_LIBRARY != os.environ["OPENFAWE_HYDRODYN_LIB"]:
        raise RuntimeError("openfast_libs was imported before the package's library was set")
    return PACKAGE/"rtest-oc3"


def makani_sea():
    """Makani's offshore sea (``sea_sim``; owner 01:0x, decision 0054 addendum 59): significant height, peak period and
    OpenFAST's WaveDir. g is NED at the offshore site (heading 0, checked); Makani's phase k (x cos h + y sin h) travels
    towards h in g; g -> OpenFAST flips y and z, so WaveDir = -h."""
    raw = json.loads(BUOY.read_text(encoding="utf-8"))
    sea = raw["sim"]["sea_sim"]
    heading = raw["system"]["ground_frame"]["heading"]
    if heading != 0.0:
        raise ValueError("the offshore ground frame's heading is not 0")
    direction = round((-math.degrees(sea["wave_heading_ned"])) % 360.0, 9)
    return dict(hs_m=float(sea["significant_height"]), tp_s=float(sea["peak_period"]), wave_dir_deg=direction)


def sea_of(sea=None):
    """Addendum 24 supplement 1: Makani's sea with ``sea``'s height and peak period in place of its own (both given,
    finite and positive); None gives Makani's sea as before."""
    base = makani_sea()
    if sea is None:
        return base
    if set(sea) != {"hs_m", "tp_s"}:
        raise ValueError("a sea is given as dict(hs_m=..., tp_s=...)")
    hs, tp = float(sea["hs_m"]), float(sea["tp_s"])
    if not (math.isfinite(hs) and math.isfinite(tp) and hs > 0.0 and tp > 0.0):
        raise ValueError("a sea's height and peak period are finite and positive")
    return dict(base, hs_m=hs, tp_s=tp)


def wave_settings(kind, t_max, sea=None, wave_seed=None):
    """The SeaState scalars addendum 1 sets for ``kind`` ('still', 'regular' or 'jonswap'); WaveTMax = t_max. Addendum
    24 supplement 1: ``sea`` (``sea_of``) and ``wave_seed`` (WaveSeed(1), a whole number) replace Makani's height and
    period and r-test's seed; without them the scalars are as before."""
    if kind == "still":
        if sea is not None or wave_seed is not None:
            raise ValueError("still water takes no sea and no wave seed")
        return dict(WaveMod="0")
    sea = sea_of(sea)
    common = dict(WaveHs=repr(sea["hs_m"]), WaveTp=repr(sea["tp_s"]), WaveDir=repr(sea["wave_dir_deg"]),
                  WaveTMax=repr(float(math.ceil(t_max))), WaveDT=repr(WAVE_DT))
    if wave_seed is not None:
        if int(wave_seed) != wave_seed or not -2147483648 <= int(wave_seed) <= 2147483647:
            raise ValueError("the wave seed is a whole number that fits 32 bits")
        common["WaveSeed(1)"] = str(int(wave_seed))
    if kind == "regular":
        return dict(WaveMod="1", **common)
    if kind == "jonswap":
        return dict(WaveMod="2", WavePkShp='"DEFAULT"', **common)
    raise ValueError(f"no sea {kind!r}")


def seastate_edit(kind, t_max, sea=None, wave_seed=None):
    """The function ``f2s.spar_model`` applies to the SeaState file (None in still water: r-test's file as F2-S wrote it,
    WaveMod 0 already)."""
    if kind == "still":
        wave_settings(kind, t_max, sea, wave_seed)     # refuses a sea or a seed in still water
        return None
    values = wave_settings(kind, t_max, sea, wave_seed)

    def edit(sea):
        for key, value in values.items():
            sea.set_scalar(key, value)
    return edit


def sha(path):
    """SHA-256 of the file, read in blocks (rev 7 add 53: the same digest as one read, without holding a 4 GB record
    file in memory)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def base_times(periods=None, end_periods=None):
    """Rev 7 add 53: (t_max, wave_t_max) of a table flight's base. Without ``end_periods`` as before: t_max from
    ``periods`` or ``END_PERIODS`` (WaveTMax the same, wave_t_max None). With ``end_periods`` the modules' TMax covers
    the flight and the sea keeps the WaveTMax of every other floating run (``END_PERIODS``'s), repeating after it
    (SeaState, WaveMod 2)."""
    from openfawe.ground import turnkey as T
    if end_periods is None:
        return (periods or T.END_PERIODS)*T.PERIOD_S + 20.0, None
    if periods is not None:
        raise ValueError("end_periods goes without periods")
    return int(end_periods)*T.PERIOD_S + 20.0, T.END_PERIODS*T.PERIOD_S + 20.0


def stop_rules_for(return_period=None, end_periods=None, stall_periods=None):
    """Rev 7 add 53: the ``stop_rules`` a table flight gives ``run_turnkey`` (None when none is given, as before)."""
    rules = {key: int(value) for key, value in (("throttle_return_period", return_period), ("end_periods", end_periods),
                                                ("stall_periods", stall_periods)) if value is not None}
    return rules or None


def static_deck_ground_z():
    """The spar's deck point at S-1's equilibrium, as ``SparBase.ground_z_g_m`` (the sea level below g's origin)."""
    import f2s
    import f3b
    from openfawe.floating.platform_body import RigidPlatform
    p0, R0, _, _ = RigidPlatform.pose(np.asarray(f3b.static_state(), dtype=float))
    return float((p0 + R0.T@np.array([0.0, 0.0, f2s.DECK]))[2])


def variant(name):
    if name not in VARIANTS:
        raise ValueError(f"--floating {name}: not an F3d value")
    return VARIANTS[name]


FARMWAVE_CLOUD = REPO.parent/"hydrodyn-farmwave/libhydrodyn_c_binding.so"
FARMWAVE_PACKAGE = PACKAGE/"lib-farmwave/libhydrodyn_c_binding.so"
FARMWAVE_SHA256 = "554642da584496f9"                  # the first 16 hex digits (addendum 23; F4b's build, K-1 and K-2)


def farmwave_library():
    """Addendum 23: the HydroDyn C binding that shifts the waves to the platform's place (F4b's farm-wave build) - the
    cloud's own copy when it is there, else the package's (node 3); its SHA-256 is checked."""
    path = FARMWAVE_CLOUD if FARMWAVE_CLOUD.exists() and CLOUD_LIBRARY.exists() and not package_libraries_only() \
        else FARMWAVE_PACKAGE
    if not path.is_file():
        raise FileNotFoundError(f"the farm-wave HydroDyn library is not at {path}")
    if not sha(path).startswith(FARMWAVE_SHA256):
        raise RuntimeError(f"{path} is not the farm-wave build of addendum 23 (sha256 {sha(path)[:16]})")
    return path


def station_of(kind, station_xy):
    """Addendum 23: ``f2s.spar_model``'s ``hydrodyn_station`` for a sea ``kind`` and a station, or None where the base is
    built as before - no station given, the station at the farm's origin, or still water (no waves to shift)."""
    if station_xy is None or kind == "still":
        return None
    x, y = (float(v) for v in station_xy)
    if x == 0.0 and y == 0.0:
        return None
    return (x, y), farmwave_library()


def make_base(name, out_dir, t_max, dt=0.01, hold_loads=False, balance=False, station_xy=None, sea=None, wave_seed=None,
              wave_t_max=None):
    """The base and what goes with it: dict(base, params (path), body (path), ground_z, inputs (sha256 by file), close).
    ``wave_t_max`` (rev 7 add 53): the sea's WaveTMax when it differs from the modules' TMax ``t_max`` (None: the same).
    ``hold_loads`` (addendum 9, G-4): the spar's HydroDyn loads held per period (refused for the frozen bases).
    ``station_xy`` (addendum 23): the unit's place in the farm (OpenFAST's x, y) - with waves and a place away from the
    origin its HydroDyn is the farm-wave build with the waves shifted to that place. ``sea``, ``wave_seed`` (addendum 24
    supplement 1): ``wave_settings``' options for the regular and JONSWAP seas."""
    from openfawe.floating.turnkey_base import FrozenBase
    from openfawe.flight.residual import load_rigid_body
    kind = variant(name)
    if (hold_loads or balance or station_xy is not None or sea is not None or wave_seed is not None) and \
            kind in ("land-fixed", "fixed"):
        raise ValueError("hold_loads, balance, station_xy, sea and wave_seed are for the spar values")
    if kind == "land-fixed":                           # V2's land part: F3-R2 on the vortex path (land parameters)
        return dict(base=FrozenBase(LAND_GROUND_Z), params=LAND, body=None, ground_z=LAND_GROUND_Z, inputs={},
                    close=lambda: None, kind=kind)
    if kind == "fixed":
        ground_z = static_deck_ground_z()
        return dict(base=FrozenBase(ground_z, body=load_rigid_body(SERIAL05)), params=NORWAY, body=SERIAL05,
                    ground_z=ground_z, inputs={}, close=lambda: None, kind=kind)
    import f3b
    rtest = machine_paths()
    work = Path(out_dir)/"work"
    station = station_of(kind, station_xy)             # addendum 23: None keeps every call below as it was
    wave_time = t_max if wave_t_max is None else float(wave_t_max)          # rev 7 add 53
    base, mass = f3b.spar_base(rtest, work, t_max, seastate_edit=seastate_edit(kind, wave_time, sea, wave_seed), dt=dt,
                               **({} if not hold_loads else dict(hold_loads=True)),
                               **({} if not balance else dict(balance=True)),           # addendum 10 (C1-V3)
                               **({} if station is None else dict(hydrodyn_station=station)))
    case = work/"spar"/"5MW_OC3Spar_DLL_WTurb_WavesIrr"
    inputs = {f: sha(case/f) for f in ("SeaState.dat", "NRELOffshrBsline5MW_OC3Hywind_HydroDyn.dat",
                                       "NRELOffshrBsline5MW_OC3Hywind_MoorDyn.dat")}

    def close():
        base.hd.end()
        base.moor.close()
    return dict(base=base, params=NORWAY, body=SERIAL05, ground_z=base.ground_z_g_m, inputs=inputs, close=close,
                kind=kind, mass_model=mass, rtest=str(rtest), **({} if not hold_loads else dict(hold_loads=True)),
                **({} if station_xy is None else dict(station_xy=[float(v) for v in station_xy],          # addendum 23
                                                      station_shifted=station is not None)),
                **({} if sea is None else dict(sea=sea_of(sea))),                                         # addendum 24
                **({} if wave_seed is None else dict(wave_seed=int(wave_seed))),
                **({} if wave_t_max is None else dict(wave_t_max_s=float(wave_t_max), t_max_s=float(t_max))),  # add 53
                hydrodyn_library=os.environ.get("OPENFAWE_HYDRODYN_LIB", str(CLOUD_LIBRARY)) if station is None
                else str(station[1]))


# OF-0018 W4 record 2: on Windows the land library must be the Windows build of the same source; OPENFAWE_LAND_BUILD
# (read once, at import) names that build. Unset: the Linux build, as before.
LAND_BUILD = Path(os.environ.get("OPENFAWE_LAND_BUILD") or REPO/"third_party/makani-controller-linux-full")


def swap_crosswind(api, land_build=LAND_BUILD):
    """Addendum 2 (2.1): the land library's whole ``ControlParams.crosswind`` block copied into the loaded (offshore)
    library through Makani's ``GetControlParamsUnsafe()``, before the controller is initialised (addendum 80's copy of
    the playbook, widened to the block). Checks, else it raises: outside the block nothing changes; inside it equals the
    land block byte for byte. Returns the numbers and the names of the sub-blocks that changed."""
    import ctypes
    from openfawe.flight.makani_full import load_full_api
    land = load_full_api(land_build)
    whole = ctypes.sizeof(api.ControlParams)
    if ctypes.sizeof(land.ControlParams) != whole or ctypes.sizeof(land.CrosswindParams) != ctypes.sizeof(api.CrosswindParams):
        raise RuntimeError("addendum 2: the two libraries' parameter layouts differ")
    start = api.ControlParams.crosswind.offset
    size = ctypes.sizeof(api.CrosswindParams)
    dst = ctypes.addressof(api.GetControlParamsUnsafe().contents)
    src = ctypes.addressof(land.GetControlParams().contents)
    before = ctypes.string_at(dst, whole)
    land_bytes = ctypes.string_at(src, whole)
    ctypes.memmove(dst + start, src + start, size)
    after = ctypes.string_at(dst, whole)
    outside_same = after[:start] == before[:start] and after[start + size:] == before[start + size:]
    inside_land = after[start:start + size] == land_bytes[start:start + size]
    if not (outside_same and inside_land):
        raise RuntimeError("addendum 2: the crosswind swap changed more than the crosswind block")
    changed = []
    for name, kind in api.CrosswindParams._fields_:
        field = getattr(api.CrosswindParams, name)
        a, b = start + field.offset, start + field.offset + ctypes.sizeof(kind)
        if before[a:b] != after[a:b]:
            changed.append(name)
    return dict(offset=start, bytes=size, bytes_changed=sum(x != y for x, y in zip(before[start:start + size],
                                                                                   after[start:start + size])),
                sub_blocks_changed=changed, outside_unchanged=outside_same, block_equals_land=inside_land,
                land_library=str(Path(land_build)/"lib"/"libmakani_full_controller.so"))


# ----- addendum 2: the table whole flights and the gate (runner jobs) ----------------------------------------------------
MAX_OFFSET_M = 25.0                                    # addendum 1: SeaState's half-width 30 m less the spar's 4.7 m


def platform_offset(records_path, kind):
    """The platform reference point's largest horizontal distance from its start (spar kinds; 0 for a frozen base)."""
    import gzip
    if kind in ("fixed", "land-fixed"):
        return 0.0
    from openfawe.floating.platform_body import RigidPlatform
    first, worst = None, 0.0
    with gzip.open(records_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            p, _, _, _ = RigidPlatform.pose(np.asarray(json.loads(line)["base_x"], dtype=float))
            if first is None:
                first = p.copy()
            worst = max(worst, float(np.hypot(*(p[:2] - first[:2]))))
    return worst


def wind_field(params, ground_z, wind):
    """Addendum 6 (P2): the wind field of ``wind`` (a dict of the options; None or {} for the uniform wind) for the
    ground at ``ground_z`` (the base's), after ``phys_sim.wind_speed`` was set: ``shear`` (exponent), ``turbulence``
    (a TurbSim file, ``turbulence_t0``) or ``iec`` (a case, ``iec_start``)."""
    if wind and "replayed_wake" in wind:               # rev 7 add 42 (TO-B): the uniform wind plus a replayed upstream wake
        import takeoff_wake as TW
        if any(k in wind for k in ("shear", "turbulence", "iec")):
            raise SystemExit("--replayed-wake goes without another wind field")
        return TW.replayed_wake_wind(params, wind["replayed_wake_file"], phase_periods=int(wind.get("replayed_phase", 0)),
                                     scale=float(wind.get("replayed_scale", 1.0)), ground_z_g_m=ground_z,
                                     **({} if not wind.get("replayed_kite_only") else dict(kite_only=True)))  # add 42 supp 3
    if not wind or not any(k in wind for k in ("shear", "turbulence", "iec")):
        return None
    if sum(k in wind for k in ("shear", "turbulence", "iec")) != 1:
        raise SystemExit("give one wind field: --wind-shear-exponent, --turbulence or --iec")
    if "shear" in wind:
        from openfawe.ground.wind_shear import ShearWind
        return ShearWind.from_params(params, float(wind["shear"]), ground_z_g_m=ground_z)
    if "turbulence" in wind and "turbulence_ramp" in wind:     # rev 7 add 45: the uniform wind, then ramped to the field
        import etm_run as ER
        from openfawe.ground.turbulent_wind import TurbSimField
        start, ramp = wind["turbulence_ramp"]
        return ER.ramped_turbulent_wind(params, TurbSimField(str(REPO/wind["turbulence"])), start_s=start, ramp_s=ramp,
                                        ground_z_g_m=ground_z, t0_s=float(wind.get("turbulence_t0", 30.0)))
    if "turbulence" in wind:
        from openfawe.ground.turbulent_wind import TurbSimField, TurbulentWind
        return TurbulentWind.from_params(params, TurbSimField(str(REPO/wind["turbulence"])), ground_z_g_m=ground_z,
                                         t0_s=float(wind.get("turbulence_t0", 30.0)))
    from openfawe.ground.iec_wind import IecEventWind, IecRampedWind
    if "iec_ramp" in wind:                             # rev 7 add 38 supplement 1: the normal profile, then ramped
        return IecRampedWind(wind["iec"], params.raw, ground_z_g_m=ground_z, event_t_start=float(wind["iec_start"]),
                             ramp_s=float(wind["iec_ramp"]))
    return IecEventWind(wind["iec"], params.raw, ground_z_g_m=ground_z, event_t_start=float(wind.get("iec_start", 10.0)),
                        **({} if "iec_ecd_gust" not in wind else dict(coherent_gust_speed=float(wind["iec_ecd_gust"]))))


def fly_tables(out, build, name, crosswind=None, step_s=None, tether_events=False, couple_every=None, periods=None,
               wind=None, return_period=None, hydro_hold=None, balance=False, sea=None, wave_seed=None, park=None,
               force_reel_after_s=None, seat=None, park_storm=None, end_periods=None, stall_periods=None, air_density=None):
    """Addendum 2 (2.2): F3b-1's settings with the F3d base ``name``; records to OUT/f3a-records.jsonl.gz. Addendum 28:
    ``park`` (True or run_turnkey's dict) - the capture latch after the landing. Addendum 37: ``seat`` (True) - the
    wing pulled onto its place on the perch after the landing touch. Addendum 4
    (H-7): ``step_s`` (default run_turnkey's 1 ms), ``tether_events``, ``couple_every`` (HydroDyn's step then
    couple_every * step_s). Addendum 6 (P2): ``wind`` (see ``wind_field``; ``wind_speed`` sets ``phys_sim.wind_speed``).
    Addendum 7 (P4): ``return_period``, ST-05's ``throttle_return_period`` (the recovery command). Addendum 9 (G-4):
    ``hydro_hold='period'`` holds HydroDyn's loads per period. Addendum 24 supplement 1: ``sea``, ``wave_seed``
    (``make_base``'s). Rev 7 add 53: ``end_periods``, ``stall_periods`` (run_turnkey's stop rules; with ``end_periods``
    the base's TMax covers the flight and the sea keeps its WaveTMax, ``base_times``). OF-0016 revision 7:
    ``air_density`` (kg/m^3; None: as before) replaces ``phys_sim.air_density`` of the loaded parameters (the simulated
    air; the controller's own ``phys.rho`` is compiled in and stays)."""
    import gzip
    import time
    import f3a
    import f3b
    import turnkey_checks as TC
    from openfawe.flight.makani_full import load_full_api
    from openfawe.ground import gs02 as G
    from openfawe.ground import turnkey as T
    from test_turnkey import database, rotors
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    build = f3a.resolve(build)
    api = load_full_api(build)
    swap = None if crosswind is None else swap_crosswind(api)
    discs, inertia = rotors()
    step = 1e-3 if step_s is None else float(step_s)
    t_max, wave_t_max = base_times(periods, end_periods)                    # rev 7 add 53
    built = make_base(name, out, t_max,
                      dt=T.PERIOD_S if couple_every is None else int(couple_every)*step,
                      **({} if wave_t_max is None else dict(wave_t_max=wave_t_max)),
                      **({} if hydro_hold is None else dict(hold_loads=True)),
                      **({} if not balance else dict(balance=True)),
                      **({} if sea is None else dict(sea=sea)),                    # addendum 24 supplement 1
                      **({} if wave_seed is None else dict(wave_seed=wave_seed)))
    try:
        params = G.load_gs02_params(built["params"])
        density_change = None
        if air_density is not None:                    # OF-0016 revision 7: the inflow's density only
            density_change = [float(params.raw["phys_sim"]["air_density"]), float(air_density)]
            params.raw["phys_sim"]["air_density"] = float(air_density)
        ground_z = f3b.set_ground_z(api, built["ground_z"])
        wind = dict(wind or {})
        speed_change = None
        if "wind_speed" in wind:                       # addendum 6: as platform_flight.wind_speed_change
            phys = params.raw["phys_sim"]
            speed_change = [float(phys["wind_speed"]), float(wind["wind_speed"])]
            phys["wind_speed"] = float(wind["wind_speed"])
        kw = dict(blown_wing=True, power_system=TC.power_system_config(discs, inertia, compiled=True), keep_records=False,
                  floating=built["base"], record_terminal=built["kind"] != "land-fixed")      # addendum 3
        if "turbulence" in wind and turbulence_sibling(out, wind["turbulence"]) is not None:    # rev 7 add 43
            wind["turbulence"] = str(turbulence_sibling(out, wind["turbulence"]))
        if "replayed_wake" in wind:                    # rev 7 add 42 (TO-B): a sibling job's probe field, or a file
            sibling = Path(out).parent/wind["replayed_wake"]/"unit"/"probe-field.npz"
            wind["replayed_wake_file"] = str(sibling if sibling.is_file() else (REPO/wind["replayed_wake"]).resolve())
            if not Path(wind["replayed_wake_file"]).is_file():
                raise SystemExit(f"--replayed-wake: no probe field at {sibling} or {REPO/wind['replayed_wake']}")
        field = wind_field(params, T.GROUND_Z_G if built["base"] is None else float(built["base"].ground_z_g_m), wind)
        rules = stop_rules_for(return_period, end_periods, stall_periods)   # addendum 7 (P4); rev 7 add 53
        if rules is not None:
            kw["stop_rules"] = rules
        if park is not None:                           # addendum 28
            kw["park"] = park
        if force_reel_after_s is not None:             # addendum 35: the operator's force-reel after S s in PrepTransformGsDown
            kw["force_reel_after_s"] = float(force_reel_after_s)
        if seat is not None:                           # addendum 37: the seat after the landing touch
            kw["seat"] = seat
        if park_storm:                                 # addendum 38 supplement 1: case C - on the perch, locked at 1000
            if not hasattr(built["base"], "extra_load"):
                raise SystemExit("--park-storm needs an OC3 spar variant (its base takes the locked wing's loads)")
            kw.update(stay_perched=True, lock_at_period=PARK_STORM_LOCK_PERIOD, lock_loads_to_base=True)
        if field is not None:
            kw["wind_shear"] = field
        kw.update({} if step_s is None else dict(step_s=step), **({} if not tether_events else dict(tether_events=tether_events)),
                  **({} if couple_every is None else dict(couple_every=int(couple_every))),          # addendum 4
                  **({} if periods is None else dict(max_periods=int(periods))))
        stream = gzip.open(out/"f3a-records.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)
        count = [0]

        def on_record(r):
            stream.write(json.dumps(r, sort_keys=True) + "\n")
            count[0] += 1
            if r["k"] % 1000 == 0:
                stream.flush()
                print(f"period {r['k']} mode {r['flight_mode']} {time.strftime('%H:%M:%S')}", flush=True)
        tick = time.time()
        result = T.run_turnkey(params, api, database(), discs, inertia, on_record=on_record, **kw)
        stream.close()
    finally:
        built["close"]()
    final = dict(end=result["end"], settings=result["settings"], init=result["init"], wall_s=time.time() - tick,
                 records=count[0], ground_z_g_m=built["ground_z"], ground_z_set=ground_z, crosswind_swap=swap,
                 **({} if not wind else dict(wind_options=wind, wind_speed_m_s=speed_change)),
                 **({} if density_change is None else dict(air_density_kg_m3=density_change)),      # OF-0016 rev 7
                 **({} if not hasattr(field, "stats") else dict(replayed_wake_stats=field.stats())),    # rev 7 add 42
                 inputs={k: v for k, v in built.items() if k not in ("base", "close")})
    (out/"f3a-records.jsonl.gz.final.json").write_text(json.dumps(final, indent=1, default=str) + "\n", encoding="utf-8")
    return final, built["kind"]


WIND_OPTIONS = {"--wind-shear-exponent": "shear", "--turbulence": "turbulence", "--turbulence-t0": "turbulence_t0",
                "--iec": "iec", "--iec-start": "iec_start", "--wind-speed": "wind_speed",      # addendum 6 (P2)
                "--iec-ecd-gust": "iec_ecd_gust",                                               # rev 7 add 33
                "--iec-ramp": "iec_ramp",                                                       # add 38 supp 1
                "--turbulence-ramp": "turbulence_ramp"}                                         # rev 7 add 45
PARK_STORM_LOCK_PERIOD = 1000                          # rev 7 add 38 supplement 1 (case C)


def turbulence_sibling(out, value):
    """Rev 7 add 43: ``value`` (RUN/FILE) as a file of a sibling job of the job folder ``out``, when the repository has
    no such file; else None."""
    if out is None or (REPO/value).resolve().is_file():
        return None
    path = (Path(out).parent/value).resolve()
    return path if path.is_file() else None


def _table_options(argv, out=None):
    """``tables BUILD VARIANT`` and the options [--crosswind-params land] [--step-s S] [--tether-events]
    [--couple-every M] (addenda 2, 4); [--slack-events], [--contact-events], [--held-contacts] or [--contact-depth] (addendum 4 supplements 3-6).
    ``out`` (rev 7 add 43): the job's folder - ``--turbulence RUN/FILE`` may then name a sibling job's file."""
    if len(argv) < 3 or argv[0] != "tables":
        raise SystemExit("f3d.py tables BUILD VARIANT [--crosswind-params land] [--step-s S] [--tether-events] "
                         "[--couple-every M] | gate RUN")
    rest, opts = list(argv[3:]), dict(crosswind=None, step_s=None, tether_events=False, couple_every=None, periods=None)
    wind = {}
    while rest:
        key = rest.pop(0)
        if key == "--tether-events":
            opts["tether_events"] = True
        elif key == "--slack-events":                   # addendum 4 supplement 3: slack/taut and contacts as well
            opts["tether_events"] = "all"
        elif key == "--contact-events":                 # supplement 4: as --slack-events, the contacts' branches
            opts["tether_events"] = "branches"
        elif key == "--held-contacts":                  # supplement 5: as --contact-events, the branches held per step
            opts["tether_events"] = "held"
        elif key == "--contact-depth":                  # supplement 6: as --held-contacts, the 1e-8 m depth located
            opts["tether_events"] = "depth"
        elif key == "--balance":                       # addendum 10 (C1-V3)
            opts["balance"] = True
        elif key == "--force-reel-after" and rest:     # addendum 35: the operator forces the reel after S s
            word = rest.pop(0)
            try:
                value = float(word)
            except ValueError:
                raise SystemExit(f"--force-reel-after takes seconds, not {word!r}") from None
            if not value > 0.0:
                raise SystemExit("--force-reel-after takes a positive number of seconds")
            opts["force_reel_after_s"] = value
        elif key == "--park-storm":                    # addendum 38 supplement 1: case C (with --periods)
            opts["park_storm"] = True
        elif key == "--seat" and rest:                 # addendum 37: the wing pulled onto its place on the perch
            if rest.pop(0) != "on":
                raise SystemExit("--seat takes 'on'")
            opts["seat"] = True
        elif key == "--park" and rest:                 # addendum 28: the capture latch after the landing
            if rest.pop(0) != "on":
                raise SystemExit("--park takes 'on'")
            opts.setdefault("park", {})
        elif key in ("--park-speed", "--park-contacts", "--park-hold") and rest:
            name = {"--park-speed": "speed_m_s", "--park-contacts": "contacts", "--park-hold": "hold_periods"}[key]
            word = rest.pop(0)
            try:
                value = float(word) if name == "speed_m_s" else int(word)
                from openfawe.ground.turnkey import park_rules_of
                park_rules_of({name: value})
            except ValueError as error:
                raise SystemExit(f"{key}: {error}") from None
            opts.setdefault("park", {})[name] = value
        elif key in WIND_OPTIONS and rest:             # addendum 6 (P2)
            value = rest.pop(0)
            name = WIND_OPTIONS[key]
            if name in ("shear", "turbulence_t0", "iec_start", "wind_speed", "iec_ecd_gust", "iec_ramp"):
                try:
                    number = float(value)
                except ValueError:
                    number = float("nan")
                if not math.isfinite(number) or number < 0.0 or (name == "wind_speed" and number <= 0.0):
                    raise SystemExit(f"{key} takes a finite number >= 0 (a speed > 0)")
                wind[name] = number
            elif name == "turbulence_ramp":            # rev 7 add 45: START:RAMP (s)
                try:
                    start, ramp = (float(v) for v in value.split(":"))
                except ValueError:
                    start = ramp = float("nan")
                if not (math.isfinite(start) and start >= 0.0 and math.isfinite(ramp) and ramp > 0.0):
                    raise SystemExit("--turbulence-ramp takes START:RAMP, a finite start >= 0 s and a duration > 0 s")
                wind[name] = [start, ramp]
            elif name == "iec":
                from openfawe.ground.iec_wind import CASES
                if value not in CASES:
                    raise SystemExit(f"--iec takes one of {', '.join(CASES)}")
                wind[name] = value
            else:
                if not (REPO/value).resolve().is_file() and turbulence_sibling(out, value) is None:    # rev 7 add 43
                    raise SystemExit(f"--turbulence takes the path of a TurbSim .bts file (not found: {value})")
                wind[name] = value
        elif key == "--replayed-wake" and rest:       # rev 7 add 42 (TO-B): a sibling TO-A job, or a probe-field file
            wind["replayed_wake"] = rest.pop(0)
        elif key == "--replayed-kite-only":           # rev 7 add 42 supplement 3: the wake on the kite and the sensor only
            wind["replayed_kite_only"] = True
        elif key == "--replayed-phase" and rest:
            value = rest.pop(0)
            if not value.isdigit():
                raise SystemExit("--replayed-phase takes a whole number of periods >= 0")
            wind["replayed_phase"] = int(value)
        elif key == "--replayed-scale" and rest:
            try:
                number = float(rest.pop(0))
            except ValueError:
                number = float("nan")
            if not (math.isfinite(number) and number >= 0.0):
                raise SystemExit("--replayed-scale takes a finite number >= 0")
            wind["replayed_scale"] = number
        elif key == "--hydro-hold" and rest:          # addendum 9 (G-4)
            if rest.pop(0) != "period":
                raise SystemExit("--hydro-hold takes 'period'")
            opts["hydro_hold"] = "period"
        elif key in ("--sea-hs", "--sea-tp") and rest:  # addendum 24 supplement 1: both, with a regular or JONSWAP sea
            try:
                number = float(rest.pop(0))
            except ValueError:
                number = float("nan")
            if not (math.isfinite(number) and number > 0.0):
                raise SystemExit(f"{key} takes a finite number > 0")
            opts.setdefault("sea", {})["hs_m" if key == "--sea-hs" else "tp_s"] = number
        elif key == "--wave-seed" and rest:
            value = rest.pop(0)
            if not value.lstrip("-").isdigit() or not -2147483648 <= int(value) <= 2147483647:
                raise SystemExit("--wave-seed takes a whole number that fits 32 bits")
            opts["wave_seed"] = int(value)
        elif key == "--return-period" and rest:       # addendum 7 (P4)
            value = rest.pop(0)
            if not value.isdigit() or int(value) < 1:
                raise SystemExit("--return-period takes a positive whole number of periods")
            opts["return_period"] = int(value)
        elif key == "--air-density" and rest:         # OF-0016 revision 7: the inflow's density (phys_sim.air_density)
            try:
                number = float(rest.pop(0))
            except ValueError:
                number = float("nan")
            if not (math.isfinite(number) and 0.5 <= number <= 2.0):
                raise SystemExit("--air-density takes a density in kg/m^3 between 0.5 and 2.0")
            opts["air_density"] = number
        elif key in ("--end-periods", "--stall-periods") and rest:    # rev 7 add 53 (as table_variants.py, rev 18)
            value = rest.pop(0)
            if not value.isdigit() or int(value) < 1000:
                raise SystemExit(f"{key} takes a whole number of periods, at least 1000")
            opts["end_periods" if key == "--end-periods" else "stall_periods"] = int(value)
        elif key in ("--crosswind-params", "--step-s", "--couple-every", "--periods") and rest:
            value = rest.pop(0)
            if key == "--crosswind-params":
                if value != "land":
                    raise SystemExit("--crosswind-params takes 'land'")
                opts["crosswind"] = "land"
            elif key == "--step-s":
                opts["step_s"] = float(value)
            elif key == "--periods":                   # addendum 4 (H7-0): a window, P1 then not judged
                opts["periods"] = int(value)
            else:
                opts["couple_every"] = int(value)
        else:
            raise SystemExit(f"f3d.py tables: unknown or incomplete option {key}")
    if any(k in wind for k in ("replayed_phase", "replayed_scale", "replayed_kite_only")) and "replayed_wake" not in wind:
        raise SystemExit("--replayed-phase, --replayed-scale and --replayed-kite-only go with --replayed-wake")   # add 42
    if "replayed_wake" in wind and any(k in wind for k in ("shear", "turbulence", "iec", "wind_speed")):
        raise SystemExit("--replayed-wake goes without another wind field and without --wind-speed")
    if sum(k in wind for k in ("shear", "turbulence", "iec")) > 1:
        raise SystemExit("give one wind field: --wind-shear-exponent, --turbulence or --iec")
    if ("turbulence_t0" in wind and "turbulence" not in wind) or ("iec_start" in wind and "iec" not in wind):
        raise SystemExit("--turbulence-t0 goes with --turbulence, --iec-start with --iec")
    if "turbulence_ramp" in wind and "turbulence" not in wind:                                  # rev 7 add 45
        raise SystemExit("--turbulence-ramp goes with --turbulence")
    if "iec_ecd_gust" in wind and wind.get("iec") != "extreme_coherent_gust_with_direction_change":   # rev 7 add 33
        raise SystemExit("--iec-ecd-gust goes with --iec extreme_coherent_gust_with_direction_change")
    if "turbulence" in wind and "wind_speed" in wind:
        raise SystemExit("--wind-speed and --turbulence: the field brings its own mean wind; give one")
    if "iec_ramp" in wind:                             # add 38 supplement 1
        from openfawe.ground.iec_wind import RAMPED_CASES
        if wind.get("iec") not in RAMPED_CASES or "iec_start" not in wind or not wind["iec_ramp"] > 0.0:
            raise SystemExit(f"--iec-ramp R (> 0) goes with --iec-start and --iec {' or '.join(RAMPED_CASES)}")
    if opts.get("park_storm") and (not opts["periods"] or any(k in opts for k in ("seat", "park", "return_period",
                                                                                 "force_reel_after_s"))):
        raise SystemExit("--park-storm needs --periods N and goes without --seat, --park, --return-period, --force-reel-after")
    if "end_periods" in opts and opts["periods"]:      # rev 7 add 53
        raise SystemExit("--end-periods goes without --periods")
    if wind:
        opts["wind"] = wind
    if "sea" in opts and set(opts["sea"]) != {"hs_m", "tp_s"}:
        raise SystemExit("--sea-hs and --sea-tp go together")
    if ("sea" in opts or "wave_seed" in opts) and VARIANTS.get(argv[2]) not in ("regular", "jonswap"):
        raise SystemExit("--sea-hs, --sea-tp and --wave-seed go with oc3-spar-regular or oc3-spar-jonswap")
    return opts


def park_read(parked, plain=None):
    """Addendum 28 (PK-5's reading, report only): the latch and the end of a table whole flight flown with ``--park on``
    (the folder ``parked``); with ``plain`` (the same flight without the option) also the records before the latch
    against the plain flight's, key by key, and how much earlier the parked flight ends."""
    import gzip
    import landing_read as LR
    parked = Path(parked)
    final = json.loads((parked/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
    names = LR.mode_names(final)
    report = dict(end=final["end"], rules=final["settings"].get("park"), records=0, parked_records=0, latches=0)
    other = None if plain is None else gzip.open(Path(plain)/"f3a-records.jsonl.gz", "rt", encoding="utf-8")
    latch, run_start, last_mode, differing, keys, compared = None, None, None, 0, set(), 0
    worst = dict(position_m=0.0, attitude=0.0)
    try:
        with gzip.open(parked/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                report["records"] += 1
                if r["flight_mode"] != last_mode:              # the start of the unbroken run of this mode
                    run_start, last_mode = r["k"], r["flight_mode"]
                if latch is None and other is not None:
                    twin = json.loads(next(other))
                    bad = [key for key in set(r) & set(twin) if key != "park_latch" and r[key] != twin[key]]
                    if "park_latch" in r:
                        report["the_latch_record_differs_in"] = sorted(bad)
                    else:
                        compared += 1
                        if bad or twin["k"] != r["k"]:
                            differing += 1
                            keys.update(bad)
                if "park_latch" in r:
                    report["latches"] += 1
                    if latch is None:
                        latch = r["park_latch"]
                        report["mode_run_start"] = run_start
                        report["latch_after_the_mode_s_start_periods"] = r["k"] - run_start
                elif r.get("parked"):
                    report["parked_records"] += 1
                    worst["position_m"] = max(worst["position_m"], r["park_position_error_m"])
                    worst["attitude"] = max(worst["attitude"], r["park_attitude_error"])
        if latch is not None:
            speeds = [float(np.linalg.norm(v)) for v in latch["relative_velocity_g_m_s"]]
            report["latch"] = dict({k: latch[k] for k in ("period", "flight_mode", "contacts_closed", "closed",
                                                           "fastest_closed_speed_m_s", "tension_anchor_N", "thrust_command_N",
                                                           "gain_ramp_scale", "position_platform_m")},
                                   contactor_speeds_m_s=speeds, relative_velocity_g_m_s=latch["relative_velocity_g_m_s"])
            report["carried_error_max"] = worst
        if other is not None:
            plain_final = json.loads((Path(plain)/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
            report["against_plain"] = dict(records_before_the_latch=compared, differing_periods=differing,
                                           differing_keys=sorted(keys), plain_end=plain_final["end"],
                                           periods_earlier=plain_final["end"]["period"] - final["end"]["period"])
    finally:
        if other is not None:
            other.close()
    report["mode_names"] = {str(k): v for k, v in names.items()} if latch is None else None
    return report


def park_job(out, parked, plain=None):
    """``park PARKED [PLAIN]`` (sibling job folders): ``park_read`` beside the parked run's own verdicts (P1, E3, the
    platform's offset: its ``history.json``). ``passed``: ended ``parked`` with one latch, the run's own verdict passed,
    and - with PLAIN - no record before the latch differs from the plain flight's."""
    row = park_read(out.parent/parked, None if plain is None else out.parent/plain)
    own = _history(out.parent/parked)
    row["run"] = dict(passed=own.get("passed"), offset_ok=own.get("offset_ok"), max_platform_offset_m=own.get("max_platform_offset_m"),
                      P1=(own.get("judgement") or {}).get("P1", {}).get("passed"), E3=(own.get("judgement") or {}).get("E3", {}).get("passed"),
                      variant=own.get("variant"), return_period=own.get("return_period"), code=own.get("code_start"))
    row["passed"] = bool(row["end"].get("reason") == "parked" and row["latches"] == 1 and own.get("passed") is True
                         and ("against_plain" not in row or (row["against_plain"]["differing_periods"] == 0
                                                             and row["against_plain"]["records_before_the_latch"] > 0)))
    return row


def seat_read(folder):
    """Addendum 37 (SE-3's reading): the engagement, the latch and the pull of a table whole flight flown with
    ``--seat on``, from its records (one pass; the records are not kept)."""
    import gzip
    import numpy as np
    folder = Path(folder)
    final = json.loads((folder/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
    report = dict(end=final["end"], settings=final["settings"].get("seat"), records=0, engage=None, latch=None,
                  reference=None, pulled_periods=0, max_force_N=0.0, max_moment_Nm=0.0, max_position_error_m=0.0,
                  max_angle_error_rad=0.0, parked_records=0, max_park_position_error_m=0.0, reopened=[])
    closed_before = None
    with gzip.open(folder/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            report["records"] += 1
            if "seat_reference" in r:
                report["reference"] = r["seat_reference"]
            if "seat_engage" in r:
                report["engage"] = r["seat_engage"]
            if "seat_force_N" in r:
                report["pulled_periods"] += 1
                report["max_force_N"] = max(report["max_force_N"], float(np.linalg.norm(r["seat_force_N"])))
                report["max_moment_Nm"] = max(report["max_moment_Nm"], float(np.linalg.norm(r["seat_moment_Nm"])))
                report["max_position_error_m"] = max(report["max_position_error_m"], r["seat_position_error_m"])
                report["max_angle_error_rad"] = max(report["max_angle_error_rad"], r["seat_angle_error_rad"])
                closed = r["seat_contacts_closed"]
                if closed_before is not None:
                    report["reopened"] += [dict(period=r["k"], contactor=i) for i, (a, b) in enumerate(zip(closed_before, closed))
                                           if a and not b]
                closed_before = closed
            if "seat_latch" in r:
                report["latch"] = r["seat_latch"]
            if r.get("parked"):
                report["parked_records"] += 1
                report["max_park_position_error_m"] = max(report["max_park_position_error_m"], r["park_position_error_m"])
    report["reopenings"] = len(report["reopened"])
    report["reopened"] = report["reopened"][:50]
    return report


def seat_job(out, seated, plain=None):
    """``seat SEATED [PLAIN]`` (sibling job folders): SE-3 - ``seat_read`` beside the run's own verdicts (P1, E3: its
    ``history.json``), and with PLAIN (the same flight without the option) the difference of the whole flight's ground
    energy. ``passed``: ended ``seated`` with a latch, P1 and E3 passed, every contactor's first closing after the
    engagement at most 0.3 m/s against the platform."""
    from openfawe.ground import seat as SE
    row = seat_read(out.parent/seated)
    own = _history(out.parent/seated)
    judgement = own.get("judgement") or {}
    weight = 9.81*1692.3
    row["run"] = dict(passed=own.get("passed"), P1=judgement.get("P1", {}).get("passed"), E3=judgement.get("E3", {}).get("passed"),
                      ground_energy_J=judgement.get("ground_energy_J"), max_platform_offset_m=own.get("max_platform_offset_m"),
                      variant=own.get("variant"), return_period=own.get("return_period"), code=own.get("code_start"))
    latch = row["latch"] or {}
    firsts = latch.get("first_closings") or []
    row["closings_slow"] = len(firsts) == 3 and all(f["speed_m_s"] <= SE.CLOSING_SPEED_BOUND_M_S for f in firsts)
    row["max_force_over_weight"] = row["max_force_N"]/weight
    if plain is not None:
        other = (_history(out.parent/plain).get("judgement") or {}).get("ground_energy_J")
        row["plain"] = dict(run=plain, ground_energy_J=other,
                            difference_J=None if other is None or row["run"]["ground_energy_J"] is None
                            else row["run"]["ground_energy_J"] - other)
    row["passed"] = bool(row["end"].get("reason") == "seated" and latch and row["run"]["P1"] is True
                         and row["run"]["E3"] is True and row["closings_slow"])
    return row


def landing_job(out, names):
    """Addendum 19: for each sibling job folder NAME (or an ``imam_vortex`` unit NAME/unit-N), the landing reading
    (``landing_read.landing``) and, when the flight has a return period (``flight_facts``), the recovery reading; one
    small file each in ``out``. The records are the
    folder's (or its ``flight`` subfolder's) ``f3a-records.jsonl.gz`` with ``.final.json``, or ``records.jsonl.gz`` with
    the settings of ``history.json``."""
    import landing_read as LR
    rows = {}
    for name in names:
        folder = out.parent/name
        try:
            place = next((p for p in (folder, folder/"flight") if (p/"f3a-records.jsonl.gz").exists()
                          or (p/"records.jsonl.gz").exists()), None)
            if place is None:
                raise FileNotFoundError("no records")
            if (place/"f3a-records.jsonl.gz").exists():
                records = LR.read(place/"f3a-records.jsonl.gz")
                modes = LR.mode_names(json.loads((place/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8")))
                source = "the final file"
            else:                                      # addendum 26 supplement 1: a vortex-path folder has no table of
                modes = {}                             # the modes' names; its records carry them
                records = LR.read(place/"records.jsonl.gz", modes)
                source = "the records"
                if not modes:
                    modes, source = LR.mode_names(_history(place)), "history.json"
            if not modes:
                raise ValueError("no names of the flight modes (neither a final file's nor the records' own)")
            report = LR.landing(records, modes)
            report["mode_names_from"] = source
            period = flight_facts(folder)[1]
            if period is not None:
                report["recovery"] = LR.recovery(records, modes, period)
            (out/f"landing-{name.replace('/', '--')}.json").write_text(json.dumps(report, indent=1, default=float) + "\n",
                                                                      encoding="utf-8")
            rows[name] = report
        except Exception as error:                     # noqa: BLE001 - one run's failure does not stop the others
            rows[name] = dict(error=f"{type(error).__name__}: {error}")
    return rows


P1_ENDS = ("gain_ramp_done", "descend_timeout", "parked", "seated")   # turnkey_checks.p1; "parked": addendum 28 (PK-5);
                                                                    # "seated": addendum 37 (SE-3)


def judge_whole(folder, returncode, end, vsm_modes, return_period=None):
    """Addendum 21: a vortex-path whole flight (``records.jsonl.gz`` in ``folder``) judged record by record, the records
    not kept: P1 as ``turnkey_checks.p1``, E3 as ``f3a.judge_flight``, periods and ground energy by mode (by
    ``flight_mode``, as ``f3a.judge_flight``), load sources by mode (by ``whole_mode``, the mode the source was chosen
    by), the platform's largest horizontal offset (``platform_offset``'s way), the landing and recovery readings (the
    keys ``landing_read`` uses are kept). ``end`` is the flight's end (None: no final file), ``vsm_modes`` the modes the
    settings give to the vortex method. The modes' names by number are the records' own (addendum 26 supplement 1)."""
    import gzip
    import landing_read as LR
    import power_energy_checks as PE
    from openfawe.floating.platform_body import RigidPlatform
    reasons, names, kept, by_number = [], {}, [], {}
    first = dict(non_finite=None, incomplete=None, tether_release=None, operator_flag=None)
    e3 = dict(worst_over_bound=0.0, worst_period=None, failing=0, periods=0)
    modes, energy, sources = {}, {}, {}
    start, offset, count, last = None, 0.0, 0, None
    with gzip.open(Path(folder)/"records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            count, last = count + 1, r["k"]
            for key, hit in (("non_finite", bool(r.get("non_finite"))), ("incomplete", bool(r.get("incomplete"))),
                             ("tether_release", bool(r["tether_release"])), ("operator_flag", any(r["operator_flags"]))):
                if hit and first[key] is None:
                    first[key] = r["k"]
            if "power_storage_integral_J" in r:
                res, scale, _ = PE.e3_period(r)
                ratio = abs(res)/(PE.E3_REL*scale + PE.E3_ABS)
                e3["periods"] += 1
                if ratio > e3["worst_over_bound"]:
                    e3["worst_over_bound"], e3["worst_period"] = ratio, r["k"]
                e3["failing"] += ratio > 1.0
            LR.learn(names, r)                        # addendum 26 supplement 1: (controller_flight_mode, whole_mode)
            tally = by_number.setdefault(int(r["flight_mode"]), [0, 0.0])      # periods and ground energy by flight_mode,
            tally[0] += 1                                                      # as f3a.judge_flight; named after the read
            tally[1] += float(r.get("power_ground_energy_J") or 0.0)
            mode = r.get("whole_mode") or str(r["flight_mode"])                # the load source goes by the hook's own mode
            by = sources.setdefault(mode, {})
            by[str(r.get("load_source"))] = by.get(str(r.get("load_source")), 0) + 1
            if "base_x" in r:
                place, _, _, _ = RigidPlatform.pose(np.asarray(r["base_x"], dtype=float))
                start = place.copy() if start is None else start
                offset = max(offset, float(np.hypot(*(place[:2] - start[:2]))))
            kept.append({k: r[k] for k in LR.KEEP if k in r})
    for number, (periods, joules) in by_number.items():
        name = names.get(number, str(number))
        modes[name] = modes.get(name, 0) + periods
        energy[name] = energy.get(name, 0.0) + joules
    if returncode != 0:                                # the reasons in turnkey_checks.p1's words and order
        reasons.append(f"child exit code {returncode}")
    if end is None:
        end = dict(reason="failure", type="the child process ended without its final file (an assert of the library, or a crash)",
                   last_recorded_period=last, failing_period=None if last is None else last + 1)
        reasons.append(f"no final file: {end}")
    elif end["reason"] not in P1_ENDS:
        reasons.append(f"end reason {end['reason']}: {end}")
    if first["non_finite"] is not None:
        reasons.append(f"non-finite values from period {first['non_finite']}")
    if first["incomplete"] is not None:
        reasons.append("an incomplete record (a failure inside a period)")
    if first["tether_release"] is not None:
        reasons.append(f"tether_release at period {first['tether_release']}")
    if first["operator_flag"] is not None:
        reasons.append(f"an operator flag set at period {first['operator_flag']}")
    e3["passed"] = e3["failing"] == 0 and e3["periods"] > 0
    not_vsm = {m: {s: n for s, n in sources.get(m, {}).items() if s != "vsm"} for m in vsm_modes if m in sources}
    not_vsm = {m: v for m, v in not_vsm.items() if v}
    flown = [m for m in vsm_modes if m in sources]
    report = dict(what="OF-0011 rev 7 add 21: a vortex-path whole flight judged from its records", periods=count,
                  P1=dict(passed=not reasons, end=end, reasons=reasons), E3=e3, modes_periods=modes,
                  ground_energy_by_mode_J=energy, ground_energy_J=sum(energy.values()), load_sources_by_mode=sources,
                  vortex_modes_flown=flown, vortex_modes_not_all_vsm=not_vsm, vortex_all_vsm=bool(flown) and not not_vsm,
                  max_platform_offset_m=offset, offset_ok=offset <= MAX_OFFSET_M)
    report["landing"] = LR.landing(kept, names)
    if return_period is not None:
        report["recovery"] = LR.recovery(kept, names, return_period)
    report["passed"] = bool(report["P1"]["passed"] and e3["passed"] and report["offset_ok"] and report["vortex_all_vsm"])
    return report


def whole_job(out, names):
    """Addendum 21: ``judge_whole`` for each RUN (a sibling job folder of ``platform_flight.py``, or an ``imam_vortex``
    unit as RUN/unit-N); one file each in ``out``."""
    rows = {}
    for name in names:
        folder = out.parent/name
        try:
            if (folder/"child.json").exists() and not (folder/"history.json").exists():     # an imam_vortex unit
                child = json.loads((folder/"child.json").read_text(encoding="utf-8"))
                farm = folder.parent/"imam-vortex.json"
                unit = {}
                if farm.exists():
                    whole = json.loads(farm.read_text(encoding="utf-8"))
                    unit = whole["run"]["units"].get(folder.name.split("-")[-1], {})
                    child.setdefault("return_period", whole.get("return_period"))
                code = 0 if unit.get("status", "done") == "done" else 1
                end, settings, period = child.get("end"), child.get("settings") or {}, child.get("return_period")
            else:
                history = _history(folder)
                code, end, settings = history.get("returncode", 1), history.get("end"), history.get("settings") or {}
                period = history.get("return_period")
            report = judge_whole(folder, code, end, settings.get("vsm_modes") or [], period)
            (out/f"whole-{name.replace('/', '--')}.json").write_text(json.dumps(report, indent=1, default=float) + "\n",
                                                                     encoding="utf-8")
            rows[name] = {k: report[k] for k in ("passed", "periods", "P1", "E3", "vortex_all_vsm", "vortex_modes_not_all_vsm",
                                                 "max_platform_offset_m", "modes_periods", "ground_energy_J")}
            rows[name]["touchdown_k"] = ((report["landing"] or {}).get("descent") or {}).get("touchdown_k")
        except Exception as error:                     # noqa: BLE001 - one run's failure does not stop the others
            rows[name] = dict(passed=False, error=f"{type(error).__name__}: {error}")
    return rows


def flight_facts(folder):
    """(end, return period) of the flight in ``folder``: a job folder's own history.json (the return period also where
    a detached job's receipt holds it), or - an ``imam_vortex`` unit RUN/unit-N - its child.json with the farm's
    imam-vortex.json."""
    folder = Path(folder)
    if (folder/"child.json").exists() and not (folder/"history.json").exists():
        child = json.loads((folder/"child.json").read_text(encoding="utf-8"))
        period = child.get("return_period")
        farm = folder.parent/"imam-vortex.json"
        if period is None and farm.exists():
            period = json.loads(farm.read_text(encoding="utf-8")).get("return_period")
        return child.get("end"), period
    history = _history(folder)
    period = history.get("return_period")
    if period is None:
        period = (history.get("receipt") or {}).get("return_period")
    return history.get("end"), period


PEAK_ROW = ("tension_anchor_N", "tension_bridle_N", "airspeed_m_s", "motor_electrical_power_W", "platform_offset_m",
            "platform_pitch_rad", "mooring_horizontal_force_N")


def peaks_job(out, names):
    """Addendum 26 (C2-R3): ``peaks_read.read`` for each RUN (a sibling job folder of a table or vortex whole flight, or
    an ``imam_vortex`` unit as RUN/unit-N); one file each in ``out``, a few of the peaks in the job's history. Report
    only."""
    import peaks_read as PR
    rows = {}
    for name in names:
        folder = out.parent/name
        try:
            end, period = flight_facts(folder)
            report = PR.read(folder, period, end)
            (out/f"peaks-{name.replace('/', '--')}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
            row = dict(periods=report["periods"], return_period=period, outcome=report["outcome"],
                       whole_flight={k: report["whole_flight"]["peaks"][k] for k in PEAK_ROW})
            if period is not None:
                row["after_return"] = {k: report["after_return"]["peaks"][k] for k in PEAK_ROW}
            rows[name] = row
        except Exception as error:                     # noqa: BLE001 - one run's failure does not stop the others
            rows[name] = dict(error=f"{type(error).__name__}: {error}")
    return rows


def main(out_dir, argv):
    """Runner jobs: ``tables BUILD VARIANT [--crosswind-params land]``, ``gate RUN`` (RUN a sibling job folder),
    ``judge-p2v FIELD PLAIN`` (addendum 14: two sibling job folders), ``judge-h7-1 E E2 C B``, ``judge-g4 HOLD PLAIN``,
    ``landing RUN ...`` (addendum 19), ``park PARKED [PLAIN]`` (addendum 28), ``whole RUN ...`` (addendum 21: RUN a platform_flight job folder or an
    imam_vortex unit RUN/unit-N) or ``peaks RUN ...`` (addendum 26: the peak loads and their modes, report only)."""
    import f3a
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if len(argv) == 3 and argv[0] == "judge-p2v":          # addendum 14 (J-1): P2-V judged on the server, a gate
        report = judge_p2v(out.parent/argv[1], out.parent/argv[2], out/"p2v.json")
        history = dict(what="OF-0011 rev 7 add 14: P2-V judged where the runs are (judge_p2v, unchanged)",
                       field=argv[1], plain=argv[2], p2v=report, passed=report["passed"],
                       status="complete" if report["passed"] else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=str) + "\n", encoding="utf-8")
        return history
    if len(argv) == 5 and argv[0] == "judge-h7-1":         # addendum 19: H7-1 judged where the runs are (E E2 C B)
        e, e2, c, b = (out.parent/name for name in argv[1:])
        report = judge_h7_1(e, e2, c, b, out/"h7-1.json")
        history = dict(what="OF-0011 rev 7 add 19: H7-1 judged where the runs are (judge_h7_1, unchanged)",
                       E=argv[1], E2=argv[2], C=argv[3], B=argv[4], h7_1=report, passed=report["passed"],
                       status="complete" if report["passed"] else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) == 3 and argv[0] == "judge-g4":           # addendum 9's G4-1 judged where the runs are (HOLD PLAIN)
        report = judge_g4(out.parent/argv[1], out.parent/argv[2], out/"g4-1.json")
        history = dict(what="OF-0011 rev 7 add 9: G4-1 judged where the runs are", hold=argv[1], plain=argv[2],
                       g4_1=report, passed=report["passed"], status="complete" if report["passed"] else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) == 1 and argv[0] == "sw":                 # addendum 23: SW-1 where the job runs (node 3's package)
        report = sw(out)
        history = dict(what=report["what"], sw=report, passed=report["passed"],
                       status="complete" if report["passed"] else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=str) + "\n", encoding="utf-8")
        return history
    if len(argv) >= 2 and argv[0] == "whole":              # addendum 21: vortex-path whole flights judged where they are
        rows = whole_job(out, argv[1:])
        ok = all(row.get("passed") for row in rows.values())
        history = dict(what="OF-0011 rev 7 add 21: vortex-path whole flights judged where the records are", runs=rows,
                       passed=ok, status="complete" if ok else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) >= 2 and argv[0] == "peaks":              # addendum 26: peak loads and their modes (report only)
        rows = peaks_job(out, argv[1:])
        read_all = not any("error" in row for row in rows.values())
        history = dict(what="OF-0011 rev 7 add 26: peak loads and the modes they occur in, read where the records are "
                            "(report only; failed means a run could not be read)", runs=rows,
                       status="complete" if read_all else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) in (2, 3) and argv[0] == "park":          # addendum 28: PK-5's reading where the runs are
        history = dict(what="OF-0011 rev 7 add 28: the park's reading of a table whole flight (PK-5)", parked=argv[1],
                       plain=argv[2] if len(argv) == 3 else None, status="failed")
        try:
            history.update(park_job(out, *argv[1:]), status="complete")
        except Exception as error:                     # noqa: BLE001 - a run that cannot be read is reported
            history["error"] = f"{type(error).__name__}: {error}"
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) >= 2 and argv[0] == "validity":           # addendum 38: V-R1..V-R4 where the runs are
        import validity_read as VR
        history = dict(what="OF-0011 rev 7 add 38: validity of the recoveries, read where the records are",
                       runs_given=argv[1:], status="failed")
        try:
            history.update(VR.read([out.parent/name for name in argv[1:]]), status="complete")
        except Exception as error:                     # noqa: BLE001 - a run that cannot be read is reported
            history["error"] = f"{type(error).__name__}: {error}"
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) >= 4 and argv[0] == "storm" and argv[-2] == "--against":   # add 38 supp 1: C-3's reading
        import storm_read as SR
        history = dict(what="OF-0011 rev 7 add 38 supp 1 (C-3): case C, read where the records are", runs_given=argv[1:-2],
                       control=argv[-1], status="failed")
        try:
            history.update(SR.read([out.parent/name for name in argv[1:-2]], out.parent/argv[-1]), status="complete")
        except Exception as error:                     # noqa: BLE001 - a run that cannot be read is reported
            history["error"] = f"{type(error).__name__}: {error}"
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) in (2, 3) and argv[0] == "seat":          # addendum 37: SE-3's reading where the runs are
        history = dict(what="OF-0011 rev 7 add 37: the seat's reading of a table whole flight (SE-3)", seated=argv[1],
                       plain=argv[2] if len(argv) == 3 else None, status="failed")
        try:
            history.update(seat_job(out, *argv[1:]))
            history["status"] = "complete" if history["passed"] else "failed"
        except Exception as error:                     # noqa: BLE001 - a run that cannot be read is reported
            history["error"] = f"{type(error).__name__}: {error}"
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) >= 2 and argv[0] == "landing":            # addendum 19: the landing and recovery readings (report only)
        rows = landing_job(out, argv[1:])                  # report only; failed means a run could not be read
        history = dict(what="OF-0011 rev 7 add 19: landing (add 8) and recovery (add 7) readings where the runs are",
                       runs=rows, status="failed" if any("error" in row for row in rows.values()) else "complete")
        (out/"history.json").write_text(json.dumps(history, indent=1, default=float) + "\n", encoding="utf-8")
        return history
    if len(argv) == 2 and argv[0] == "gate":
        other = out.parent/argv[1]/"history.json"
        verdict = json.loads(other.read_text(encoding="utf-8")) if other.exists() else {}
        ok = bool(verdict.get("passed"))
        history = dict(what="OF-0011 rev 7 add 2, the gate of the land crosswind parameters' vortex flight", run=argv[1],
                       run_passed=ok, status="complete" if ok else "failed")
        (out/"history.json").write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
        return history
    opts = _table_options(argv, out=out)
    start = f3a.commit()
    history = dict(what="OF-0011 rev 7 add 2: a table whole flight with an F3d base", variant=argv[2],
                   crosswind_params=opts["crosswind"], step_s=opts["step_s"], tether_events=opts["tether_events"],
                   couple_every=opts["couple_every"], periods=opts["periods"], status="failed",
                   **({} if "wind" not in opts else dict(wind=opts["wind"])),           # addendum 6 (P2)
                   **({} if "return_period" not in opts else dict(return_period=opts["return_period"])),   # addendum 7
                   **({} if "hydro_hold" not in opts else dict(hydro_hold=opts["hydro_hold"])),            # addendum 9
                   **({} if "balance" not in opts else dict(balance=True)),                                # addendum 10
                   **({} if "park" not in opts else dict(park=opts["park"] or True)),                      # addendum 28
                   **({} if "force_reel_after_s" not in opts else dict(force_reel_after_s=opts["force_reel_after_s"])),  # 35
                   **({} if "seat" not in opts else dict(seat=True)),                                      # addendum 37
                   **({} if "park_storm" not in opts else dict(park_storm=True)),                          # add 38 supp 1
                   **({} if "sea" not in opts else dict(sea=opts["sea"])),                                 # addendum 24
                   **({} if "wave_seed" not in opts else dict(wave_seed=opts["wave_seed"])),
                   **{k: opts[k] for k in ("end_periods", "stall_periods") if k in opts},                # add 53
                   **({} if "air_density" not in opts else dict(air_density_kg_m3=opts["air_density"])))   # OF-0016 rev 7
    try:
        final, kind = fly_tables(out, argv[1], argv[2], **opts)
        judge = f3a.judge_flight if "end_periods" not in opts else f3a.judge_flight_stream    # rev 7 add 53
        judgement = None if opts["periods"] else judge(out, dict(returncode=0, final=final))
        offset = platform_offset(out/"f3a-records.jsonl.gz", kind)
        history.update(end=final["end"], records=final["records"], wall_s=final["wall_s"], judgement=judgement,
                       crosswind_swap=final["crosswind_swap"], ground_z_set=final["ground_z_set"], inputs=final["inputs"],
                       max_platform_offset_m=offset, offset_ok=offset <= MAX_OFFSET_M,
                       records_sha256=sha(out/"f3a-records.jsonl.gz"), status="complete",
                       passed=None if judgement is None else bool(judgement["P1"]["passed"] and judgement["E3"]["passed"]
                                                                  and offset <= MAX_OFFSET_M))
    except Exception as error:                         # noqa: BLE001 - reported in the receipt
        import traceback
        history["error"] = traceback.format_exc()[-3000:]
    history.update(code_start=start, code_end=f3a.commit())
    (out/"history.json").write_text(json.dumps(history, indent=1, default=str) + "\n", encoding="utf-8")
    return history


def _record_lines(folder):
    """The table runs' ``f3a-records.jsonl.gz``; a vortex-path run (platform_flight.py) has ``records.jsonl.gz``
    (addendum 14: judge-v3 on the whole flights)."""
    import gzip
    path = Path(folder)/"f3a-records.jsonl.gz"
    if not path.exists():
        path = Path(folder)/"records.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [line for line in stream if line.strip()]


def judge_v3(folder, out_path):
    """Addendum 10 (C1-V3): V3-a - every period's base-side tether force and point equal the record's terminal force
    and point bit for bit; V3-b (report) - the platform's kinetic energy change over each period against the trapezoid
    of the summed powers at its two ends, the window's sum of residuals over the sum of |tether power| dt."""
    from openfawe.ground.turnkey import PERIOD_S
    rows = [json.loads(line) for line in _record_lines(folder)]
    with_balance = [r for r in rows if r.get("base_balance")]
    same = [r for r in with_balance if r["base_balance"]["tether_force_g_N"] == r.get("terminal_force_Xg_N")
            and r["base_balance"]["tether_point_g_m"] == r.get("terminal_point_Xg_m")]
    residual, scale, worst = 0.0, 0.0, (0.0, None)
    for a, b in zip(with_balance, with_balance[1:]):
        if b["k"] != a["k"] + 1:
            continue
        pa, pb = sum(a["base_balance"]["powers_W"].values()), sum(b["base_balance"]["powers_W"].values())
        res = (b["base_balance"]["kinetic_J"] - a["base_balance"]["kinetic_J"]) - 0.5*(pa + pb)*PERIOD_S
        residual += res
        scale += 0.5*(abs(a["base_balance"]["powers_W"]["tether"]) + abs(b["base_balance"]["powers_W"]["tether"]))*PERIOD_S
        if abs(res) > abs(worst[0]):
            worst = (res, a["k"])
    report = dict(what="OF-0011 rev 7 add 10, C1-V3 (V3-a judged, V3-b report)", periods=len(rows),
                  periods_with_balance=len(with_balance), v3a_same=len(same),
                  v3a_passed=bool(with_balance and len(same) == len(with_balance)),
                  v3b_residual_J=residual, v3b_tether_work_abs_J=scale, v3b_ratio=residual/scale if scale else None,
                  v3b_worst_period_residual_J=worst[0], v3b_worst_k=worst[1])
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def judge_p2a(field_dir, plain_dir, out_path):
    """Addendum 6, P2-a: every period's record of the run with ``--wind-shear-exponent 0`` equal, key by key and bit
    by bit, to the run without a wind field (the JSON lines, written with sorted keys, compared as text)."""
    a, b = _record_lines(field_dir), _record_lines(plain_dir)
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    report = dict(what="OF-0011 rev 7 add 6, P2-a: the shear exponent 0 with an F3d base against no wind field",
                  periods=[len(a), len(b)], differing_periods=len(differing), first_differing=differing[:5],
                  passed=bool(len(a) == len(b) and len(a) > 0 and not differing))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def judge_p2c(gust_dir, nwp_dir, out_path, event_start=15.0):
    """Addendum 6, P2-c: the EOG run against the normal wind profile run - every period that starts before the event
    the same record, bit by bit; the first differing period starts at the event or within the environment's 0.1 s
    after it."""
    from openfawe.ground.turnkey import PERIOD_S
    a = [json.loads(line) for line in _record_lines(gust_dir)]
    b = [json.loads(line) for line in _record_lines(nwp_dir)]
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    t_first = None if first is None else a[first]["k"]*PERIOD_S
    before_same = all(x == y for x, y in zip(a, b) if x["k"]*PERIOD_S < event_start)
    report = dict(what="OF-0011 rev 7 add 6, P2-c: EOG from 15 s against the normal wind profile (F3d, tables)",
                  periods=[len(a), len(b)], event_start_s=event_start, before_event_same=before_same,
                  first_differing_k=None if first is None else a[first]["k"], first_differing_t_s=t_first,
                  passed=bool(len(a) == len(b) and before_same and t_first is not None
                              and event_start <= t_first < event_start + 0.1 + 1e-9))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def judge_rp(vortex_dir, tables_dir, plain_dir, out_path, return_period):
    """Addendum 20, RP-1 and RP-2: ``platform_flight.py --return-period P`` (hover window, tables) against ``f3d.py tables
    --return-period P`` - every key of the table run's records, bit by bit (``f3c_check.compare``, as P7-1); and the
    table run against the same flight without the option - the same before period P, the first difference at P, where
    the joystick's throttle is the return value against the crosswind value."""
    import f3c_check
    from openfawe.ground import turnkey as T
    P = int(return_period)
    with_p = [json.loads(line) for line in _record_lines(tables_dir)]
    plain = [json.loads(line) for line in _record_lines(plain_dir)]
    rp1 = f3c_check.compare(Path(vortex_dir)/"records.jsonl.gz", Path(tables_dir)/"f3a-records.jsonl.gz", len(with_p))
    first = next((i for i, (x, y) in enumerate(zip(with_p, plain)) if x != y), None)
    at = None if first is None else with_p[first]
    throttles = None if first is None else [at.get("joystick_throttle"), plain[first].get("joystick_throttle")]
    rp2 = dict(periods=[len(with_p), len(plain)], first_differing_k=None if at is None else at["k"], throttles=throttles,
               passed=bool(len(with_p) == len(plain) > P and at is not None and at["k"] == P
                           and throttles == [T.THROTTLE_RETURN, T.THROTTLE_CROSSWIND]))
    report = dict(what=f"OF-0011 rev 7 add 20, RP-1/RP-2: --return-period {P} on the vortex flight script against the "
                       "table driver, and against the flight without it", return_period=P, rp1=rp1, rp2=rp2,
                  passed=bool(rp1["passed"] and rp2["passed"]))
    Path(out_path).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def judge_h7_0(events_1ms, events_05ms, plain_1ms, out_path):
    """Addendum 4, H7-0: the tension at the anchor period by period, events on, 1 ms against 0.5 ms (judged: the largest
    difference <= 1 % of the window's largest tension); events off against on at 1 ms (report)."""
    import gzip

    def tension(folder):
        with gzip.open(Path(folder)/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
            return {json.loads(line)["k"]: json.loads(line)["tension_anchor_N"] for line in stream if line.strip()}
    e1, e2, p1 = tension(events_1ms), tension(events_05ms), tension(plain_1ms)
    ks = sorted(set(e1) & set(e2) & set(p1))
    top = max(abs(e1[k]) for k in ks)
    step = max(abs(e1[k] - e2[k]) for k in ks)
    events = max(abs(p1[k] - e1[k]) for k in ks)
    at = max(ks, key=lambda k: abs(e1[k] - e2[k]))
    report = dict(what="OF-0011 rev 7 add 4, H7-0: tether step with event location (2 000 periods, oc3-spar, tables)",
                  periods=len(ks), max_tension_N=top, step_difference_N=step, step_difference_at_k=at,
                  step_relative=step/top, limit_relative=0.01, events_off_minus_on_N=events, events_relative=events/top,
                  passed=bool(len(ks) > 0 and step <= 0.01*top))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def mode_statistics(folder):
    """Addendum 4 (H7-1): per flight mode of a table whole flight - periods, ground energy, mean and largest anchor
    tension, and the standard deviations of the platform's surge, heave and pitch (from ``base_x``)."""
    import gzip
    from openfawe.floating.platform_body import RigidPlatform
    folder = Path(folder)
    final = json.loads((folder/"f3a-records.jsonl.gz.final.json").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in final["settings"]["mode_names"].items()}
    acc = {}
    with gzip.open(folder/"f3a-records.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            m = names.get(r["flight_mode"], str(r["flight_mode"]))
            a = acc.setdefault(m, dict(periods=0, energy=0.0, tension=0.0, tension_max=0.0, s=[0.0]*3, ss=[0.0]*3))
            a["periods"] += 1
            a["energy"] += float(r.get("power_ground_energy_J") or 0.0)
            t = float(r["tension_anchor_N"])
            a["tension"] += t
            a["tension_max"] = max(a["tension_max"], t)
            p, R, _, _ = RigidPlatform.pose(np.asarray(r["base_x"], dtype=float))
            pitch = math.asin(max(-1.0, min(1.0, -R[0, 2]))) if R.shape == (3, 3) else 0.0
            for i, v in enumerate((p[0], p[2], pitch)):
                a["s"][i] += v
                a["ss"][i] += v*v
    out = {}
    for m, a in acc.items():
        n = a["periods"]
        std = [math.sqrt(max(0.0, a["ss"][i]/n - (a["s"][i]/n)**2)) for i in range(3)]
        out[m] = dict(periods=n, ground_energy_J=a["energy"], tension_mean_N=a["tension"]/n, tension_max_N=a["tension_max"],
                      surge_std_m=std[0], heave_std_m=std[1], pitch_std_rad=std[2])
    return out


H7_LIMITS = dict(periods_rel=0.01, periods_abs=50, energy_rel=0.01, energy_abs_J=1e5, tension_mean_rel=0.01,
                 tension_max_rel=0.03, motion_std_rel=0.02, motion_std_abs_m=0.005, pitch_std_abs_rad=1e-4)


def compare_modes(a, b):
    """Addendum 4's H7-1 bounds between two runs' ``mode_statistics`` (the worst of each and whether each holds)."""
    L = H7_LIMITS
    rows, ok = {}, True
    for m in sorted(set(a) | set(b)):
        if m not in a or m not in b:
            rows[m] = dict(missing=True)
            ok = False
            continue
        x, y = a[m], b[m]
        rel = lambda u, v: abs(u - v)/max(abs(u), abs(v), 1e-300)  # noqa: E731
        checks = dict(
            periods=abs(x["periods"] - y["periods"]) <= max(L["periods_abs"], L["periods_rel"]*x["periods"]),
            energy=abs(x["ground_energy_J"] - y["ground_energy_J"]) <= max(L["energy_abs_J"],
                                                                         L["energy_rel"]*abs(x["ground_energy_J"])),
            tension_mean=rel(x["tension_mean_N"], y["tension_mean_N"]) <= L["tension_mean_rel"],
            tension_max=rel(x["tension_max_N"], y["tension_max_N"]) <= L["tension_max_rel"],
            motion=all(rel(x[k], y[k]) <= L["motion_std_rel"] or abs(x[k] - y[k]) <= floor          # supplement:
                       for k, floor in (("surge_std_m", L["motion_std_abs_m"]), ("heave_std_m", L["motion_std_abs_m"]),
                                        ("pitch_std_rad", L["pitch_std_abs_rad"]))))                  # absolute floors
        rows[m] = dict(checks=checks, a=x, b=y)
        ok = ok and all(checks.values())
    return dict(passed=bool(ok), modes=rows)


def judge_g4(hold_dir, plain_dir, out_path):
    """Addendum 9, G4-1: the whole flight with the hydrodynamic loads held over a period against the one without - every
    mode's statistics within H7-1's bounds (``compare_modes``, unchanged), and the held flight's own P1, E3 and platform
    offset; the ratio of the wall times reported."""
    hold, plain = _history(hold_dir), _history(plain_dir)
    modes = compare_modes(mode_statistics(plain_dir), mode_statistics(hold_dir))
    own = bool(hold.get("judgement") and hold["judgement"]["P1"]["passed"] and hold["judgement"]["E3"]["passed"]
               and hold.get("offset_ok"))
    wall = None if not (hold.get("wall_s") and plain.get("wall_s")) else float(hold["wall_s"])/float(plain["wall_s"])
    report = dict(what="OF-0011 rev 7 add 9, G4-1: hydrodynamic loads held over a period against not held, whole flights",
                  limits=H7_LIMITS, modes=modes, held_flight_p1_e3_offset=own, wall_time_ratio_report_only=wall,
                  hold_setting=hold.get("hydro_hold"), plain_setting=plain.get("hydro_hold"),
                  passed=bool(modes["passed"] and own))
    Path(out_path).write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return report


def judge_h7_1(e_dir, e2_dir, c_dir, b_dir, out_path):
    """Addendum 4, H7-1: E against E2 (tether step) and E against C (coupling step) judged; B against E reported; every
    run's P1 and E3 (from its history.json)."""
    stats = {k: mode_statistics(d) for k, d in (("E", e_dir), ("E2", e2_dir), ("C", c_dir), ("B", b_dir))}
    runs = {k: _history(d) for k, d in (("E", e_dir), ("E2", e2_dir), ("C", c_dir), ("B", b_dir))}
    judged = {k: bool(h.get("judgement") and h["judgement"]["P1"]["passed"] and h["judgement"]["E3"]["passed"])
              for k, h in runs.items()}
    step, couple, events = compare_modes(stats["E"], stats["E2"]), compare_modes(stats["E"], stats["C"]), \
        compare_modes(stats["B"], stats["E"])
    report = dict(what="OF-0011 rev 7 add 4, H7-1: tether step, coupling step and event location in whole flights",
                  limits=H7_LIMITS, p1_e3=judged, step=step, couple=couple, events_report_only=events,
                  passed=bool(step["passed"] and couple["passed"] and judged["E"] and judged["E2"] and judged["C"]))
    Path(out_path).write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return report


# ----- F3d-T3 ------------------------------------------------------------------------------------------------------------
def held_forces(base, seconds=60.0):
    """HydroDyn's loads with the platform held at its static pose (zero velocity and acceleration), every 0.01 s."""
    x = np.asarray(base.x0, dtype=float)
    pos, vel = base.plat.openfast_motion(x)
    zero = [0.0]*6
    dt, out = 0.01, []
    n = int(round(seconds/dt))
    for i in range(n + 1):
        t = i*dt
        force, _ = base.hd.loads(t, list(pos), list(vel), zero)
        out.append([float(v) for v in force[:6]])
        if i < n:
            base.hd.update(t, t + dt, list(pos), list(vel), zero)
    return np.asarray(out)


def held_series(base, seconds=60.0):
    """Addendum 23: as ``held_forces``, with SeaState's ``Wave1Elev`` (the elevation at the platform reference point)."""
    x = np.asarray(base.x0, dtype=float)
    pos, vel = base.plat.openfast_motion(x)
    zero = [0.0]*6
    dt, forces, elevation = 0.01, [], []
    n = int(round(seconds/dt))
    for i in range(n + 1):
        t = i*dt
        force, channels = base.hd.loads(t, list(pos), list(vel), zero)
        forces.append([float(v) for v in force[:6]])
        elevation.append(float(channels["Wave1Elev"]))
        if i < n:
            base.hd.update(t, t + dt, list(pos), list(vel), zero)
    return dt*np.arange(n + 1), np.asarray(forces), np.asarray(elevation)


def fitted_frequency(t, signal, nominal, span=0.02):
    """The frequency (rad/s) of the least-squares fit ``c + a cos(w t) + b sin(w t)`` to ``signal``, searched within
    ``span`` of ``nominal`` (a scan, then a golden-section refinement); returns (w, the fit's largest residual)."""
    t, signal = np.asarray(t, dtype=float), np.asarray(signal, dtype=float)

    def residual(w):
        basis = np.column_stack([np.ones_like(t), np.cos(w*t), np.sin(w*t)])
        coefficients = np.linalg.lstsq(basis, signal, rcond=None)[0]
        return float(np.sum((basis@coefficients - signal)**2)), float(np.max(np.abs(basis@coefficients - signal)))
    grid = np.linspace(nominal*(1.0 - span), nominal*(1.0 + span), 801)
    best = int(np.argmin([residual(w)[0] for w in grid]))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    ratio = (math.sqrt(5.0) - 1.0)/2.0
    for _ in range(80):
        a, b = hi - ratio*(hi - lo), lo + ratio*(hi - lo)
        if residual(a)[0] < residual(b)[0]:
            hi = b
        else:
            lo = a
    w = 0.5*(lo + hi)
    return w, residual(w)[1]


def wave_number(omega, depth, g=9.80665):
    """k of ``omega**2 = g k tanh(k depth)`` (Newton from the deep-water value)."""
    k = omega*omega/g
    for _ in range(50):
        f = g*k*math.tanh(k*depth) - omega*omega
        df = g*math.tanh(k*depth) + g*k*depth/math.cosh(min(k*depth, 350.0))**2
        step = f/df
        k -= step
        if abs(step) <= 1e-15*k:
            break
    return k


def shifted_difference(t, origin, station, tau):
    """max |station(t) - origin(t - tau)| where both have data (origin interpolated linearly), and the samples used."""
    back = np.asarray(t) - tau
    inside = (back >= t[0]) & (back <= t[-1])
    if not np.any(inside):
        return None, 0
    return float(np.max(np.abs(np.asarray(station)[inside] - np.interp(back[inside], t, origin)))), int(np.count_nonzero(inside))


C2_SEAS = dict(severe=dict(hs_m=6.0, tp_s=10.0), extreme=dict(hs_m=13.8, tp_s=19.2))     # addendum 24 supplement 1
C2_HS_RELATIVE, C2_SEED_FRACTION = 0.08, 0.1


def up_crossing_period(t, signal):
    """The mean zero up-crossing period of ``signal`` about its mean (None with fewer than two crossings)."""
    s = np.asarray(signal, dtype=float) - float(np.mean(signal))
    ups = np.nonzero((s[:-1] < 0.0) & (s[1:] >= 0.0))[0]
    if len(ups) < 2:
        return None
    return float((t[ups[-1]] - t[ups[0]])/(len(ups) - 1))


def c2s(out_dir, hours=3.0, other_seed=987654321):
    """Addendum 24 supplement 1, C2-S1 and C2-S2: the two seas of conference paper 2 as HydroDyn reads them (platform
    held, HydroDyn's step 0.1 s, ``hours``): the file's values, 4 sigma of Wave1Elev against Hs; the seed (60 s: the same
    seed twice bit for bit, another seed different)."""
    from openfawe.floating import openfast_text as OT
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seconds = 3600.0*hours
    report = dict(what="OF-0011 rev 7 add 24 supplement 1, C2-S1/C2-S2: conference paper 2's seas (file values, 4 sigma "
                       "against Hs, the wave seed)", hours=hours, seas={})

    def held(tag, sea, seed, span, dt):
        built = make_base("oc3-spar-jonswap", out/tag, span + 30.0, dt=dt, sea=sea, **({} if seed is None else dict(wave_seed=seed)))
        try:
            text = OT.OpenFASTText.read(out/tag/"work"/"spar"/"5MW_OC3Spar_DLL_WTurb_WavesIrr"/"SeaState.dat")
            values = {key: str(text.scalar(key)) for key in ("WaveMod", "WaveHs", "WaveTp", "WavePkShp", "WaveSeed(1)", "WaveDir")}
            x = np.asarray(built["base"].x0, dtype=float)
            pos, vel = built["base"].plat.openfast_motion(x)
            zero, n = [0.0]*6, int(round(span/dt))
            forces, elevation = np.zeros((n + 1, 6)), np.zeros(n + 1)
            for i in range(n + 1):
                force, channels = built["base"].hd.loads(i*dt, list(pos), list(vel), zero)
                forces[i], elevation[i] = force[:6], channels["Wave1Elev"]
                if i < n:
                    built["base"].hd.update(i*dt, (i + 1)*dt, list(pos), list(vel), zero)
            return dt*np.arange(n + 1), forces, elevation, values
        finally:
            built["close"]()
    passed = True
    for name, sea in C2_SEAS.items():
        t, forces, elevation, values = held(name, sea, None, seconds, 0.1)
        hs = 4.0*float(elevation.std())
        file_ok = (_same(values["WaveMod"], "2") and _same(values["WaveHs"], repr(sea["hs_m"]))
                   and _same(values["WaveTp"], repr(sea["tp_s"])) and _same(values["WaveSeed(1)"], SEEDS[0]))
        entry = dict(sea=sea, file_values=values, file_ok=bool(file_ok), four_sigma_m=hs, relative_to_hs=hs/sea["hs_m"] - 1.0,
                     bound=C2_HS_RELATIVE, up_crossing_period_s=up_crossing_period(t, elevation),
                     elevation_max_m=float(elevation.max()), elevation_min_m=float(elevation.min()),
                     surge_force_std_N=float(forces[:, 0].std()), surge_force_max_N=float(np.abs(forces[:, 0]).max()),
                     heave_force_std_N=float(forces[:, 2].std()), samples=int(len(t)))
        entry["passed"] = bool(file_ok and abs(entry["relative_to_hs"]) <= C2_HS_RELATIVE)
        passed = passed and entry["passed"]
        report["seas"][name] = entry
    sea = C2_SEAS["severe"]
    _, _, first, v1 = held("seed-a1", sea, None, 60.0, 0.1)
    _, _, again, _ = held("seed-a2", sea, None, 60.0, 0.1)
    _, _, given, v3 = held("seed-a3", sea, int(SEEDS[0]), 60.0, 0.1)
    _, _, other, v4 = held("seed-b", sea, other_seed, 60.0, 0.1)
    seeds = dict(same_seed_bitwise=bool(np.array_equal(first, again)), default_seed_given_bitwise=bool(np.array_equal(first, given)),
                 other_seed=other_seed, other_seed_in_file=v4["WaveSeed(1)"], other_seed_max_difference_m=float(np.max(np.abs(other - first))),
                 needed_m=C2_SEED_FRACTION*sea["hs_m"])
    seeds["passed"] = bool(seeds["same_seed_bitwise"] and seeds["default_seed_given_bitwise"] and _same(v4["WaveSeed(1)"], str(other_seed))
                           and seeds["other_seed_max_difference_m"] >= seeds["needed_m"])
    report["C2-S2"] = seeds
    report["passed"] = bool(passed and seeds["passed"])
    (out/"f3d-c2s.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


SW_STATION = (400.0, 300.0)
SW_ELEVATION_M, SW_FORCE_RELATIVE = 1e-3, 2e-3


def sw(out_dir, station=SW_STATION, seconds=60.0):
    """Addendum 23, SW-1 (judged) and SW-2 (report): the regular sea held at the static pose - the station's elevation
    and heave force against the origin's shifted by tau = k d / omega; the JONSWAP sea's elevations at both places."""
    import f3b
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sea, t_max = makani_sea(), 1620.0
    beta = math.radians(sea["wave_dir_deg"])
    d = station[0]*math.cos(beta) + station[1]*math.sin(beta)
    report = dict(what="OF-0011 rev 7 add 23, SW-1/SW-2: the waves shifted to a unit's station (the farm-wave HydroDyn build)",
                  station_xy_m=list(station), sea=sea, distance_along_waves_m=d, seconds=seconds)

    def series(name, tag, station_xy=None, production_at_station=False):
        if production_at_station:                      # the control: the production library given the same place
            rtest = machine_paths()
            base, _ = f3b.spar_base(rtest, out/tag/"work", t_max, seastate_edit=seastate_edit(variant(name), t_max),
                                    hydrodyn_station=(station_xy, os.environ.get("OPENFAWE_HYDRODYN_LIB", str(CLOUD_LIBRARY))))
            close, library = (lambda: (base.hd.end(), base.moor.close())), "production"
        else:
            built = make_base(name, out/tag, t_max, **({} if station_xy is None else dict(station_xy=station_xy)))
            base, close, library = built["base"], built["close"], built["hydrodyn_library"]
        try:
            return (*held_series(base, seconds), library, float(base.hd.depth))
        finally:
            close()
    t, f0, e0, lib0, depth = series("oc3-spar-regular", "regular-origin")
    _, f1, e1, lib1, _ = series("oc3-spar-regular", "regular-station", station)
    _, _, e2, _, _ = series("oc3-spar-regular", "regular-station-production", station, production_at_station=True)
    nominal = 2.0*math.pi/sea["tp_s"]
    omega, fit_residual = fitted_frequency(t, e0, nominal)
    k = wave_number(omega, depth)
    tau = k*d/omega
    de, used = shifted_difference(t, e0, e1, tau)
    fz0, fz1 = f0[:, 2], f1[:, 2]
    dz, _ = shifted_difference(t, fz0, fz1, tau)
    amplitude = 0.5*float(fz0.max() - fz0.min())
    sw1 = dict(omega_nominal_rad_s=nominal, omega_fitted_rad_s=omega, fit_largest_residual_m=fit_residual, depth_m=depth,
               wave_number_rad_m=k, tau_s=tau, samples_compared=used,
               elevation_amplitude_m=0.5*float(e0.max() - e0.min()), elevation_max_difference_m=de,
               elevation_bound_m=SW_ELEVATION_M, heave_force_amplitude_N=amplitude, heave_force_max_difference_N=dz,
               heave_force_relative=None if dz is None else dz/amplitude, heave_force_bound_relative=SW_FORCE_RELATIVE,
               unshifted_difference_m=float(np.max(np.abs(e1 - e0))),      # how different the two places are (report)
               libraries=dict(origin=str(lib0), station=str(lib1), station_sha256=sha(lib1)),
               control_production_library_at_station_equals_origin=bool(np.array_equal(e2, e0)))
    sw1["passed"] = bool(used > 1000 and de is not None and de <= SW_ELEVATION_M and dz/amplitude <= SW_FORCE_RELATIVE)
    report["SW-1"] = sw1
    _, _, j0, _, _ = series("oc3-spar-jonswap", "jonswap-origin")
    _, _, j1, _, _ = series("oc3-spar-jonswap", "jonswap-station", station)
    report["SW-2"] = dict(std_origin_m=float(j0.std()), std_station_m=float(j1.std()),
                          max_difference_m=float(np.max(np.abs(j1 - j0))), note="report only")
    report["passed"] = sw1["passed"]
    (out/"f3d-sw.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def crossing_period(signal, dt):
    """The mean interval between upward zero crossings of the signal minus its mean."""
    s = signal - signal.mean()
    up = [i for i in range(1, len(s)) if s[i - 1] < 0.0 <= s[i]]
    times = [(i - 1 + (-s[i - 1])/(s[i] - s[i - 1]))*dt for i in up]
    return None if len(times) < 3 else float((times[-1] - times[0])/(len(times) - 1))


def axis_deg(fx, fy):
    """The principal axis of the horizontal force's fluctuation, degrees in [0, 180)."""
    a, b = fx - fx.mean(), fy - fy.mean()
    c = np.cov(np.vstack([a, b]))
    w, v = np.linalg.eigh(c)
    major = v[:, int(np.argmax(w))]
    return float(math.degrees(math.atan2(major[1], major[0])) % 180.0)


def t3(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(what="OF-0011 rev 7 add 1, F3d-T3: the seas are set (file read by HydroDyn; 60 s held)", seas={})
    sea = makani_sea()
    t_max = 1620.0
    passed = True
    for name in SPAR:
        kind = variant(name)
        built = make_base(name, out/kind, t_max)
        case = out/kind/"work"/"spar"/"5MW_OC3Spar_DLL_WTurb_WavesIrr"
        from openfawe.floating import openfast_text as OT
        text = OT.OpenFASTText.read(case/"SeaState.dat")
        want = wave_settings(kind, t_max)
        if kind != "still":
            want = dict(want, **{"WaveSeed(1)": SEEDS[0], "WaveSeed(2)": SEEDS[1]})
        read = {}
        for key in want:
            try:
                read[key] = str(text.scalar(key)) if hasattr(text, "scalar") else None
            except Exception as error:                 # noqa: BLE001 - reported
                read[key] = f"{type(error).__name__}: {error}"
        forces = held_forces(built["base"])
        built["close"]()
        fx, fy = forces[:, 0], forces[:, 1]
        entry = dict(file_values=read, wanted=want, inputs=built["inputs"], ground_z=built["ground_z"],
                     fx_range_N=[float(fx.min()), float(fx.max())], fy_range_N=[float(fy.min()), float(fy.max())],
                     fx_std_N=float(fx.std()), fy_std_N=float(fy.std()))
        same = all(_same(read.get(k), v) for k, v in want.items())
        entry["file_ok"] = same
        if kind == "still":
            scale = max(1.0, float(np.abs(forces[0, :3]).max()))
            dev = float(np.abs(forces[:, :3] - forces[0, :3]).max())
            entry.update(max_deviation_N=dev, check_ok=dev <= 1e-6*scale + 1.0)
        else:
            period = crossing_period(fx if abs(math.cos(math.radians(sea["wave_dir_deg"]))) > 0.5 else fy, 0.01)
            axis = axis_deg(fx, fy)
            want_axis = sea["wave_dir_deg"] % 180.0
            d_axis = abs((axis - want_axis + 90.0) % 180.0 - 90.0)
            entry.update(period_s=period, axis_deg=axis, axis_wanted_deg=want_axis, axis_error_deg=d_axis)
            if kind == "regular":
                entry["check_ok"] = (period is not None and abs(period/sea["tp_s"] - 1.0) <= 0.01 and d_axis <= 1.0)
            else:
                entry["check_ok"] = float(np.hypot(fx.std(), fy.std())) > 0.0 and d_axis <= 2.0
        passed = passed and same and entry["check_ok"]
        report["seas"][kind] = entry
    report["passed"] = bool(passed)
    report["sea"] = sea
    (out/"f3d-t3.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


# ----- F3d-T1, T2 judges ------------------------------------------------------------------------------------------------
TIMING = ("whole_solve_s", "wall_s")                  # library_check.TIMING


def _records(folder):
    import gzip
    with gzip.open(Path(folder)/"records.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _history(folder):
    path = Path(folder)/"history.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def judge_p2v(field_dir, plain_dir, out_path):
    """Addendum 6 supplement 1, P2-V: the vortex-path run with ``--wind-shear-exponent 0`` against the run without a
    wind field - every record, the timing keys left out, the same key by key and bit by bit; both runs complete with
    vortex periods."""
    a, b = _records(field_dir), _records(plain_dir)
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in TIMING}, sort_keys=True, default=float)  # noqa: E731
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if strip(x) != strip(y)]
    vortex = [sum(1 for r in rs if r.get("whole_model") == "vsm") for rs in (a, b)]
    report = dict(what="OF-0011 rev 7 add 6 supplement 1, P2-V: shear exponent 0 on the vortex path with an F3d base",
                  periods=[len(a), len(b)], vortex_periods=vortex, differing_periods=len(differing),
                  first_differing=differing[:5], history_status=[_history(field_dir).get("status"), _history(plain_dir).get("status")],
                  passed=bool(len(a) == len(b) and len(a) > 0 and min(vortex) > 0 and not differing))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def judge_r7_0(on_dir, off_dir, out_path):
    """Addendum 11, R7-0: with --record-ring-inflow on, every record (timing keys left out) equals the run without it
    key by key and bit by bit once the two new keys are taken out, and every record of the run with it has them."""
    new = ("whole_ring_inflow_body_m_s", "whole_ring_inflow_max_m_s")
    a, b = _records(on_dir), _records(off_dir)
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in TIMING and k not in new}, sort_keys=True,  # noqa: E731
                                 default=float)
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if strip(x) != strip(y)]
    have = sum(1 for r in a if all(k in r for k in new))
    vortex = [sum(1 for r in rs if r.get("whole_model") == "vsm") for rs in (a, b)]
    report = dict(what="OF-0011 rev 7 add 11, R7-0: the ring inflow record is read only", periods=[len(a), len(b)],
                  vortex_periods=vortex, differing_periods=len(differing), first_differing=differing[:5],
                  records_with_the_new_keys=have, off_has_them=sum(1 for r in b if any(k in r for k in new)),
                  passed=bool(len(a) == len(b) and len(a) > 0 and min(vortex) > 0 and not differing and have == len(a)
                              and not any(any(k in r for k in new) for r in b)))
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def judge_t1(f3d_dir, f3b_t_records, out_path, periods=2000):
    """T1: ``f3c_check.compare`` (F3c-1's comparison) of the F3d run's records against F3b-T's."""
    import f3c_check
    report = f3c_check.compare(Path(f3d_dir)/"records.jsonl.gz", f3b_t_records, periods)
    report.update(what="OF-0011 rev 7 add 1, F3d-T1: --floating oc3-spar (tables in perch and hover) against F3b-T",
                  f3d=str(f3d_dir), f3b_t=str(f3b_t_records), history_status=_history(f3d_dir).get("status"))
    Path(out_path).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def judge_t2a(fixed_dir, spar_dir, out_path, periods=2000):
    """T2 (fixed foundation): the run completes its periods, the base's state never changes, and the ground_z the
    controller is given equals the spar's."""
    rows = _records(fixed_dir)
    base = [r.get("base_x") for r in rows]
    constant = len(base) > 0 and all(b == base[0] for b in base)
    fixed = json.loads((Path(fixed_dir)/"floating-inputs.json").read_text(encoding="utf-8"))
    spar = json.loads((Path(spar_dir)/"floating-inputs.json").read_text(encoding="utf-8"))
    same_z = fixed["ground_z"] == spar["ground_z"] and fixed["ground_z_set"]["after"] == spar["ground_z_set"]["after"]
    contiguous = [r["k"] for r in rows] == list(range(len(rows)))
    report = dict(what="OF-0011 rev 7 add 1, F3d-T2: --floating oc3-spar-fixed", periods=len(rows), contiguous=contiguous,
                  base_constant=constant, ground_z=[fixed["ground_z"], spar["ground_z"]],
                  ground_z_set=[fixed["ground_z_set"], spar["ground_z_set"]],
                  history_status=_history(fixed_dir).get("status"),
                  passed=bool(len(rows) == periods and contiguous and constant and same_z))
    Path(out_path).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def judge_t2b(plain_dir, frozen_dir, out_path):
    """T2's land part (V2): every record of the land-fixed run equals the run without a base, the timing keys left out
    and, as F3-R2 (``f3a.r2``), the frozen base's own state ``base_x`` (absent without a base) dropped; both runs must
    have reached the vortex periods of their hover-shadow window."""
    a, b = _records(plain_dir), _records(frozen_dir)
    first, identical = None, 0
    for i, (x, y) in enumerate(zip(a, b)):
        x = {k: v for k, v in x.items() if k not in TIMING}
        y = {k: v for k, v in y.items() if k not in TIMING and k != "base_x"}
        if json.dumps(x, sort_keys=True, default=float) == json.dumps(y, sort_keys=True, default=float):
            identical += 1
        elif first is None:
            first = dict(line=i, k=x.get("k"), keys=sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))[:30])
    vortex = [sum(1 for r in rows if r.get("whole_shadow_source") == "vsm" or r.get("whole_model") == "vsm")
              for rows in (a, b)]
    ha, hb = _history(plain_dir), _history(frozen_dir)
    report = dict(what="OF-0011 rev 7 add 1 supplement, F3d-T2 land part (V2 on the vortex path, hover-shadow window)",
                  lines=[len(a), len(b)], identical=identical, first_difference=first, vsm_periods=vortex,
                  status=[ha.get("status"), hb.get("status")], active_from=[ha.get("active_from"), hb.get("active_from")],
                  passed=bool(len(a) == len(b) > 0 and identical == len(a) and first is None and min(vortex) > 0
                              and ha.get("status") == hb.get("status") == "complete"))
    Path(out_path).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def _same(read, want):
    if read is None:
        return False
    a, b = str(read).strip().strip('"').upper(), str(want).strip().strip('"').upper()
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "t3":
        print(json.dumps(t3(sys.argv[2]), indent=1, default=str))
    elif len(sys.argv) == 3 and sys.argv[1] == "c2s":                                     # addendum 24 supplement 1
        print(json.dumps({k: v for k, v in c2s(sys.argv[2]).items() if k != "what"}, indent=1, default=str))
    elif len(sys.argv) == 3 and sys.argv[1] == "sw":                                      # addendum 23 (SW-1, SW-2)
        print(json.dumps({k: v for k, v in sw(sys.argv[2]).items() if k in ("SW-1", "SW-2", "passed")}, indent=1, default=str))
    elif len(sys.argv) == 7 and sys.argv[1] == "judge-h7-1":
        print(json.dumps(judge_h7_1(*sys.argv[2:7])["passed"]))
    elif len(sys.argv) == 6 and sys.argv[1] == "judge-h7-0":
        print(json.dumps(judge_h7_0(*sys.argv[2:6]), indent=1))
    elif len(sys.argv) == 7 and sys.argv[1] == "judge-rp":                                # addendum 20 (RP-1, RP-2)
        print(json.dumps(judge_rp(*sys.argv[2:7])["passed"]))
    elif len(sys.argv) == 4 and sys.argv[1] == "judge-v3":                                # addendum 10 (C1-V3)
        print(json.dumps(judge_v3(*sys.argv[2:4]), indent=1, default=str))
    elif len(sys.argv) == 5 and sys.argv[1] in ("judge-p2a", "judge-p2c", "judge-p2v", "judge-r7-0"):  # addenda 6, 11
        fn = dict(zip(("judge-p2a", "judge-p2c", "judge-p2v", "judge-r7-0"), (judge_p2a, judge_p2c, judge_p2v, judge_r7_0)))[sys.argv[1]]
        print(json.dumps(fn(*sys.argv[2:5]), indent=1, default=str))
    elif len(sys.argv) == 5 and sys.argv[1] in ("judge-t1", "judge-t2a", "judge-t2b"):
        fn = dict(zip(("judge-t1", "judge-t2a", "judge-t2b"), (judge_t1, judge_t2a, judge_t2b)))[sys.argv[1]]
        print(json.dumps(fn(*sys.argv[2:5]), indent=1, default=str))
    else:
        raise SystemExit(__doc__)
