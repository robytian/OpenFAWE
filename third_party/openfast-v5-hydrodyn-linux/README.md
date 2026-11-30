# OpenFAST v5.0.0 HydroDyn C binding for Linux, with its Python interface and r-test's OC3 inputs

What this folder is for (OF-0011 revision 6 addenda 84-85): to run F3b (the offshore controller, the OC3 spar of F2-S and
the aircraft) on the Linux server (node 3), which has no OpenFAST build. Nothing in OpenFAWE reads it by default:
`openfawe.floating.openfast_libs` uses it only when `OPENFAWE_HYDRODYN_LIB` and `OPENFAWE_PYOPENFAST` point here.

| Path | What | Source |
|---|---|---|
| `lib/libhydrodyn_c_binding.so` | HydroDyn + SeaState C binding (5.66 MB) | OpenFAST v5.0.0, `openfast-v5.0.0-main-20260710-src.tar.gz` (sha256 2a3f3715d518eafb540e4e8d8a9242e571c677e9ee5e520dc5b7da0546d94579), built in the cloud on 2026-11-05: CMake Release, double precision, gfortran 13.3, the system LAPACK/BLAS (OF-0011 revision 0 addendum 4) |
| `pyOpenFAST/` | OpenFAST's Python interface (9 files, unchanged) | the same source, `glue-codes/python/pyOpenFAST` |
| `rtest-oc3/` | OC3 Hywind spar inputs (`5MW_OC3Spar_DLL_WTurb_WavesIrr` .dat/.fst, the blade file, `HydroData` Spar.1/.3/.hst) | OpenFAST r-test dd5feaa, `glue-codes/openfast` (the files `o2.copy_model` uses) |
| `lib-farmwave/libhydrodyn_c_binding.so` | **A modified build** of the same C binding (5.66 MB, sha256 554642da…): a platform away from the wave origin gets SeaState's `WaveFieldMod = 2` (the waves' phases shifted to its place, as FAST.Farm does for each turbine); at the origin it gives the same results as `lib/` bit for bit (OF-0011 revision 6 addendum 87, K-1) | the same source with `lib-farmwave/hydrodyn-c-binding-wavefieldmod.patch` applied (five added lines in `modules/hydrodyn/src/HydroDyn_C_Binding.f90`), built with the same options |
| `lib-farmwave/hydrodyn-c-binding-wavefieldmod.patch` | the change made to OpenFAST's source for that build | OpenFAWE (OF-0011 revision 6 addendum 87; revision 7 addendum 23) |
| `LICENSE-OpenFAST` | Apache License 2.0 | OpenFAST's source |
| `SHA256SUMS` | every file's SHA-256 | |

- Licence: OpenFAST and r-test are released under the Apache License 2.0 (`LICENSE-OpenFAST`); the files are
  redistributed unchanged, **except `lib-farmwave/libhydrodyn_c_binding.so`, which is built from a modified source**:
  the patch beside it is the whole change (Apache License 2.0, section 4(b): changed files are stated). It is used only
  where a unit of a multi-unit run is given its station (`f3d.make_base(station_xy=...)`, OF-0011 revision 7 addendum
  23); nothing loads it by default. Copyright: Alliance for Sustainable Energy, LLC (NREL) and the OpenFAST contributors.
- Runtime needs: glibc 2.35 or newer (the highest symbol version the library uses is GLIBC_2.35), and the shared
  libraries `libgfortran.so.5` (GFORTRAN_10 symbols), `liblapack.so.3`, `libblas.so.3` (Ubuntu 22.04: `libgfortran5`,
  `liblapack3`, `libblas3`). MoorDyn-C comes from PyPI: `pip install moordyn==2.7.2`.
- Use: `OPENFAWE_HYDRODYN_LIB=<this>/lib/libhydrodyn_c_binding.so OPENFAWE_PYOPENFAST=<this>` and r-test's directory
  `<this>/rtest-oc3` where a script asks for `glue-codes/openfast`.
