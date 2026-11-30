# Makani controller library for Windows x86-64, offshore parameters, without GSL (OpenFAWE Studio 2.0.0)

OF-0018 addendum 10 (`docs/tasks/OF-0018-release-v2-20261126/contract.zh.md`): the offshore counterpart of
`../makani-controller-win-nogsl` (OF-0013 section 3, decision 0057), for the Studio's floating and array flights.

- `lib/libmakani_full_controller.so`: a Windows DLL (PE32+, x86-64) under the name the binding opens from its own folder.
  It holds Makani's flight-controller C sources with the offshore test-site parameters (Makani's `kTestSiteNorway`, wing
  serial 8; Apache License 2.0, `../MAKANI-NOTICE.md`), compiled unchanged with MinGW-w64 - the object files are those of
  the GSL research build `../makani-controller-win-full-norway`, byte for byte - and OpenFAWE's own implementation of the
  few linear-algebra routines Makani's `common/c_math` calls through the GNU Scientific Library's interface
  (`docs/tasks/OF-0013-release-v1-20261112/nogsl/`, the same object file as in the land no-GSL library).
  **No GSL code is in it.**
- `lib/makani_full_controller_api.py`, `lib/makani_controller_api_layout.json`: the ctypes binding and the structure
  layout, byte-identical to the GSL offshore build's and to the land builds' (the API does not depend on the test site).
- Build: `nogsl/build_nogsl_windows.py` on the GSL offshore build (receipt
  `docs/tasks/OF-0018-release-v2-20261126/results/nogsl-norway/nogsl-norway-windows-build.json`). The DLL links twice to
  the same bytes; it imports only KERNEL32.dll and msvcrt.dll (not msvcrt's `_assert`).
- Checks: OF-0018 addendum 10, NG-1, NG-2, NG-3 (carried over from OF-0013's N3: the same subset object) and NG-5 (the
  whole floating flight on the first PC against the GSL build).

| file | SHA-256 |
|---|---|
| `lib/libmakani_full_controller.so` | 14441b2c59ddbeef738f4b765b3dab024c7201650e846b7370b431a7510d8f3b |
| `lib/makani_full_controller_api.py` | cc3e934f9dd7c717b10992d4e30ad109f99428c459ada855c5d3dcd503442416 |
| `lib/makani_controller_api_layout.json` | 76adf040021cde80434a46480446b845bff42cd100e76bcfa28d83761b5afd45 |
