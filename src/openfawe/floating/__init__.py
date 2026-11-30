"""Floating platforms (OF-0011). Opt-in; nothing here is used by the land-based unit.

``MODULES`` registers every module of this package with its role (revision 6 addendum 32; ``README.zh.md`` explains
each): "product" modules make OpenFAWE's floating models, "check" modules exist only to verify them or to reproduce a
reference model. A product module never imports a check module (``tests/test_floating_modules.py``).
"""
MODULES = {
    # product: one code per job
    "frames": "product",            # OpenFAST's frame conventions (ours)
    "openfast_libs": "product",     # where OpenFAST v5.0.0's libraries are
    "platform_body": "product",     # the rigid platform (ours)
    "hydrodyn_files": "product",    # HydroDyn + SeaState from OpenFAST input files (OpenFAST v5.0.0)
    "seastate_binding": "product",  # SeaState waves anywhere (OpenFAST v5.0.0)
    "nemoh": "product",             # frequency-domain potential flow (Nemoh v3, separate program)
    "mesh_axisym": "product",       # panel meshes of axisymmetric bodies (ours)
    "mesh_gdf": "product",          # WAMIT .gdf (low order, B-splines) as Nemoh panels (ours)
    "moordyn_mooring": "product",   # the mooring: MoorDyn-C v2 (pip moordyn 2.7.2)
    "moordyn_farm": "product",      # one MoorDyn-C for a farm's shared mooring (OF-0011 F4a)
    "kitefast_mooring": "product",  # KiteFAST's offshore mooring as a MoorDyn v2 file (data)
    "openfast_text": "product",     # OpenFAST input files read and edited as text (ours)
    "wamit_qtf": "product",         # second-order QTF as WAMIT .12d/.12s for HydroDyn (ours)
    "floater_hydro": "product",     # mesh -> Nemoh -> WAMIT files, cached by sha256 (OF-0011 add 57)
    "wave_field": "product",        # waves anywhere from one point's elevation, for drawing (OF-0011 rev 7 add 30)
    # check: verification and reference models only
    "moordyn_f": "check",           # MoorDyn-F (OpenFAST v5.0.0): the reference against OpenFAST / FAST.Farm
    "makani_buoy": "check",         # R-M: Makani's buoy.cc / sea.cc reproduced (reference model of Makani's simulator)
    "hydrodyn_spar": "check",       # F1b: Makani's spar as a HydroDyn strip-theory model
    "coupled_buoy": "check",        # F1b: our coupling of Makani's buoy with HydroDyn
    "catenary": "check",            # M-0: analytic elastic catenary
    "hydrostar": "check",           # N-1h, N-4a: HydroStar result files (the owner's reference runs)
    "turnkey_base": "check",        # F3a: Makani's buoy (and a frozen base) under GS02 in run_turnkey (rev 6 add 73)
}
