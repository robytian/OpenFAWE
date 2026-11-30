"""Structural dynamics and aeroelasticity (OF-0012). Opt-in; nothing here is used by the existing models.

``MODULES`` registers every module with its role, as in ``openfawe.floating``: "product" modules make OpenFAWE's
structural models (Project Chrono 10.0.0 through PyChrono, conda-forge, BSD-3), "check" modules exist only to verify
them. A product module never imports a check module (``tests/test_structure_modules.py``). The product modules
that build structures need PyChrono, which lives in its own environment (OF-0012 contract); ``modal`` (the elastic modes
in a flight, addendum 17) needs numpy only - its mode shapes are a data file made once from the structure.
"""
MODULES = {
    "chrono_beam": "product",       # beams (Euler-Bernoulli, Timoshenko with 6x6 sections), statics, modes (Chrono)
    "chrono_assembly": "product",   # lumped masses, rigid links, constrained modes, mass properties (Chrono)
    "kite_structure": "product",    # KiteDef structure: KiteFAST's preprocessor transcribed (OF-0012 add 11-13)
    "modal": "product",             # elastic modes in mean axes: basis file, closed-form advance (add 17; numpy only)
    "beamdyn_files": "check",       # OpenFAST BeamDyn's r-test inputs and outputs (A2 reference)
    "kitefast_mbdyn": "check",      # KiteFAST's MBDyn model files of the M600 (A3 reference data)
}
