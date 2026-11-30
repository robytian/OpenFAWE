"""The three-leg mooring of KiteFAST's offshore kite test case (OF-0011 F1c; revision 4 section 4.4), written as a
MoorDyn v2 input file.

Source: KiteFAST (NREL/Makani), ``glue-codes/kitefast/test_cases/kitemooring/moordyn_mooring.inp`` - an input file in
the old (v1) MoorDyn format, read in KiteFAST by its own MoorDyn (``modules/moordyn/src/MoorDyn_IO.f90``). Each leg is
an 80 m wire (fairlead side) joined at a free connection to a 490 m chain (anchor side). The conversion to the v2
format is recorded item by item in ``CONVERSION``; nothing is tuned.

Point numbering is the original one: anchors 1, 4, 7; connections 2, 5, 8; fairleads 3, 6, 9. Lines 1, 3, 5 are the
wires (end A at the connection, end B at the fairlead), lines 2, 4, 6 the chains (end A at the anchor).
"""

# Original line types: Name Diam MassDen EA BA Can Cat Cdn Cdt (v1 column order)
LINE_TYPES = (
    dict(name="wire", d=0.056, w=0.02e3, EA=197.960e6, BA=1e5, Can=1.0, Cat=0.5, Cdn=1.2, Cdt=0.008),
    dict(name="chain", d=0.144, w=0.126e3, EA=583.376e6, BA=1e5, Can=1.0, Cat=0.5, Cdn=2.6, Cdt=0.008),
)

# Original connections: Node Type X Y Z (M, V, FX, FY, FZ, CdA, CA all zero)
POINTS = (
    (1, "fixed", -460.0, 0.0, -217.25),
    (2, "connect", -25.7538, 0.0, -122.4496),
    (3, "vessel1", -4.250, 0.0, -45.5),
    (4, "fixed", 230.0, 398.370, -217.25),
    (5, "connect", 13.2406, 22.4945, -122.5593),
    (6, "vessel1", 2.125, 3.681, -45.5),
    (7, "fixed", 230.0, -398.37, -217.25),
    (8, "connect", 13.2406, -22.4944, -122.5593),
    (9, "vessel1", 2.125, -3.681, -45.5),
)

# Original lines: Line LineType UnstrLen NumSegs NodeAnch NodeFair
LINES = (
    (1, "wire", 80.0, 10, 2, 3),
    (2, "chain", 490.0, 20, 1, 2),
    (3, "wire", 80.0, 10, 5, 6),
    (4, "chain", 490.0, 20, 4, 5),
    (5, "wire", 80.0, 10, 8, 9),
    (6, "chain", 490.0, 20, 7, 8),
)

# Original solver options (value, name); see CONVERSION for the cbot line
OPTIONS = (
    ("0.001", "dtM"),
    ("3.0e6", "kbot"),
    ("3.0e5", "cbot"),
    ("220", "WtrDpth"),
    ("0.001", "dtIC"),
    ("60.0", "TmaxIC"),
    ("4.0", "CdScaleIC"),
    ("0.01", "threshIC"),
)

FAIRLEADS = (3, 6, 9)
WIRES = (1, 3, 5)
CHAINS = (2, 4, 6)
WATER_DEPTH = 220.0

TYPE_V2 = {"fixed": "Fixed", "connect": "Free", "vessel1": "Vessel"}

CONVERSION = (
    ("header", "title line 'UMaine semi-submersible ... OC5 Phase II'", "replaced by a line naming the source file",
     "the title of the original is left over from another model; the geometry is the kite buoy's"),
    ("NTypes, NConnects, NLines", "counts in the file", "dropped", "v2 counts the table rows"),
    ("line type columns", "Name Diam MassDen EA BA Can Cat Cdn Cdt",
     "Name Diam MassDen EA BA EI Cd Ca CdAx CaAx", "Cd = Cdn, Ca = Can, CdAx = Cdt, CaAx = Cat; EI = 0 (v1 has no "
     "bending stiffness); BA 1e5 is positive, i.e. an internal damping coefficient in N s in both formats"),
    ("MassDen", "0.02E3, 0.126E3", "20, 126 (kg/m)", "mass per length in air in both formats"),
    ("point types", "fixed, connect, vessel1", "Fixed, Free, Vessel",
     "Vessel points are coupled points: their positions are given at every coupling step"),
    ("point columns", "Node Type X Y Z M V FX FY FZ CdA CA", "ID Attachment X Y Z M V CdA CA",
     "FX FY FZ (all zero; v1 initial force guesses) dropped"),
    ("line columns", "Line LineType UnstrLen NumSegs NodeAnch NodeFair Flags",
     "ID LineType AttachA AttachB UnstrLen NumSegs Outputs", "AttachA = NodeAnch, AttachB = NodeFair; output flag "
     "'p' replaced by '-' (no per-line output files)"),
    ("cbot", "line '3.0e8 3.0e5    cbot'", "3.0e5 cbot",
     "KiteFAST's reader (MoorDyn_IO.f90, READ(Line,*) OptValue, OptString) takes '3.0e8' as the value and '3.0e5' as "
     "the name, which it does not recognise: it warns and cBot keeps whatever it held (no default in that version). "
     "We take 3.0e5, the number next to the label, which is also the default of OpenFAST's MoorDyn-F and of "
     "MoorDyn-C; reported, not tuned"),
    ("WtrDpth", "220 WtrDpth", "220 WtrDpth", "unchanged; anchors at z = -217.25 m are 2.75 m above the seabed, as in "
     "the original"),
    ("dtM, kbot, dtIC, TmaxIC, CdScaleIC, threshIC", "0.001, 3.0e6, 0.001, 60.0, 4.0, 0.01", "unchanged", ""),
    ("g, rho", "not in the file (KiteFAST passes them)", "9.81, 1025", "Makani's g (params_norway.json) and "
     "OpenFAST's usual sea-water density; also given to the MoorDyn-F driver"),
    ("outputs", "FairTen1-6, AnchTen1-3", "FairTen1-6, AnchTen1-6", "end B and end A tensions of every line"),
)


def _fmt(v):
    return repr(float(v))


def moordyn_v2_lines(fairleads=None, g=9.81, rho=1025.0, extra_options=(), nseg=None, dtm=None, extra_outputs=()):
    """The v2 input file as a list of lines. ``fairleads``: optional {point id: (x, y, z)} replacing the original
    fairlead coordinates (coupled points start there); ``extra_options``: (value, name) pairs appended; ``nseg``:
    optional {line type: number of segments} and ``dtm``: optional mooring time step, for the convergence study of
    revision 5 (M-2). The defaults give the converted original file unchanged."""
    pos = {p[0]: p[2:5] for p in POINTS}
    if fairleads:
        for k, v in fairleads.items():
            pos[k] = tuple(float(c) for c in v)
    out = [
        "--------------------- MoorDyn Input File ------------------------------------",
        "OpenFAWE OF-0011 F1c: KiteFAST kitemooring/moordyn_mooring.inp converted to the v2 format (kitefast_mooring.py)",
        "FALSE    Echo      - echo the input file data (flag)",
        "----------------------- LINE TYPES ------------------------------------------",
        "Name     Diam     MassDen     EA        BA/-zeta   EI   Cd   Ca   CdAx   CaAx",
        "(-)      (m)      (kg/m)      (N)       (N-s/-)    (-)  (-)  (-)  (-)    (-)",
    ]
    for t in LINE_TYPES:
        out.append(" ".join([t["name"], _fmt(t["d"]), _fmt(t["w"]), _fmt(t["EA"]), _fmt(t["BA"]), "0.0",
                             _fmt(t["Cdn"]), _fmt(t["Can"]), _fmt(t["Cdt"]), _fmt(t["Cat"])]))
    out += [
        "---------------------- POINTS -----------------------------------------------",
        "ID       Attachment  X        Y        Z       M     V      CdA    CA",
        "(-)      (-)         (m)      (m)      (m)     (kg)  (m^3)  (m^2)  (-)",
    ]
    for pid, typ, *_ in POINTS:
        x, y, z = pos[pid]
        out.append(" ".join([str(pid), TYPE_V2[typ], _fmt(x), _fmt(y), _fmt(z), "0", "0", "0", "0"]))
    out += [
        "---------------------- LINES ------------------------------------------------",
        "ID       LineType  AttachA  AttachB   UnstrLen   NumSegs   Outputs",
        "(-)      (-)       (-)      (-)       (m)        (-)       (-)",
    ]
    for lid, typ, length, n, a, b in LINES:
        n = n if not nseg else int(nseg.get(typ, n))
        out.append(" ".join([str(lid), typ, str(a), str(b), _fmt(length), str(n), "-"]))
    out.append("---------------------- OPTIONS ----------------------------------------------")
    opts = OPTIONS if dtm is None else tuple((repr(float(dtm)), nm) if nm == "dtM" else (v, nm) for v, nm in OPTIONS)
    for value, name in opts + ((repr(float(g)), "g"), (repr(float(rho)), "rho")) + tuple(extra_options):
        out.append(f"{value}   {name}")
    out.append("------------------------ OUTPUTS --------------------------------------------")
    out += [f"FairTen{i}" for i in range(1, 7)] + [f"AnchTen{i}" for i in range(1, 7)] + list(extra_outputs)
    out += ["END", "------------------------- need this line --------------------------------------"]
    return out
