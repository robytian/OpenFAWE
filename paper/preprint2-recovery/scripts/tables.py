"""Tables 3, 4 and 5, printed from the files of data/.

    python paper/preprint2-recovery/scripts/tables.py
"""
import json

import style as S
from figures import FLIGHTS, PEAK, QUANT, RETURN_S, series

F2 = json.loads((S.DATA/"flexible-kite.json").read_text())["runs"]
CASES = [("10-1", "ECD 10 m/s, 1 m/s"), ("8-4", "ECD 8 m/s, 4 m/s")]


def table3():
    """Recovery times and peaks after the return command.

    The times are read from the flight mode in the 0.1 s series: until HoverTransOut begins, the wait in mode
    HoverPrepTransformGsDown, and until the last record. The peaks are those of the 0.01 s records."""
    print("Table 3\nflight               to TransOut (s)  wait (s)  recovery (s)  tension (kN)  airspeed (m/s)  offset (m)  "
          "pitch (deg)  mooring (kN)")
    for name, label in FLIGHTS:
        s = series(name)
        sel = s["t"] >= RETURN_S - 1e-9
        t = s["t"][sel] - RETURN_S
        spans = [(a, b, S.MODE_NAMES[c]) for a, b, c in S.mode_spans(t, s["mode"][sel])]
        out = next(a for a, _, m in spans if m == "HoverTransOut")
        wait = sum(b - a for a, b, m in spans if m == "HoverPrepTransformGsDown")
        v = [abs(PEAK[name][q]["value"])*sc for q, sc, _ in QUANT]
        print(f"{label:20s} {out:15.1f} {wait:9.1f} {t[-1]:13.1f} "
              f"{v[0]:13.1f} {v[1]:15.1f} {v[2]:11.2f} {v[3]:12.2f} {v[4]:13.1f}")


def table4():
    """Wingtip deflection (positive towards the lift side) and largest nodal rotation of the flexible kite."""
    print("\nTable 4\n" + " "*26 + "".join(f"{l:>34s}" for _, l in CASES))
    modes = ["CrosswindNormal", "CrosswindPrepTransOut", "HoverTransOut", "HoverPrepTransformGsDown", "HoverTransformGsDown",
             "HoverReelIn", "HoverDescend"]
    for m in modes + ["Whole flight"]:
        cells = []
        for e, _ in CASES:
            by = F2[e]["flexible_by_mode"]
            use = [d for k, d in by.items() if (k == m or m == "Whole flight") and d.get("tip_up_m")]
            lo, hi = min(d["tip_up_m"]["least"] for d in use), max(d["tip_up_m"]["greatest"] for d in use)
            rot = max(d["rotation_max_rad"]["greatest"] for d in use)
            cells.append(f"{lo:9.3f} to {hi:6.3f} m, {rot:.3f} rad")
        print(f"{m:26s}" + "".join(f"{c:>34s}" for c in cells))


def table5():
    print("\nTable 5\n" + " "*30 + "".join(f"{l + ', ' + k:>30s}" for _, l in CASES for k in ("rigid", "flexible")))
    sides = [F2[e][k] for e, _ in CASES for k in ("rigid", "flexible")]
    row = lambda lab, v, n: print(f"{lab:30s}" + "".join(f"{x:30.{n}f}" for x in v))   # noqa: E731
    for (q, sc, lab), unit, n in zip(QUANT, ("kN", "m/s", "m", "deg", "kN"), (1, 1, 2, 2, 1)):
        row(f"{lab} ({unit})", [d["peaks_after_return"][q]["value"]*sc for d in sides], n)
    row("Recovery (s)", [d["recovery_s"] + 1e-6 for d in sides], 1)
    row("Ground energy, recovery (MJ)", [d["recovery_ground_energy_J"]/1e6 for d in sides], 2)


if __name__ == "__main__":
    table3()
    table4()
    table5()
