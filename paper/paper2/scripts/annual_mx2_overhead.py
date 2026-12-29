"""Annual operation of the MX2 power curve with the launch and landing overhead scaled to its size (Table S23)."""
import numpy as np, pandas as pd
import annual_curves as D

R = pd.read_csv("overhead_scaled_mx2.csv"); g = D.g
out = []
for tag, col in (("M600 overhead", "M600"), ("scaled, lighter tether pull", "MX2_light"), ("scaled, same tether pull", "MX2_same")):
    ratio = np.interp(g, R.wind, R[col] / R.M600); Tt = D.Tg - (0 if col == "M600" else 125.8)
    D.Eg_, D.Tg_ = D.Eg * ratio, Tt; E0, T0 = D.Eg, D.Tg; D.Eg, D.Tg = D.Eg_, D.Tg_
    for s in D.SITES:
        q, _ = D.one("MX2", s, search=False); out.append(dict(overhead=tag, **{k: q[k] for k in ("site", "K", "h", "vL", "vC", "net", "launches", "share", "hours", "L", "ground_max")}))
    D.Eg, D.Tg = E0, T0
o = pd.DataFrame(out); o.to_csv("annual_mx2_overhead.csv", index=False); print(o.round(2).to_string())
