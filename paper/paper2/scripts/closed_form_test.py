"""Closed form of launching and landing against the hourly accounts of four sites (Fig. 9a, Table S17). 2, without and 3, with the persistence of hourly wind changes."""
import numpy as np, pandas as pd
import annual_operation as ao
d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz"); W = {s: d[d.site == s]["wind_228.69m_m_s"].values for s in ao.SITES}
g = np.arange(3, 20.01, .25); R = []; k = 88.; A = 1.4604
for v0 in (5., 6., 7., 8., 9., 10.):
    for site in ao.SITES:
        v = W[site]; dw = np.diff(v); near = abs(v[1:-1] - v0) < 1.5; a, b = dw[:-1][near], dw[1:][near]
        s = np.sqrt((dw[abs(v[:-1] - v0) < 1.5] ** 2).mean()); r = np.corrcoef(dw[1:], dw[:-1])[0, 1]; f = (abs(v - v0) < .5).mean()
        for Ts in (1, 2, 4, 8, 16):
            K = Ts * k * s; ao.VMIN = 3.; ao.VT, ao.PT, ao.ET, ao.TT = g, k * (g - v0), np.full(len(g), -K * 3.6), np.zeros(len(g)); c = ao.Case(np.minimum(v, 20.))
            pos = np.maximum(c.P, 0).sum() / c.nyr / 1e3; th = np.round(np.arange(0, 4.01, .1), 2); e = c.threshold(v0 + th, v0 - th); best = pos - e.max()
            H2 = (3 * K * s ** 2 / (4 * k) + .083 * s ** 3) ** (1 / 3); h2 = max(H2 - .5826 * s, 0)
            S2 = s ** 2 * (1 + r) / (1 - r); l = A * s * ((1 - r) / np.sqrt(2 * np.pi) + r) / (1 - r); H3 = (3 * K * S2 / (4 * k) + 1.26 * l ** 3) ** (1 / 3); h3 = max(H3 - l, 0)
            q = dict(v0=v0, site=site[:2], Ts=Ts, s=s, r=r)
            for t, h, n, L in ((2, h2, f * s ** 2 / (4 * H2), None), (3, h3, f * S2 / (4 * H3), None)):
                H = H2 if t == 2 else H3; w = f * k * ((H ** 2 / 6 - s ** 2 / 8 + .02765 * s ** 3 / H) if t == 2 else (H ** 2 / 6 - .57 * l ** 2 + .42 * l ** 3 / H))
                x = c.account(c.path(v0 + h, v0 - h)); q[f"n{t}"] = 8766 * n / x["launches"]; q[f"L{t}"] = 8766 * (n * K + w) / 1e3 / (pos - x["net"]); q[f"x{t}"] = 100 * ((pos - x["net"]) / best - 1)
            R.append(q)
q = pd.DataFrame(R); q.to_csv("closed_form_test.csv", index=False); print(q.groupby("site").r.agg(["min", "mean", "max"]).round(2))
print(q.groupby("Ts")[["n2", "L2", "n3", "L3", "x2", "x3"]].agg(["min", "median", "max"]).round(2).to_string())
