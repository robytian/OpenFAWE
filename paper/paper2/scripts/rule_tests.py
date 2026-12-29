"""Tests of the launch and landing rules (Fig. 9b, Tables S16, S18 and S23): (a) launch and landing rules chosen on 2018-2021 and flown in 2022-2025, (b) where each rule loses energy and how many flights end with a net loss,
(c) the same hourly winds in random order, (d) MX2 with a lowest flight wind speed, (e) correlation of the hourly changes at longer lags."""
import numpy as np, pandas as pd
import annual_operation as ao
VT0, PT0, ET0, TT0 = ao.VT.copy(), ao.PT.copy(), ao.ET.copy(), ao.TT.copy()
d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz", parse_dates=["time"]); S = ao.SITES; A = 1.4603545
W = {s: d[d.site == s]["wind_228.69m_m_s"].values for s in S}; Y = {s: d[d.site == s].time.dt.year.values for s in S}
# (e)
print("lag correlations", {s[:2]: [round(np.corrcoef(np.diff(W[s])[k:], np.diff(W[s])[:-k])[0, 1], 3) for k in (1, 2, 3)] for s in S})
# (b)
L = []; K = {}
for s in S:
    c = ao.Case(W[s]); pos = np.where(c.ok, np.maximum(c.P, 0), 0).sum() / c.nyr / 1e3
    for n, air in (("PP", c.path(c.cut, c.cut)), ("TT", c.path(9.1, 8.5)), ("PF", c.foresight()[0])):
        st = air & ~np.r_[False, air[:-1]]; a = c.account(air); y = c.nyr * 1e3; oh = -c.E[st].sum() / 3.6 / y; lost = (np.maximum(c.P, 0) * c.T / 3600)[st].sum() / y; neg = -(np.minimum(c.P, 0) * (1 - np.where(st, c.T / 3600, 0)))[air].sum() / y; idle = np.where(c.ok & ~air, np.maximum(c.P, 0), 0).sum() / y
        i = np.cumsum(st) * air; e = np.bincount(i, np.where(st, c.launch, c.fly) * air)[1:]; L.append(dict(site=s[:2], rule=n, possible=pos, overhead=oh, launch_time=lost, below=neg, idle=idle, net=a["net"], check=pos - oh - lost - neg - idle - a["net"], launches=a["launches"], loss_flights=100 * (e < 0).mean()))
    p = {k: air for k, air in (("x", 0),)}
    # (c) random order: stationary two-state chain
    v = W[s]; ok = c.ok; u = ok & (v >= 9.1); q = ok & (v >= 8.5); pa, pb = u.mean(), 1 - q.mean(); F = pa / (pa + pb); n = 8766 * F * pb; f_new = c.launch[u].mean(); f_keep = c.fly[q].mean(); K[s[:2]] = dict(launches=n, net=8766 * ((1 - F) * pa * f_new + F * q.mean() * f_keep) / 3600)
b = pd.DataFrame(L); b.to_csv("rules_losses.csv", index=False); print(b.round(3).to_string()); print("random order", pd.DataFrame(K).round(1).to_string())
r = np.random.default_rng(1)
for s in S:
    v = r.permutation(W[s]); c = ao.Case(v); a = c.account(c.path(9.1, 8.5)); K[s[:2]].update(sim_launches=a["launches"], sim_net=a["net"])
R = pd.DataFrame(K).T; R.to_csv("rules_random_order.csv"); print(R.round(1).to_string())
# (d)
Z = pd.read_csv("power_curves_kW.csv"); g = Z["wind_m_s"].values; Z = {c: Z[c].values for c in Z.columns[1:]}; out = []
for n, key, vm in (("MX2", "MX2", 4.), ("MX2", "MX2", 6.5), ("MX2", "MX2", 7.)):
    for s in S:
        ao.VT, ao.PT, ao.ET, ao.TT, ao.VMIN = g, Z[key], np.interp(g, VT0, ET0), np.interp(g, VT0, TT0), vm; c = ao.Case(W[s]); t = np.round(np.arange(max(vm, 4), vm + 2.6, .1), 2); a, e = np.meshgrid(t, t, indexing="ij"); m = e <= a; x = c.threshold(a[m], e[m]); j = x.argmax(); q = c.account(c.path(a[m][j], e[m][j])); st = c.path(a[m][j], e[m][j]); st &= ~np.r_[False, st[:-1]]
        out.append(dict(design=n, vmin=vm, site=s[:2], vL=a[m][j], vC=e[m][j], net=q["net"], launches=q["launches"], share=100 * q["share"], hours=q["hours"], below7=100 * (W[s][st] < 7).mean()))
o = pd.DataFrame(out); o.to_csv("rules_min_wind.csv", index=False); print(o.round(2).to_string())
# (a)
k = 88.; g = np.arange(3, 20.01, .25); H = []; th = np.round(np.arange(0, 5.001, .05), 2)
for v0 in (5., 6., 7., 8., 9., 10.):
    for s in S:
        v, y = W[s], Y[s]; a = v[y <= 2021]; b_ = v[y >= 2022]; dw = np.diff(a); sg = np.sqrt((dw[abs(a[:-1] - v0) < 1.5] ** 2).mean()); rr = np.corrcoef(dw[1:], dw[:-1])[0, 1]
        for Ts in (1, 2, 4, 8, 16):
            Kc = Ts * k * sg; ao.VMIN, ao.VT, ao.PT, ao.ET, ao.TT = 3., g, k * (g - v0), np.full(len(g), -Kc * 3.6), np.zeros(len(g)); ca, cb = ao.Case(np.minimum(a, 20.)), ao.Case(np.minimum(b_, 20.)); pos = np.maximum(cb.P, 0)[cb.ok].sum() / cb.nyr / 1e3
            eb = cb.threshold(v0 + th, v0 - th); ea = ca.threshold(v0 + th, v0 - th); best = pos - eb.max(); S2 = sg ** 2 * (1 + rr) / (1 - rr); l = A * sg * ((1 - rr) / np.sqrt(2 * np.pi) + rr) / (1 - rr)
            h = dict(single=0., cube=(3 * Kc * sg ** 2 / (4 * k)) ** (1 / 3), independent=max((3 * Kc * sg ** 2 / (4 * k) + .083 * sg ** 3) ** (1 / 3) - .5826 * sg, 0), persistent=max((3 * Kc * S2 / (4 * k) + 1.26 * l ** 3) ** (1 / 3) - l, 0), searched=th[ea.argmax()])
            H.append(dict(v0=v0, site=s[:2], Ts=Ts, best=best, **{n: 100 * ((pos - cb.threshold(np.array([v0 + x]), np.array([v0 - x]))[0]) / best - 1) for n, x in h.items()}))
h = pd.DataFrame(H); h.to_csv("rules_holdout.csv", index=False); c = ["single", "cube", "independent", "persistent", "searched"]; print(h[c].agg(["min", "median", "max"]).round(2).to_string()); print(h.groupby("Ts")[c].median().round(2).to_string()); print(h.groupby("Ts")[c].max().round(2).to_string()); print("persistent better than independent", (h.persistent < h.independent).sum(), "than searched", (h.persistent < h.searched).sum())
