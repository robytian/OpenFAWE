"""Annual operation with five power curves and the thresholds of the closed form (Table 5, Tables S19 and S21-S23, Fig. 10e-h).

The curves of the M600 as flown (Makani's simulator) and of the MX2 are read from the figures of Makani's final report,
those of this study come from the table-based whole flights. The 300 m tether uses the flights with the loop scaled with
the tether (Table S20). Heights: 228.69 m is the mean height of the last loop at 10 m/s with the 425.8 m tether,
165.379 m the same with the 300 m tether.
"""
import os, pathlib
import numpy as np, pandas as pd
import annual_operation as ao
os.chdir(pathlib.Path(__file__).resolve().parents[1] / "data" / "annual")
d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz"); d["time"] = pd.to_datetime(d["time"]); SITES = ao.SITES
Z = pd.read_csv("power_curves_kW.csv"); g = Z["wind_m_s"].values; VT, ET, TT = ao.VT.copy(), ao.ET.copy(), ao.TT.copy(); Eg, Tg = np.interp(g, VT, ET), np.interp(g, VT, TT)
def _site():
    """Table S3: table-based flights at the air density of the test site, 6-14 m/s, linear below and constant above."""
    v, P, E, T = pd.read_csv("m600_reference_flights_rho1026.csv").values.T
    return np.where(g < 6, P[0] + (g - 6) * (P[1] - P[0]), np.interp(g, v, P)), np.interp(g, v, E), np.interp(g, v, T)


Ps, Es, Ts_ = _site()
CUR = {"M600 this study, site density": Ps, "M600 as flown": Z["M600_as_flown"].values, "M600 this study": Z["M600_this_study"].values, "MX2": Z["MX2"].values}
ZH = 1.4603545
def wind(site, h=None):
    q = d[d.site == site]
    if h is None: return q["wind_228.69m_m_s"].values
    a, b = q["wind_100m_m_s"].values, q["wind_228.69m_m_s"].values; return a + (b - a) * np.log(h / 100) / np.log(228.69 / 100)
def stats(v, v0):
    dw = np.diff(v); s = np.sqrt((dw[abs(v[:-1] - v0) < 1.5] ** 2).mean()); r = np.corrcoef(dw[1:], dw[:-1])[0, 1]; f = (abs(v - v0) < .5).mean(); return s, r, f
def law(k, K, s, r, f):
    S2 = s * s * (1 + r) / (1 - r); l = ZH * s * ((1 - r) / np.sqrt(2 * np.pi) + r) / (1 - r); H = max((3 * K * S2 / (4 * k) + 1.26 * l ** 3) ** (1 / 3), l)
    n = f * S2 / (4 * H); w = f * k * (H * H / 6 - .57 * l * l + .42 * l ** 3 / H); return H - l, 8766 * n, 8766 * (n * K + w) / 1e3, 8766 * w / 1e3
def curve(P):
    i = np.where(P > 0)[0][0]; v0 = g[i - 1] + .25 * (-P[i - 1]) / (P[i] - P[i - 1]); k = (np.interp(v0 + 1.5, g, P) - np.interp(v0 - 1, g, P)) / 2.5; return v0, k
SITE = ("M600 as flown", "M600 this study, site density")            # both at the density of the test site
def case(P, v, fE=1., E=None, T=None):
    ao.VT, ao.PT, ao.ET, ao.TT, ao.VMIN = g, P, Eg if E is None else E, Tg if T is None else T, 4.; return ao.Case(v, fE=fE)
def one(n, site, fE=1., h=None, search=True):
    P = CUR[n]; v = wind(site, h); v0, k = curve(P); E, T = (Es, Ts_) if n in SITE else (Eg, Tg); K = -np.interp(v0, g, E) * fE / 3.6; s, r, f = stats(v, v0); hh, nn, LL, ww = law(k, K, s, r, f); c = case(P, v, fE, E, T)
    p = c.path(v0 + hh, v0 - hh); a = c.account(p); st = p & ~np.r_[False, p[:-1]]; i = np.flatnonzero(st); prev = [v[max(j - 1, 0)] for j in i]
    out = 0
    for j in i:                                       # a launch that follows a stay above 20 m/s
        m = j - 1
        while m >= 0 and v[m] < 20 and not p[m]: m -= 1
        out += m >= 0 and v[m] >= 20
    pos = (np.where(c.ok, np.maximum(c.P, 0), 0)).sum() / c.nyr / 1e3; q = dict(design=n, site=site[:2], fE=fE, height=h or 228.69, v0=v0, k=k, K=K, s=s, r=r, f=f, Ts=K / (k * s), h=hh, vL=v0 + hh, vC=v0 - hh, n_law=nn, L_law=LL, w_law=ww,
        net=a["net"], gross=a["gross"], launches=a["launches"], out=out / c.nyr, hours=a["hours"], share=100 * a["share"], flight_h=a["mean_flight_h"], L=pos - a["net"], pos=pos)
    en = np.where(st, c.launch, c.fly) * p / 3.6; cum = np.r_[0, np.cumsum(en)]; q["store"] = (np.maximum.accumulate(cum) - cum).max()
    gs = np.diff(np.r_[0, (~p).astype(int), 0]); w = np.flatnonzero(gs == -1) - np.flatnonzero(gs == 1); q.update(ground_med=np.median(w), ground95=np.percentile(w, 95), ground_max=w.max())
    if search:
        t = np.round(np.arange(max(4, v0 - 1.2), v0 + 1.41, .1), 2); A, B = np.meshgrid(t, t, indexing="ij"); m = B <= A; e = c.threshold(A[m], B[m]); j = e.argmax(); q.update(best=e[j], bL=A[m][j], bC=B[m][j], rel=100 * a["net"] / e[j])
    return q, en
_q = pd.read_csv("m600_300m_tether_flights.csv"); _c = _q[(_q.loop == "cone") & (_q.rho == 1.225)]; E0, T0 = Eg.copy(), Tg.copy()
CUR["M600 300 m"] = np.where(g < 6, _c.P.values[0] + (g - 6) * (_c.P.values[1] - _c.P.values[0]), np.interp(g, _c.wind, _c.P)); E3, T3 = np.interp(g, _c.wind, _c.E), np.interp(g, _c.wind, _c["T"])
CASES = [("sim", "M600 as flown", None), ("site", "M600 this study, site density", None), ("sea", "M600 this study", None), ("t300", "M600 300 m", None), ("t300_low", "M600 300 m", 165.379), ("mx2", "MX2", None), ("mx2_low", "MX2", 165.379),
         ("t300_E425", "M600 300 m", None), ("t300_low_E425", "M600 300 m", 165.379), ("t300_161", "M600 300 m", 161.), ("t300_180", "M600 300 m", 180.)]        # E425: overhead of the 425.8 m tether


def run(key, n, h, s):
    """One case at one site; the 300 m tether has its own overhead unless the key ends with E425."""
    global Eg, Tg
    Eg, Tg = (E3, T3) if key.startswith("t300") and not key.endswith("E425") else (E0, T0); r, en = one(n, s, h=h); Eg, Tg = E0, T0; return r, en


if __name__ == "__main__":
    R, M = [], []
    for key, n, h in CASES:
        for s in SITES:
            r, en = run(key, n, h, s); R.append(dict(key=key, **r)); mo = d[d.site == s].time.dt.month.values; M += [dict(key=key, site=s[:2], month=i, kW=y) for i, y in pd.Series(en).groupby(mo).mean().items()]
    R = pd.DataFrame(R); R.to_csv("annual_curves.csv", index=False); pd.DataFrame(M).to_csv("annual_curves_monthly.csv", index=False)
    S = pd.DataFrame([one(n, s, fE, h, False)[0] for n in ("M600 this study", "MX2") for s in SITES for fE, h in ((.5, None), (2., None), (1., 165.379), (1., 100.))]); S.to_csv("annual_curves_sensitivity.csv", index=False)
    pd.set_option("display.width", 250); print(R[["key", "site", "v0", "vL", "vC", "net", "launches", "share", "hours", "ground_max", "rel"]].round(2).to_string())
