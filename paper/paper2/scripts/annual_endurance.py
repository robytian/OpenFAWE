"""Annual net energy against the longest allowed flight, and the effect of a faster winch. Uses annual_operation.py."""
import numpy as np, pandas as pd
import annual_operation as ao
gl = np.round(np.arange(8, 13.01, .1), 1); L, C = np.meshgrid(gl, gl, indexing="ij"); m = C <= L; L, C = L[m], C[m]


def run(c, N, vL, vC):
    """Land after N hours in flight; a relaunch in the same hour is allowed at v >= vL. Arrays over thresholds."""
    n = len(vL); on = np.zeros(n, bool); age = np.zeros(n); e = np.zeros(n); g = np.zeros(n); oh = np.zeros(n); k_ = np.zeros(n)
    for k in range(len(c.v)):
        if not c.ok[k]: on[:] = False; continue
        keep = on & (c.v[k] >= vC) & (age < N); new = ~keep & (c.v[k] >= vL)
        lp = c.P[k] * (ao.H - c.T[k]) / 1e3
        e += keep * c.fly[k] + new * c.launch[k]; g += keep * max(c.fly[k], 0) + new * max(lp, 0); oh -= new * c.E[k]; k_ += new
        age = np.where(keep, age + 1, 1); on = keep | new
    y = c.nyr * 3600; return e / y, g / y, oh / y, k_ / c.nyr


if __name__ == "__main__":
    d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz", parse_dates=["time"]); o = []; w = []
    for s in ao.SITES:
        v = d[d.site == s]["wind_228.69m_m_s"].values
        for N in (1, 2, 3, 4, 6, 8, 12, 24, 48, 96, 1e9):
            e, g, oh, k = run(ao.Case(v), N, L, C); j = e.argmax()
            o.append(dict(site=s, max_flight_h=N, vL=L[j], vC=C[j], net=e[j], gross=g[j], overhead=oh[j], share=oh[j] / g[j], launches=k[j]))
        for name, f, dt in (("baseline", 1, 0), ("winch 3.0 m/s", 460.26 / 538.59, 875.9 - 1014.74)):
            c = ao.Case(v, fE=f, dT=dt); w.append(dict(site=s, setting=name, **c.account(c.path(9.1, 8.5))))
    o = pd.DataFrame(o); o["rel"] = o.net / o.groupby("site").net.transform("max"); w = pd.DataFrame(w)
    o.to_csv("annual_endurance.csv", index=False, float_format="%.6g"); w.to_csv("annual_winch.csv", index=False, float_format="%.6g")
    print(o.round(3).to_string()); print(w.round(3).to_string())
