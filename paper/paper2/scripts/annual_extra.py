"""Annual operation: results by calendar year, effect of each controller setting, and an example period.

Uses annual_operation.py. Rules: PP (launch and land at the cut-in wind speed), TT (launch at 9.1, land below 8.5 m/s),
PF (perfect foresight). Settings: E_oh scaled and T_oh shifted by the changes flown at 10 m/s (Table S9)."""
import numpy as np, pandas as pd
import annual_operation as ao

VL, VC = 9.1, 8.5


def hourly(c, air):
    st = air & ~np.r_[False, air[:-1]]
    e = np.where(st, c.launch, np.where(air, c.fly, 0.0))
    gen = np.where(air & (c.P > 0), np.where(st, c.P * (ao.H - c.T) / 1e3, c.fly), 0.0)
    return e / 3600, gen / 3600, np.where(st, -c.E, 0.0) / 3600, st


if __name__ == "__main__":
    d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz", parse_dates=["time"])
    s17 = pd.read_csv("../flights/fig17_operating_settings_data.csv"); b = s17.iloc[0]
    yr, se, ex = [], [], []
    for s in ao.SITES:
        q = d[d.site == s]; v = q["wind_228.69m_m_s"].values; Y = q.time.dt.year.values; c = ao.Case(v)
        paths = dict(PP=c.path(c.cut, c.cut), TT=c.path(VL, VC), PF=c.foresight()[0])
        for r, a in paths.items():
            e, g, o, st = hourly(c, a)
            for y in range(2018, 2026):
                m = Y == y
                yr.append(dict(site=s, rule=r, year=y, vmean=v[m].mean(), net=e[m].sum(), gross=g[m].sum(), overhead=o[m].sum(), launches=int(st[m].sum()), hours=int(a[m].sum())))
        base = c.account(paths["TT"])["net"]
        for _, w in s17.iterrows():
            k = ao.Case(v, fE=w.E_oh_MJ / b.E_oh_MJ, dT=w.T_oh_s - b.T_oh_s)
            n = k.account(k.path(VL, VC))["net"]; se.append(dict(site=s, setting=w.setting, run=w.run, net=n, change_MWh=n - base, change_pct=100 * (n / base - 1)))
        if s == "PT_PortoSanto":
            t = q.time.values
            for y in range(2018, 2026):
                for mth in range(1, 13):
                    i = np.searchsorted(t, np.datetime64(f"{y}-{mth:02d}-01")); w = slice(i, i + 336)
                    n = {r: int((a[w] & ~np.r_[a[i - 1] if i else False, a[w][:-1]]).sum()) for r, a in paths.items()}
                    ex.append(dict(year=y, month=mth, vmean=v[w].mean(), **n))
            np.savez("example_paths.npz", time=t.astype("datetime64[h]").astype(np.int64), v=v, **paths)
    yr = pd.DataFrame(yr); se = pd.DataFrame(se); ex = pd.DataFrame(ex)
    yr.to_csv("annual_by_year.csv", index=False, float_format="%.6g"); se.to_csv("annual_settings.csv", index=False, float_format="%.6g")
    r = pd.read_csv("annual_operation_results.csv")
    for s in ao.SITES:                                     # the yearly sums must return the means of Table 4
        for a, k in (("PP", "positive"), ("TT", "common"), ("PF", "foresight")):
            x = yr[(yr.site == s) & (yr.rule == a)]; z = r[(r.case == "baseline") & (r.site == s) & (r.rule == k)].iloc[0]
            assert abs(x.net.sum() / 8 - z.net) < 1e-2 * z.net / 100 + .05 and abs(x.launches.sum() / 8 - z.launches) < .2, (s, a, x.net.sum() / 8, z.net)
    print(yr[yr.rule == "TT"].pivot(index="year", columns="site", values="net").round(1))
    g = yr.assign(share=100 * yr.overhead / yr.gross).groupby(["site", "rule"])
    print(g.agg(lmin=("launches", "min"), lmax=("launches", "max"), smin=("share", "min"), smax=("share", "max"), nmin=("net", "min"), nmax=("net", "max")).round(1))
    print(se.pivot(index="setting", columns="site", values="change_pct").round(2))
    print(ex.assign(d=ex.PP - ex.TT).sort_values(["d", "PP"], ascending=False).head(12))
