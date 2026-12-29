"""Annual operation of the M600 from the cycle-energy model and hourly ERA5 wind (2018-2025).

Inputs : m600_reference_flights_rho1225.csv (reference flights, table-based, rho = 1.225 kg/m3, uniform wind 7-20 m/s),
         era5_hourly_4sites_2018_2025.csv.gz (hourly wind at 100, 228.69 and 300 m, four sites).
Energy : hour in flight  P(v)*3600 s ; launch hour  E_oh(v) + P(v)*(3600 - T_oh(v)).  E_oh holds launch and landing.
         No flight outside 7-20 m/s.
Rules  : positive-power rule (fly whenever P > 0), two-threshold rule (launch at v >= vL, land at v < vC),
         perfect foresight (dynamic programming, upper bound).
"""
import os, pathlib

import numpy as np, pandas as pd

os.chdir(pathlib.Path(__file__).resolve().parents[1] / "data" / "annual")

SITES = ["IE_BangorErris", "NO_Karmoy_METCentre", "PT_PortoSanto", "CN_XiaoQingDao_Rushan"]
VMIN, VMAX, H = 7.0, 20.0, 3600.0


def table(path="m600_reference_flights_rho1225.csv"):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


VT, PT, ET, TT = table()


class Case:
    def __init__(s, v, dP=0.0, fE=1.0, dT=0.0):
        s.v = v; s.ok = (v >= VMIN) & (v <= VMAX)
        s.P = np.interp(v, VT, PT) + dP
        s.E = np.interp(v, VT, ET) * fE
        s.T = np.interp(v, VT, TT) + dT
        s.fly = s.P * H / 1e3                              # MJ, hour in flight
        s.launch = s.E + s.P * (H - s.T) / 1e3             # MJ, launch hour
        s.cut = np.interp(0, PT[:5] + dP, VT[:5]) if PT[0] + dP < 0 else VMIN
        s.nyr = len(v) / 8766.0

    def account(s, air):
        """air: bool per hour. Annual means in MWh."""
        st = air & ~np.r_[False, air[:-1]]; n = st.sum(); y = s.nyr * 3600
        loop = np.where(st, s.P * (H - s.T) / 1e3, s.fly)
        gen = loop[air & (s.P > 0)].sum(); wait = loop[air & (s.P <= 0)].sum(); oh = s.E[st].sum()
        return dict(net=(gen + wait + oh) / y, gross=gen / y, overhead=-oh / y, bridging=-wait / y,
                    share=-oh / gen, launches=n / s.nyr, hours=air.sum() / s.nyr, mean_flight_h=air.sum() / max(n, 1))

    def threshold(s, vL, vC):
        """Vectorised over arrays vL, vC. Returns net MWh/yr."""
        on = np.zeros(len(vL), bool); e = np.zeros(len(vL))
        for k in range(len(s.v)):
            if not s.ok[k]:
                on[:] = False; continue
            keep = on & (s.v[k] >= vC); new = ~on & (s.v[k] >= vL)
            e += keep * s.fly[k] + new * s.launch[k]; on = keep | new
        return e / s.nyr / 3600

    def path(s, vL, vC):
        air = np.zeros(len(s.v), bool); on = False
        for k in range(len(s.v)):
            on = bool(s.ok[k] and (s.v[k] >= (vC if on else vL))); air[k] = on
        return air

    def foresight(s):
        n = len(s.v); G, A = 0.0, -1e18; cg = np.zeros(n, bool); ca = np.zeros(n, bool)
        for k in range(n):                                 # cg/ca: came from air
            g2, cg[k] = (A, True) if A > G else (G, False)
            if s.ok[k]:
                a, b = A + s.fly[k], G + s.launch[k]
                a2, ca[k] = (a, True) if a >= b else (b, False)
            else:
                a2 = -1e18
            G, A = g2, a2
        air = np.zeros(n, bool); st = A > G
        for k in range(n - 1, -1, -1):
            air[k] = st; st = ca[k] if st else cg[k]
        return air, max(G, A) / s.nyr / 3600


gL, gC = np.meshgrid(np.round(np.arange(7, 13.01, .1), 1), np.round(np.arange(7, 13.01, .1), 1), indexing="ij")
m = gC <= gL; gL, gC = gL[m], gC[m]


def best(c, idx=None):
    e = c.threshold(gL, gC); return e


if __name__ == "__main__":
    d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz", parse_dates=["time"])
    out, maps = [], {}
    vary = {"baseline": {}, "wind_100m": {"h": "wind_100m_m_s"}, "wind_300m": {"h": "wind_300m_m_s"},
            "density": {"rho": 1}}
    for name, o in vary.items():
        for site in SITES:
            q = d[d.site == site]; v = q[o.get("h", "wind_228.69m_m_s")].values.copy()
            if "rho" in o: v = v * (q.rho_work_kg_m3.values / 1.225) ** (1 / 3)
            c = Case(v, dP=o.get("dP", 0)); e = c.threshold(gL, gC); j = int(e.argmax())
            if name == "baseline": maps[site] = e
            pos = c.account(c.path(c.cut, c.cut)); thr = c.account(c.path(gL[j], gC[j])); air, chk = c.foresight(); pf = c.account(air)
            assert abs(pf["net"] - chk) < 1e-6 and abs(thr["net"] - e[j]) < 1e-6
            for rule, r in (("positive", pos), ("threshold", thr), ("foresight", pf)):
                out.append(dict(case=name, site=site, vmean=v.mean(), rule=rule, vL=c.cut if rule == "positive" else gL[j] if rule == "threshold" else np.nan,
                                vC=c.cut if rule == "positive" else gC[j] if rule == "threshold" else np.nan, **r))
    # one pair of thresholds for all sites, and split-sample check
    norm = sum(maps[s] / [x["net"] for x in out if x["case"] == "baseline" and x["site"] == s and x["rule"] == "foresight"][0] for s in SITES)
    j = int(norm.argmax()); common = (float(gL[j]), float(gC[j])); split = []
    for site in SITES:
        q = d[d.site == site]; yr = q.time.dt.year.values; v = q["wind_228.69m_m_s"].values
        a, b = Case(v[yr <= 2021]), Case(v[yr >= 2022]); ea, eb = a.threshold(gL, gC), b.threshold(gL, gC); i = int(ea.argmax())
        split.append(dict(site=site, vL=gL[i], vC=gC[i], net_test=eb[i], best_test=eb.max(), foresight_test=b.foresight()[1], positive_test=b.account(b.path(b.cut, b.cut))["net"]))
        c = Case(v); out.append(dict(case="baseline", site=site, vmean=v.mean(), rule="common", vL=common[0], vC=common[1], **c.account(c.path(*common))))
    t = pd.DataFrame(out); t.to_csv("annual_operation_results.csv", index=False, float_format="%.6g")
    pd.DataFrame(split).to_csv("annual_operation_split.csv", index=False, float_format="%.6g")
    pd.DataFrame(dict(vL=gL, vC=gC, **maps)).to_csv("annual_operation_threshold_maps.csv", index=False, float_format="%.6g")
    print("cut", Case(np.array([10.])).cut, "common", common)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print(t.round(3).to_string()); print(pd.DataFrame(split).round(3).to_string())
    print(pd.DataFrame(dict(v=VT, P=PT, E=ET, Toh=TT, ratio_h=np.abs(ET / PT) / 3.6)).round(3))
