"""Sensitivity of the annual operation of the M600 to the loop power (Section 4.3, Table S13).

tables  table-based flights at 1.225 kg/m3
vortex  vortex-method flights at 8, 10, 12, 14 and 18 m/s; their differences from the table-based flights are interpolated
        between 8 and 18 m/s and constant outside
field   loop power shifted by the difference between the medians of Makani's field loops (field_points.csv, Fig. 3e) and the
        table-based flights at the density of the test site, interpolated between 7 and 12 m/s and constant outside
The thresholds are searched for each site in steps of 0.1 m/s.
"""
import numpy as np, pandas as pd, annual_operation as ao
d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz"); vt, P, E, T = ao.VT.copy(), ao.PT.copy(), ao.ET.copy(), ao.TT.copy(); q = pd.read_csv("m600_vortex_flights_rho1225.csv"); w = q.wind_m_s.values.astype(float)
V = [y + np.interp(vt, w, x - np.interp(w, vt, y)) for x, y in zip((q.P_bar_kW.values, q.E_oh_MJ.values, q.T_oh_s.values), (P, E, T))]
F = pd.read_csv("field_points.csv"); F = F[(F.wind >= 7) & (F.wind <= 12)]; site = pd.read_csv("m600_reference_flights_rho1026.csv").values.T; dF = F.p50.values - np.interp(F.wind, site[0], site[1]); R = []
for lab, (p, e, t) in {"tables": (P, E, T), "vortex": V, "field": (P + np.interp(vt, F.wind, dF), E, T)}.items():
    for s in ao.SITES:
        ao.PT, ao.ET, ao.TT = p, e, t; c = ao.Case(d[d.site == s]["wind_228.69m_m_s"].values); th = np.round(np.arange(7, 12.51, .1), 2); a, b = np.meshgrid(th, th, indexing="ij"); m = b <= a; j = c.threshold(a[m], b[m]).argmax()
        A, pp, pf = c.account(c.path(a[m][j], b[m][j])), c.account(c.path(c.cut, c.cut)), c.account(c.foresight()[0])
        R.append(dict(case=lab, site=s[:2], cut=c.cut, vL=a[m][j], vC=b[m][j], PP_launches=pp["launches"], TT_launches=A["launches"], PP_share=100 * pp["share"], TT_share=100 * A["share"], PP_net=pp["net"], TT_net=A["net"], PF_net=pf["net"]))
R = pd.DataFrame(R); R.to_csv("annual_aerodynamic_model.csv", index=False); print(np.c_[F.wind, dF].round(1).tolist()); print(R.round(2).to_string())
