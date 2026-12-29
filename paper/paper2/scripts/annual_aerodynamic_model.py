"""Sensitivity of the annual operation of the M600 to the loop power (Section 4.3, Table S13).

tables  table-based flights at 1.225 kg/m3
vortex  vortex-method flights at 8, 10, 12, 14 and 18 m/s; their differences from the table-based flights are interpolated
        between 8 and 18 m/s and constant outside
field   tables with field-derived power offsets: the differences in kW between the medians of Makani's field loops
        (field_points.csv, Fig. 3e) and the table-based flights at the density of the test site at 7, 7.5, ..., 12 m/s,
        interpolated between these eleven wind speeds, constant outside and added at 1.225 kg/m3 without conversion for the
        air density; overhead unchanged
The thresholds are searched for each site in steps of 0.1 m/s.
"""
import numpy as np, pandas as pd
import annual_operation as ao

VT0, P0, E0, T0 = ao.VT.copy(), ao.PT.copy(), ao.ET.copy(), ao.TT.copy()


def root(u, p):
    """Cut-in wind speed, the first sign change of the loop power."""
    i = np.flatnonzero((p[:-1] < 0) & (p[1:] >= 0))[0]; return u[i] - p[i] * (u[i + 1] - u[i]) / (p[i + 1] - p[i])


def annual(v, u, p, e, t):
    """Annual results of the positive-power (PP), two-threshold (TT) and perfect-foresight (PF) rules; u holds every node of the curves."""
    ao.VT, ao.PT, ao.ET, ao.TT = u, p, e, t; c = ao.Case(v); c.cut = root(u, p); th = np.round(np.arange(7, 12.51, .1), 2); a, b = np.meshgrid(th, th, indexing="ij"); m = b <= a; j = c.threshold(a[m], b[m]).argmax()
    A, pp, pf = c.account(c.path(a[m][j], b[m][j])), c.account(c.path(c.cut, c.cut)), c.account(c.foresight()[0])
    return dict(cut=c.cut, vL=a[m][j], vC=b[m][j], PP_launches=pp["launches"], TT_launches=A["launches"], PP_share=100 * pp["share"], TT_share=100 * A["share"], PP_net=pp["net"], TT_net=A["net"], PF_net=pf["net"])


def offsets(F, lo=7., hi=12.):
    F = F[(F.wind >= lo) & (F.wind <= hi)]; s = SITE; return F.wind.values, F.p50.values - np.interp(F.wind, s[0], s[1])


SITE = pd.read_csv("m600_reference_flights_rho1026.csv").values.T; d = pd.read_csv("era5_hourly_4sites_2018_2025.csv.gz"); W = {s: d[d.site == s]["wind_228.69m_m_s"].values for s in ao.SITES}
q = pd.read_csv("m600_vortex_flights_rho1225.csv"); w = q.wind_m_s.values.astype(float); F = pd.read_csv("field_points.csv")


def with_offset(fw, dF, k=1.): u = np.union1d(VT0, fw[(fw >= VT0[0]) & (fw <= VT0[-1])]); f = lambda y: np.interp(u, VT0, y); return u, f(P0) + k * np.interp(u, fw, dF), f(E0), f(T0)


CASE = {"tables": (VT0, P0, E0, T0), "vortex": (VT0, *[y + np.interp(VT0, w, x - np.interp(w, VT0, y)) for x, y in zip((q.P_bar_kW.values, q.E_oh_MJ.values, q.T_oh_s.values), (P0, E0, T0))]), "field": with_offset(*offsets(F))}


if __name__ == "__main__":
    R = pd.DataFrame([dict(case=k, site=s[:2], **annual(W[s], *c)) for k, c in CASE.items() for s in ao.SITES]); R.to_csv("annual_aerodynamic_model.csv", index=False); print(R.round(4).to_string())
