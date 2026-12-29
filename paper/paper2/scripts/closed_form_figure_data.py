"""Data of Fig. 9c and d: launches against the cut-in wind speed, overhead share against the launch energy per rated power, and the energy of a linear take-off (Fagiano & Schnez 2017, Eqs. 24-30)."""
import numpy as np, pandas as pd, annual_curves as D
import annual_operation as ao
# launches against cut-in wind speed: M600 slope and overhead, wind of each site
k0, K0 = D.curve(D.CUR["M600 this study"])[1], 134.962; R = []
for site in D.SITES:
    v = D.wind(site)
    for v0 in np.arange(4.5, 10.51, .25):
        s, r, f = D.stats(v, v0); h, n, L, w = D.law(k0, K0, s, r, f); R.append(dict(site=site[:2], v0=v0, n=n, f=f))
pd.DataFrame(R).to_csv("closed_form_cut_in.csv", index=False)
# overhead share against K / rated power
R = []; P = D.CUR["M600 this study"]; T0 = D.Tg.copy()
for site in D.SITES:
    for q in np.geomspace(.002, .8, 27)[:-1]:   # the longest launch and landing must fit in one hour, 3600 / 1157.47 * 134.962 / 600 = 0.70 h
        fE = q * 600 / K0; D.Tg[:] = T0 * fE; z, _ = D.one("M600 this study", site, fE, None, False); R.append(dict(site=site[:2], hours=q, share=z["share"], net=z["net"], launches=z["launches"], L=z["L"], pos=z["pos"]))
D.Tg[:] = T0; R = pd.DataFrame(R); R["loss"] = 100 * R.L / R.pos; R.to_csv("closed_form_overhead.csv", index=False); print(R.pivot(index="hours", columns="site", values="share").iloc[::3].round(2).to_string()); print(R.pivot(index="hours", columns="site", values="launches").iloc[::3].round(0).to_string())
# linear take-off
g_, rho, CL, CD, eta = 9.81, 1.225, 1., .1, .7
def linear(m, S, d, lam, h, vc):
    A = 2 * np.pi / 4 * (d / (2 * lam)) ** 2; vs = np.sqrt(2 * m * g_ / (rho * S * CL)); cr = vc / vs
    for _ in range(50): vf = np.sqrt(m * g_ / (.5 * rho * S * CL * np.sqrt(1 + cr ** 2) * (1 - cr * CD / CL))); cr = vc / vf
    F = .5 * rho * S * CL * np.sqrt(1 + cr ** 2) * (cr + CD / CL) * vf ** 2; Pob = F / eta * (np.sqrt(F / (2 * rho * A) + vf ** 2 / 4) + vf / 2); return vs, F, Pob / 1e3, (.5 * m * vs ** 2 + Pob * h / vc) / 3.6e6
print("check against the paper, 10 m wing, 150 kg, 1 m/s, 100 m:", [round(x, 2) for x in linear(150., 10., 10., 10., 100., 1.)])
for n, m, S, d, lam, h, Pr in (("3 MW rigid kite", 6885.2, 150.3, 42.7, 12.1, 229., 3000.), ("M600 airframe", 1730.6, 32.93, 25.66, 20., 229., 600.)):
    for vc in (1., 2., 3., 5.): vs, F, Pob, E = linear(m, S, d, lam, h, vc); print(n, "climb", vc, "take-off speed %.1f on-board %.0f kW energy %.1f kWh per rated power %.4f h" % (vs, Pob, E, E / Pr))
print("M600 hover launch and landing", K0, "kWh", K0 / 600, "h; mgh share", 1730.6 * 9.81 * 229 / 3.6e6)
# this study at the density of the test site
v = np.array([6, 7, 8, 9, 10, 11, 12, 13, 14.])
