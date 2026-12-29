# Paper 2: figure data, figure scripts, table data and supplementary videos

This folder holds the data plotted in the figures, the scripts of the annual analysis and of the figures, the data of the
tables and the two supplementary videos of

> Y. Tian, W. Shi, Y. Yi, D. Zou, Y. Yang, S. Wang, *Launch and landing energy of an onboard-generation airborne wind
> energy kite from single flights to annual operation*, manuscript (2026).

All whole flights of the paper were computed with the OpenFAWE source in [`../../src/openfawe`](../../src/openfawe)
and [`../../apps/studio`](../../apps/studio), with the M600 models in [`../../cases`](../../cases).

## Terms of use

The data in [`data/`](data) and the videos in [`videos/`](videos) are covered by [`../../DATA-USE.md`](../../DATA-USE.md),
not by the Apache License 2.0: until the paper is published they may be used to check and compare, citing this
repository, but they may not be republished or used as the data of a publication or a thesis without the author's
written permission. The scripts in [`scripts/`](scripts) are under the Apache License 2.0 (see
[`../../LICENSE`](../../LICENSE)). Makani's models and flight data and the ERA5 wind data keep their own licences (see
[`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)).

## Annual analysis

The scripts need Python 3 with NumPy, pandas and Matplotlib. They read and write [`data/annual/`](data/annual), so the
committed results can be recomputed in place, in this order (about three minutes in all):

| Script | Results in `data/annual/` | Used in |
|---|---|---|
| `annual_operation.py` | `annual_operation_results.csv`, `annual_operation_split.csv`, `annual_operation_threshold_maps.csv` | Table 4, Table S13, Fig. 8c |
| `annual_endurance.py` | `annual_endurance.csv`, `annual_winch.csv` | Fig. 8e and f, Tables S13 and S14 |
| `annual_extra.py` | `annual_by_year.csv`, `annual_settings.csv`, `example_paths.npz` | Figs. 7c, 8b, d and g, Table S15 |
| `annual_aerodynamic_model.py` | `annual_aerodynamic_model.csv` | Section 4.3, Table S13 |
| `closed_form_test.py` | `closed_form_test.csv` | Fig. 9a, Table S17 |
| `rule_tests.py` | `rules_holdout.csv`, `rules_losses.csv`, `rules_min_wind.csv`, `rules_random_order.csv` | Fig. 9b, Tables S16, S18 and S23 |
| `closed_form_figure_data.py` | `closed_form_cut_in.csv`, `closed_form_overhead.csv` | Fig. 9c and d |
| `annual_curves.py` | `annual_curves.csv`, `annual_curves_monthly.csv`, `annual_curves_sensitivity.csv` | Table 5, Fig. 10e–h, Tables S19 and S21–S23 |
| `annual_mx2_overhead.py` | `annual_mx2_overhead.csv` | Section 4.8, Table S23 |

Inputs in the same folder:

| File | Content |
|---|---|
| `m600_reference_flights_rho1225.csv` | Table-based whole flights at 1.225 kg/m³, 7–20 m/s: mean loop power, overhead energy and time (Table S12) |
| `m600_reference_flights_rho1026.csv` | The same at the density of the test site, 6–14 m/s (Table S3) |
| `m600_vortex_flights_rho1225.csv` | Vortex-method whole flights at 1.225 kg/m³ and 8, 10, 12, 14 and 18 m/s (Table S12) |
| `m600_300m_tether_flights.csv` | Table-based whole flights with a 300 m tether (Table S20, Fig. 10b–d). `loop`: `cone`, loop scaled with the tether; `raised`, same loop radius; `small`, 90 m radius. `P` in kW, `E` and `T` overhead in MJ and s (`L`, launch and `D`, landing), `Tst` break-even duration in h; the columns ending in `600` give the 425.8 m tether |
| `overhead_scaled_300m.csv`, `overhead_scaled_mx2.csv` | Overhead estimated by similarity for a lighter and for the same tether pull (Fig. 10c, Table S24) |
| `power_curves_kW.csv` | Loop power against the wind speed (Fig. 10e, Table S21). The curves of the M600 as flown and of the MX2 are read from the figures of Makani's report [1] |
| `field_points.csv` | Medians and 5–95 % ranges of the field loops of the M600 (Fig. 3e), read from a figure of Makani's report [1] |
| `era5_hourly_4sites_2018_2025.csv.gz` | Hourly wind speed at 100, 228.69 and 300 m and air density at the four sites, 2018–2025, derived from ERA5 [2] |

Site codes: IE Bangor Erris, NO Karmøy, PT Porto Santo, CN Rushan.

## Figures

`python paper/paper2/scripts/figures.py` draws Figs. 2–10 and Figs. S1–S4 from the data here and writes PDF and PNG files to
`out/` (ignored by Git); names such as `figure_3` or `figure_S1` select single figures.

| Fig. | Content | Data |
|---|---|---|
| 1 | Whole-flight model of the M600 system | `render_overview.py` and `build_schematics_pptx.js`, from a stored wake state (not included) |
| 2 | One flight in six phases | `figures_main/render_phase*`, `attitude/` |
| 3 | Comparison with field flights | `fl6p/`, `res/s1b-fl6-prime-summary.json`, `pw/`, `annual/field_points.csv`, `annual/power_curves_kW.csv` |
| 4 | Energy of the whole flight | `s8-bp6/`, `cycle/cycle-vortex-10ms.json` |
| 5 | Whole flights in different winds | `cycle/`, `flights/fig15_wind_conditions_data.csv`, `b2three/`, `b2-f3/` |
| 6 | Crosswind loops and wakes | `s8-bp6/`, `figures_main/render_wake*` |
| 7 | Operating settings of the flight controller | `flights/fig17_operating_settings_data.csv`, `annual/annual_settings.csv` |
| 8 | Annual operation of the M600 | `annual/` |
| 9 | Closed form of launching and landing | `annual/` |
| 10 | Shorter tether and annual operation with five power curves | `annual/` |
| S1 | Vortex model of the lifting surfaces and rotor slipstreams | `figures_main/render_vortex_system*`, `figures_main/fig03_sections_data.csv` |
| S2 | Order of computation in one control period | none |
| S3 | Lifting-surface model and Makani's low-incidence database | `res/` |
| S4 | Ground-energy difference between the two flights | `s8-bp6/`, Table S8 |

The pictures in `data/figures_main/` were rendered with `render_phases.py`, `render_vortex_system.py` and
`render_wake_states.py`; the stored wake states (87 MB of VTK files) are not in this repository. `figstyle.py` holds the
common style, `m600mesh.py` the surface mesh of the drawn aircraft and `fig02_vortex.py` the schematics of Fig. S1. The other
`fig*.py` scripts draw single panels from the same data; their numbers are not those of the figures of the paper.

## Tables of the flights

| Table | Data |
|---|---|
| 3, S1, S7 | `s8-bp6/s8-modes.json`, `flights/r1-energy-chain-E4-p2r0.csv`, `flights/r2-by-mode.csv` |
| S2 | `flights/r1-rotors-E4-p2r0.csv`, `flights/r1-balance-E4-p2r0.csv` |
| S3, S4 | `flights/r3-whole-flights.csv`, the summary of every flight at the density of the test site |
| S5 | `cycle/cycle-direct-check.csv` |
| S6 | `flights/rotor_slipstream_treatments.csv` |
| S8 | `flights/r2-pairs-summary.csv`, `flights/r2-pairs-by-mode.csv` |
| S9 | `flights/R5_operating_levers_summary.csv`, `flights/R5_operating_levers_by_mode.csv` |
| S11 | `flights/r1-energy-chain-E4-p2r0.csv` |

## Videos

[`videos/`](videos) holds the two supplementary videos of the paper, whole flights of the vortex-method flight
from take-off at the perch to landing back on the perch, in uniform wind of 12 m/s (Video S1) and in wind shear
(Video S2), with a still of each and their captions (`Video_captions.txt`).

## Provenance

The flight data were assembled on 2026-11-16 from runs of the development repository, the flights with a 300 m tether and
the vortex-method flights at 1.225 kg/m³ were added on 2026-12-29; the run summaries name the commit they were computed
with (`git_commit`). Absolute paths of the machines the runs were made on have been replaced by file names.
[`MANIFEST.json`](MANIFEST.json) lists every file of this folder with its size and SHA-256. Raw time histories and wake
states are not in this repository.

`era5_hourly_4sites_2018_2025.csv.gz` contains modified Copernicus Climate Change Service information 2018–2025. Neither
the European Commission nor ECMWF is responsible for any use that may be made of the information it contains.

1. P. Echeverri, T. Fricke, G. Homsy, N. Tucker, *The energy kite: selected results from the design, development and
   testing of Makani's airborne wind turbines*, Part I of III, Makani Technologies LLC, 2020,
   https://doi.org/10.5281/zenodo.13608136.
2. H. Hersbach et al., *The ERA5 global reanalysis*, Q. J. R. Meteorol. Soc. 146 (2020) 1999–2049,
   https://doi.org/10.1002/qj.3803.
