# Paper 2: figure data, figure scripts, table data and supplementary videos

This folder holds the data plotted in the figures, the figure scripts, the data of the tables and the two
supplementary videos of

> Y. Tian, W. Shi, Y. Yi, D. Zou, Y. Yang, S. Wang, *Closed-loop whole-flight energy conversion of an airborne wind
> energy kite with onboard generation*, submitted to Energy Conversion and Management (2026).

All whole flights of the paper were computed with the OpenFAWE v1.0.0 source in [`../../src/openfawe`](../../src/openfawe)
and [`../../apps/studio`](../../apps/studio), with the M600 models in [`../../cases`](../../cases).

## Terms of use

The data in [`data/`](data) and the videos in [`videos/`](videos) are covered by [`../../DATA-USE.md`](../../DATA-USE.md),
not by the Apache License 2.0: until the paper is published they may be used to check and compare, citing this
repository, but they may not be republished or used as the data of a publication or a thesis without the author's
written permission. The scripts in [`scripts/`](scripts) are under the Apache License 2.0 (see
[`../../LICENSE`](../../LICENSE)). Makani's models and flight data keep their own licences (see
[`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)).

## Figures

Every figure script reads only the files named below and writes PDF and PNG files to `out/` (ignored by Git).
Run them from the repository root, for example `python paper/paper2/scripts/fig14_cycle_results.py`. The script names
follow an earlier numbering of the figures; the first column gives the figure number in the submitted paper.

| Fig. | Content | Script | Data |
|---|---|---|---|
| 1 | The kite system in crosswind flight | `render_overview.py` | stored wake state (not included), `s8-bp6/s8-trajectory3d-Bprime.csv`, `attitude/bp7-attitude.csv` |
| 2 | Vortex system of the kite | `render_vortex_system.py`, then `fig02_vortex.py` | `../cases` geometry, `geo/fuselage-s030-r16.npz` |
| 3 | Closure weights and full-circle sections | `fig03_sections.py` | `../cases/polars/makani` |
| 4 | One flight in six phases | `render_phases.py`, then `fig04_phases.py` | `s8/s8-trajectory3d-E4.csv`, `attitude/s0b-e4-attitude.csv`, `res/turnkey-time-history-on.csv.gz` |
| 5 | Control and coupling in one control period | `build_fig05_control.js` (PowerPoint source, pptxgenjs) | none |
| 6 | Static aerodynamics against Makani's database | `fig06_static.py` | `res/s1a-static.json` |
| 7 | Crosswind lift at the states of ten field flights | `fig07_flights.py` | `res/s1b-fl6-prime-summary.json`, `fl6p/fl6p-cl-by-loop-angle.csv` |
| 8 | Electrical power against the measured bus power | `fig08_power.py` | `pw/pw-per-flight.csv` |
| 9 | Electrical energy of one whole flight | `fig08_energy.py` | `s8-bp6/s8-modes.json`, `cycle/cycle-vortex-10ms.json` |
| 10 | Time histories of the two flights | `fig10_history.py` | `attitude/s0b-e4-attitude.csv`, `attitude/bp7-attitude.csv` |
| 11 | Flight paths | `render_trajectories.py`, then `fig12_trajectories.py` | `s8-bp6/s8-trajectory3d-E4.csv`, `s8-bp6/s8-trajectory3d-Bprime.csv`, `attitude/bp7-attitude.csv` |
| 12 | Wake states of the five vortex-method modes | `render_wake_states.py`, then `fig13_wake_states.py` | stored wake states (not included) |
| 13 | Crosswind loops and mode energies | `fig11_loops.py` | `s8-bp6/s8-loops.json`, `s8-bp6/s8-modes.json` |
| 14 | Results of the cycle-energy model | `fig14_cycle_results.py` | `cycle/cycle-results.json`, `cycle/cycle-vortex-flights.json`, `cycle/cycle-vortex-10ms.json` |
| 15 | Crosswind loops in IEC turbulence | `fig16_turbulence.py` | `b2three/b2-laps-three-realizations.csv`, `b2three/uniform-Pbar-curve.csv`, `b2-f3/b2-f3-laps-vs-bp6.csv`, `cycle/cycle-vortex-anchors.json` |
| GA | Graphical abstract | `graphical_abstract_v2.py` | the renders of Fig. 1 |

`figstyle.py` holds the common style and `m600mesh.py` the surface mesh of the drawn aircraft. With the data
here, the scripts of Figs. 2–4, 6–11 and 13–15 reproduce the submitted figures. Figs. 1 and 12 and the graphical
abstract draw stored wake states of the vortex-method flight (87 MB of VTK files), which are not in this
repository.

## Tables

| Table | Content | Data |
|---|---|---|
| 10 | Cycle-energy model of the table-based and vortex-method flights | `res/cycle-energy-tables.json`, `cycle/cycle-power-curve.csv`, `cycle/cycle-overhead.csv`, `cycle/cycle-vortex-flights.json`, `cycle/cycle-vortex-anchors.json` |
| 11 | Net ground energy of flights flown directly with longer crosswind | `cycle/cycle-direct-check.csv` |

[`data/ecm/`](data/ecm) (added 2026-12-20) holds the table data of the submission to Energy Conversion and
Management: the whole-flight summary of every flight (`r3-whole-flights.csv`), the energy chain, the rotors and the
vertical force balance of flight E4 (`r1-*-E4-p2r0.csv`), the two aerodynamic models compared by flight mode
(`r2-*.csv`), the operating settings (`R5_operating_levers_*.csv`) and the data of the figures of the wind
conditions and the operating settings (`fig15_wind_conditions_data.csv`, `fig17_operating_settings_data.csv`).

## Videos

[`videos/`](videos) holds the two supplementary videos of the paper, whole flights of the vortex-method flight
from take-off at the perch to landing back on the perch, in uniform wind of 12 m/s (Video S1) and in wind shear
(Video S2), with a still of each and their captions (`Video_captions.txt`).

## Provenance

The data were assembled on 2026-11-16 from runs of the development repository; the run summaries name the commit
they were computed with (`git_commit`). Absolute paths of the machines the runs were made on have been replaced by
file names. [`MANIFEST.json`](MANIFEST.json) lists every file of this folder with its size and SHA-256.
Raw time histories and wake states are not in this repository.
