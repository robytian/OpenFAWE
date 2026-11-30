# OpenFAWE-II: figure data, figure scripts and supplementary videos

This folder belongs to the second part of the OpenFAWE paper pair:

> Y. Tian, W. Shi, Y. Yi, D. Zou, Y. Yang, S. Wang, *OpenFAWE: An open framework for coupled floating airborne
> wind energy kite dynamics—Part II: Floating kites and arrays*, submitted to Energy (2026).

The paper calls the floating and array simulation of this repository OpenFAWE-II. Its source is in
[`../../src/openfawe`](../../src/openfawe) (the `floating` package, `structure`, `floating_render` and the ground-station
modules), the scripts that drive the floating and array runs are in
[`../../docs/tasks/OF-0011-floating20261105`](../../docs/tasks/OF-0011-floating20261105), and the Makani buoy and site
parameters are in [`../../cases/floating`](../../cases/floating). Part I and its data are in [`../paper2`](../paper2).

## Terms of use

Everything in [`data/`](data) and [`videos/`](videos) falls under [`../../DATA-USE.md`](../../DATA-USE.md) and not under
the Apache License 2.0. Until the paper is published you may use these files to check the program and to compare
your own results with ours, citing this repository; republishing them, or using them as the data of a publication
or a thesis, needs the author's written permission. The scripts in [`scripts/`](scripts) are under the Apache
License 2.0 ([`../../LICENSE`](../../LICENSE)). The two WAMIT files of the OC3 spar (`data/WAMIT_Spar.1`, `.3`) are
come unchanged with the inputs of OpenFAST v5.0.0 and keep their Apache-2.0 licence.

## How to redraw a figure

Run a script from the repository root, for example

    python paper/paper3/scripts/fig_curves.py arrays_still

Each script reads only the files of `data/` listed below and writes a PDF and a PNG into `paper/paper3/out/`, which Git
ignores. The scripts carry the version suffixes of the drafts they were written for; the first column gives the
number of the figure in the submitted manuscript. `fig_energy_v17.py` draws three figures in one run and also
rewrites `data/energy/energy_v17.json`, the numbers behind the energy tables; a rerun reproduces that file up to the
last printed digit. `figstyle.py` sets fonts, colours and line widths for all of them.

| Fig. | What it shows | Script | Files read from `data/` |
|---|---|---|---|
| 1 | The floating kite with its free wake, rendered | `render_fig1.py`, `build_fig1_pptx.py` | stored wake state (not included) |
| 2 | Modules of the program and how they exchange data | `build_fig2_pptx.py` | none |
| 3 | All checks, each against its reference and bound | `fig_verif_summary.py` | none (values in the script) |
| 4 | Aerodynamic loads along one loop for three wake models | `fig_verif_coupling.py aero` | `verif/main-20261124/verif-bef/e-c1-r6-2.csv.gz` |
| 5 | Beam and modal model checks | `fig_verification.py` | `verif/a1.json`, `verif/b5k.json`, `verif/m3-quasi.json` |
| 6 | Mode shapes, frequencies and damping of the elastic M600 | `fig_modes.py` | `m600_modes_n4.npz`, `m600_tree_n4.json` |
| 7 | OC3 spar coefficients, our Nemoh pipeline against WAMIT | `fig_hydro_coeffs.py` | `OC3Nemoh.1`, `OC3Nemoh.3`, `WAMIT_Spar.1`, `WAMIT_Spar.3` |
| 8 | Regular-wave response amplitudes against OpenFAST | `fig_openfast_compare.py` | `o2.json`, `o2c.json`, `o2n.json` |
| 9 | Spar motions and fairlead tension in irregular waves against OpenFAST | `fig_curves.py oe1` | `verif/main-20261124/o2i-3ef0bb35/oe1-j2-series.csv.gz` |
| 10 | Shared mooring and two coupled spars against FAST.Farm | `fig_curves.py vmoor` | `verif/main-20261124/f4a-r-prime.csv.gz`, `verif/main-20261124/f4b-waves-wf2-motions.csv.gz`, `verif/main-20261124/f4b-waves-wf2-tensions.csv.gz` |
| 11 | Whole flight with the tether step and the coupling step halved | `fig_curves.py vsteps` | `verif/main-20261124/h7-c-cd.csv.gz`, `verif/main-20261124/h7-e-cd.csv.gz`, `verif/main-20261124/h7-e2-cd.csv.gz` |
| 12 | Platform loads in flight against the OpenFAST HydroDyn and MoorDyn drivers | `fig_verif_coupling.py drivers` | `verif/main-20261124/verif-c/c-series.csv.gz`, `verif/main-20261124/verif-c/c-mooring-series.csv.gz` |
| 13 | Work done on the platform and the balance residual | `fig_verif_coupling.py balance` | `verif/main-20261124/verif-bef/b-c1-r1.csv.gz`, `verif/main-20261124/verif-bef/b-c1-r3.csv.gz` |
| 14 | Wake of the floating kite in four flight modes, rendered | `render_zoom_v20.py`, `compose_render_v20.py` | stored wake states (not included) |
| 15 | Ground energy of the single floating unit and the mean power over a longer crosswind phase | `fig_energy_v17.py` | see below |
| 16 | Power, anchor tension and platform motion in four sea states | `fig_c1_histories.py` | `c1-whole-flights-20261123/c1-r1-every10.csv.gz` … `c1-r4-every10.csv.gz` |
| 17 | The spar in the same sea with and without the kite | `fig_curves.py oe2` | `verif/main-20261124/oe2/oe2-series.csv.gz` |
| 18 | Loop power from 8 to 14 m/s, spar and fixed platform | `fig_power_curve_v19.py` | `power/ec-pc-f08.history.json` … `f14`, `power/ec-pc-s08.history.json` … `s14` |
| 19 | Return to the perch after extreme gusts, direction changes and shears | `fig_curves.py recovery_a` | `recovery/se3-w1-every10.csv.gz`, `recovery/a-*-every10.csv.gz` |
| 20 | Returns after the coherent gust with direction change at three wind speeds | `fig_curves.py recovery_b` | `recovery/b-10-*-every10.csv.gz`, `validity-node3.json` |
| 21 | Ground energy after the return command | `fig_energy_v17.py` | see below |
| 22 | The kite locked on the perch through an extreme wind and sea | `fig_curves.py recovery_c` | `recovery/c-ewm-w1-every10.csv.gz`, `recovery/c-ewm-w2-every10.csv.gz`, `recovery/c-nwp-w1-every10.csv.gz` |
| 23 | Three-spar and two-spar arrays, rendered | `render_arrays_v25.py`, `compose_arrays_v25.py` | array records and wake states (not included) |
| 24 | Three spars on shared moorings in still water | `fig_curves.py arrays_still` | `arrays/main-20261124/t-s.csv.gz`, `arrays/main-20261124/t-l3-u1.csv.gz` … `u3` |
| 25 | The same array in waves, with spectra of the platform motions | `fig_curves.py arrays_waves` | `arrays/main-20261124/t-sw.csv.gz`, `arrays/main-20261124/t-l3w-u1.csv.gz` … `u3`, `arrays/main-20261124/farm-node3-l3-shared.jsonl.gz`, `arrays/main-20261124/farm-node3-l3w.jsonl.gz` |
| 26 | Power and crosswind energy of each array unit | `fig_energy_v17.py` | see below |
| 27 | Two spars with the vortex method, wake interference on and off | `fig_curves.py arrays_vortex` | `arrays/main-20261124/v-sw.csv.gz`, `arrays/main-20261124/v-l2w-u1.csv.gz`, `arrays/main-20261124/v-l2w-u2.csv.gz`, `arrays/main-20261124/wake-l2/on-unit-2.csv.gz`, `arrays/main-20261124/wake-l2/off-unit-2.csv.gz` |
| GA | Graphical abstract | `render_ga_v27.py`, `fig_graphical_abstract_v27.py` | stored wake states (not included) |

`fig_energy_v17.py` (Figs. 15, 21 and 26) reads `energy/c1_energy.json`, the whole flights in
`c1-whole-flights-20261123/`, the returns in `recovery/` and the table-based and vortex-method array units in
`arrays/main-20261124/`. Its Part I reference values are taken from the tables of Part I and are written in the
script.

With the files here, the scripts of Figs. 3–13, 15–22 and 24–27 give the submitted figures; this was checked by
running each of them in a clean copy of this folder and comparing the output with the submitted PNG files. The
rendered Figs. 1, 14 and 23 and the graphical abstract need stored wake states and full run records (several
gigabytes), which are not in this repository; their scripts are here so that the views can be repeated from a run
of your own. `fig_verification.py` also writes two bar charts that the manuscript does not use.

## Videos

[`videos/`](videos) holds the three supplementary videos:

| File | Content |
|---|---|
| `Video_S1_whole_flight_far.mp4` | Case N1: one M600 flown with the vortex method from its perch and back while the moored OC3 spar moves in a JONSWAP sea; wide camera, ground power and energy plotted underneath |
| `Video_S2_whole_flight_follow.mp4` | Case N1 again, the camera travelling with the kite |
| `Video_S3_two_units.mp4` | Case A3: two spars 400 m apart along the wind, joined by one mooring line, both kites in crosswind with the vortex method and wake interference; about 21 s of flight |

`Video_S2_whole_flight_follow.mp4` is a re-encoded copy (H.264, 4 Mbit/s, the same frames and frame rate) of the
submitted file, which is larger than the 100 MB that GitHub accepts for one file. The other two are the submitted
files.

## Provenance

The data are copies of the run receipts and every-tenth-period records of the development repository, collected for
the manuscript between 2026-11-23 and 2026-11-26; the receipts name the commit each run was computed with. Absolute
paths of the machines in `data/f4a.json` and `data/f4b-rerun3-judge3.json` were shortened to folder and file names.
`figstyle.py` was changed in one place: `save` creates the output folder if it does not exist.
[`MANIFEST.json`](MANIFEST.json) lists every file of this folder with its size and SHA-256.
