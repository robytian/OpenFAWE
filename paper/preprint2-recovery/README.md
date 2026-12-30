# Recovery of a floating kite in extreme wind and sea states: data and scripts

This folder belongs to the preprint

> Y. Tian, *Recovery dynamics and loads of a floating airborne wind energy kite in extreme wind and sea states*,
> preprint (2026).

It holds the records of the Makani M600 returning to its perch on the moored OC3 Hywind spar after gusts, direction
changes and shears, in extreme turbulence, and waiting out a storm locked on the perch, and the scripts for the figures
and the result tables. The flights were computed with the floating simulation of this repository
([`../../src/openfawe`](../../src/openfawe)). The time series of cases A, B and C are the same files as in
[`../paper3`](../paper3).

## Terms of use

Everything in [`data/`](data) falls under [`../../DATA-USE.md`](../../DATA-USE.md) and not under the Apache License 2.0:
you may use the files to check the program and to compare your own results with ours, citing this repository;
republishing them, or using them as the data of a publication or a thesis, needs the author's written permission. The
scripts in [`scripts/`](scripts) are under the Apache License 2.0 ([`../../LICENSE`](../../LICENSE)).

## How to redraw the figures and print the tables

Run the scripts from the repository root; they need numpy and matplotlib.

    python paper/preprint2-recovery/scripts/figures.py        # Figs. 2 to 8; give numbers to select, e.g. 4 6
    python paper/preprint2-recovery/scripts/tables.py         # Tables 3 to 5

The figures go to `paper/preprint2-recovery/out/`, which Git ignores.

| Figure or table | Content | Files read from `data/` |
|---|---|---|
| Fig. 1 | The unit and the deformed kite 32.4 s after the return command, rendered | none of the scripts; the state is in `fig1-state.json` |
| Fig. 2 | Flight modes after the return command | `recovery/` (cases A and B) |
| Fig. 3 | Peaks relative to the reference flight | `peaks-after-return.json` |
| Fig. 4 | Anchor tension and mooring force in each recovery mode | `recovery/se3-w1`, `a-edc`, `b-10-0`, `b-10-2` |
| Fig. 5 | Peaks against the gust amplitude | `outcomes.json`, `peaks-after-return.json` |
| Fig. 6 | Vortex method against coefficient tables | `recovery/c2r2-*`, `peaks-after-return.json` |
| Fig. 7 | Extreme turbulence, two controllers | `outcomes.json`, `peaks-after-return.json` |
| Fig. 8 | Kite locked on the perch in a storm | `recovery/c-*` |
| Table 3 | Recovery times and peaks | `recovery/`, `peaks-after-return.json` |
| Tables 4, 5 | Deformation by flight mode; rigid against flexible kite | `flexible-kite.json` |

## The files

| File | Content |
|---|---|
| `recovery/se3-w1`, `a-eog`, `a-edc`, `a-ewsv`, `a-ewsh` | Case A: normal return and returns after IEC gust, direction change, vertical and horizontal shear, Makani's controller |
| `recovery/b-<U>-<V>` | Case B: coherent gust with direction change at wind speed U and gust amplitude V (m/s), controller variant hw. `b-10-3`, `b-10-4` and `b-10-5` are the flights that did not seat |
| `recovery/c2r2-v-<U>-<V>`, `c2r2-t-<U>-<V>` | Case V: the same return with the vortex method (`v`) and with the coefficient tables (`t`), command at 445 s |
| `recovery/c-ewm-w1`, `c-ewm-w2`, `c-nwp-w1` | Case C: kite locked on the perch, extreme and normal wind, two wave realisations; the `-deck` files add the displacement `dx`, `dy`, `dz` of the deck point under the ground station |
| `outcomes.json` | How each flight of cases A, B and T ended and how long the return took |
| `peaks-after-return.json` | Largest values after the return command, with the control period and flight mode they occur in |
| `flexible-kite.json` | Case F2: peaks, times and energies with the rigid and the flexible kite, and ranges of the wingtip deflection and nodal rotation by flight mode |
| `fig1-state.json` | State of the flexible flight at 477.4 s (160 modal coordinates included), its path over the last 30 s and the wingtip deflection over the whole flight |

The series hold every tenth control period (0.1 s), the JSON files are read from the records of every period (0.01 s).
Columns of the series: `k` control period, `t` time (s), `mode` flight mode (numbers in `scripts/style.py`), `x y z` platform
position (m), `yaw pitch roll` (rad), `Fmx Fmy Fmz` mooring force (N), `T_anchor` tension at the anchor (N), `E_ground_J`
energy at the ground (J), `airspeed` (m/s), `lock_F` force of the lock (N), `src` source of the aerodynamic loads.
The coordinate x is positive against the wind.

In `outcomes.json`, `end` is `seated` for a completed return, `seat_timeout` when the kite touched the perch but was not
locked within 60 s, `stall` when it stayed in one flight mode without progress, and `time_limit` when the flight did
not come to its end in the simulated time. `peaks-after-return.json` gives values with their sign.

Not included, because no figure uses them: the series of the turbulence flights (case T), of the two unseated flights
at 12 m/s, of the flight of case B with Makani's controller and of the flights with the flexible kite (cases F1 and F2).

## Provenance

The data are copies of the run records and receipts of the development repository from November and December 2026. The four
JSON files are put together from the receipts and keep the flights that the preprint reports. The scripts are a cleaned
version of the ones used for the preprint. With matplotlib 3.10.9 and Times New Roman installed, they give Figs. 2 to 8
of the preprint pixel by pixel, and the printed tables agree with Tables 3 to 5. Another matplotlib version shifts the
panels by a pixel or two, and without Times New Roman a similar font is used. [`MANIFEST.json`](MANIFEST.json) lists
every file of this folder with its size and SHA-256.
