# Slow platform surge and the power of a floating kite: data and figure scripts

This folder belongs to the preprint

> Y. Tian, *Slow platform surge modulates the crosswind power of a floating airborne wind energy kite*, preprint (2026).

It holds the records of five whole flights of the Makani M600, four from the moored OC3 Hywind spar or its fixed copy
with the offshore crosswind parameters and one from the spar with the land parameters, and the scripts that turn them
into the figures and the two result tables. The flights were computed with the floating simulation of this repository
([`../../src/openfawe`](../../src/openfawe)). The time series in `data/flights/` are the same files as in
[`../paper3`](../paper3).

## Terms of use

Everything in [`data/`](data) falls under [`../../DATA-USE.md`](../../DATA-USE.md) and not under the Apache License 2.0:
you may use the files to check the program and to compare your own results with ours, citing this repository;
republishing them, or using them as the data of a publication or a thesis, needs the author's written permission. The
scripts in [`scripts/`](scripts) are under the Apache License 2.0 ([`../../LICENSE`](../../LICENSE)).

## How to redraw the figures

Run the scripts from the repository root; they need numpy, scipy and matplotlib.

    python paper/preprint1-slow-surge/scripts/flight_figures.py        # Figs. 2 to 5; give numbers to select, e.g. 3 5
    python paper/preprint1-slow-surge/scripts/surge_power.py           # Figs. 6 and 7, Tables 3 and 4

The output goes to `paper/preprint1-slow-surge/out/`, which Git ignores.

| Figure or table | Content | Script | Files read from `data/` |
|---|---|---|---|
| Fig. 1 | The floating kite, its vortex model, the mooring, and a sketch of pull and surge | none: rendered and assembled by hand | – |
| Fig. 2 | Buoy tilt in hover and crosswind, simulation and flight FCW-01 | `flight_figures.py 2` | `buoy/*.json` |
| Fig. 3 | Loop means of power, anchor tension and loop time | `flight_figures.py 3` | `flights/*-loops.json` |
| Fig. 4 | One loop averaged over loops 3 to 20 | `flight_figures.py 4` | `flights/*-every10.csv.gz`, `flights/*-loops.json` |
| Fig. 5 | Spectra of the platform motion and the anchor tension | `flight_figures.py 5` | as Fig. 4 |
| Figs. 6, 7 | Slow surge, tether power and loop power | `surge_power.py` | `flights/`, `platform/` |
| Tables 3, 4 | Surge period, damping, pull, powers; linear fits | `surge_power.py` (printed, and in `out/results.json`) | `flights/`, `platform/` |

Tables 1 and 2 list the cases and the code checks; the free-decay period of Table 2 is in `platform/o2.json`, the other
checks are documented with [`../paper3`](../paper3).

## The files

| File | Content |
|---|---|
| `flights/c1-r1`, `r2`, `r3`, `r4`, `r1l` `-every10.csv.gz` | Every tenth control period (0.1 s) of the flights R1 (still water), R2 (regular waves), R3 (irregular waves), R4 (fixed base) and R1L (still water, land crosswind parameters): flight mode, platform position and angles, anchor tension, ground power |
| `flights/c1-*-loops.json` | The same flights evaluated at every control period (0.01 s): first period of each flight mode, duration, mean power, mean tension and energies of each crosswind loop, energies by flight mode |
| `platform/b-c1-r1`, `r2`, `r3` `.csv.gz` | Work done on the platform since the start of the flight, by source (tether, water, mooring, gravity, added mass) |
| `platform/c-mooring-series.csv.gz` | Mooring force and moment on the platform in the crosswind part of R3, from the flight and from the MoorDyn driver |
| `platform/o2.json` | Free decay and regular waves of the moored spar compared with OpenFAST |
| `buoy/f3c-still-r3-buoy.json`, `f3c-waves-r3-buoy.json` | Motion statistics of the Makani buoy in two simulated flights |
| `buoy/fcw01-buoy.json` | The same statistics computed from Makani's public log of flight FCW-01; the log itself is not in this repository and is available from the [Makani flight-log dataset](https://console.cloud.google.com/marketplace/product/bigquery-public-datasets/makani-logs) |

Units are SI and are part of the column names; `k` counts control periods of 0.01 s. The platform coordinate x is
positive against the wind, so the pull of the kite moves the platform to negative x.

## Provenance

The data are copies of the run records of the development repository from November 2026. The `-loops.json` files keep the
parts of the full receipts that the scripts read. The scripts are a cleaned version of the ones used for the preprint. With
matplotlib 3.10.9 and Times New Roman installed, they give Figs. 2 to 7 of the preprint pixel by pixel, and the
printed tables agree with Tables 3 and 4. Another matplotlib version shifts the panels by a pixel or two, and without
Times New Roman a similar font is used. [`MANIFEST.json`](MANIFEST.json) lists every file of this folder with its size
and SHA-256.
