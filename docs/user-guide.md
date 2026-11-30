# OpenFAWE Studio 2.0 — user guide

**English** · [中文](user-guide.zh.md) · [OpenFAWE](../README.md) · [Appendix A: record keys](record-keys.md)

OpenFAWE Studio simulates a floating airborne wind energy system: the Makani M600 kite with its tether and GS02 ground
station, the ground station standing on a moored spar in the sea, and farms of several such units that share their
mooring lines. A flight runs from the perch through hover, payout and transition into crosswind loops that generate
power, and back onto the perch, while the platform moves under the kite. The land system of version 1.0 is still in
the program.

The guide has three parts. Chapters 1–8 show how to install and use the program. Chapters 9–16 take the program apart
module by module: what each module represents, where its data come from, which settings reach it and what it records.
The validation chapter and chapters 17–19 say how each module was checked, where the program stops being valid, and
where to read further. Theory is not repeated here; the aerodynamic methods are described in [1].

This guide belongs to the 2.0.0-rc3 pre-release, which computes the Makani M600 only.

Contents

1. [What the program computes](#1-what-the-program-computes)
2. [Installation](#2-installation)
3. [The window](#3-the-window)
4. [Example flights](#4-example-flights)
5. [Replay, 3-D view and plots](#5-replay-3-d-view-and-plots)
6. [Export](#6-export)
7. [Running a simulation](#7-running-a-simulation)
8. [Output files](#8-output-files)
9. [Module: kite and aerodynamics](#9-module-kite-and-aerodynamics)
10. [Module: rotors and power system](#10-module-rotors-and-power-system)
11. [Module: tether](#11-module-tether)
12. [Module: ground station, perch and deck](#12-module-ground-station-perch-and-deck)
13. [Module: flight controller and flight modes](#13-module-flight-controller-and-flight-modes)
14. [Module: platform and sea](#14-module-platform-and-sea)
15. [Module: mooring and farms](#15-module-mooring-and-farms)
16. [Module: coupling and time steps](#16-module-coupling-and-time-steps)
- [Validation](#validation)
17. [Scope and limitations](#17-scope-and-limitations)
18. [Questions and answers](#18-questions-and-answers)
19. [References](#19-references)

---

## 1. What the program computes

A flight in OpenFAWE Studio is assembled from eight modules. Each one has its own chapter below.

| Module | In one line | Chapter |
|---|---|---|
| Kite and aerodynamics | the rigid M600 airframe; its loads from Makani's tables or from the vortex step method with a free wake | [9](#9-module-kite-and-aerodynamics) |
| Rotors and power system | eight rotors as propellers or turbines, motors, the stacked power system, the energy account | [10](#10-module-rotors-and-power-system) |
| Tether | a lumped-mass line whose free length follows the drum, with the bridle | [11](#11-module-tether) |
| Ground station, perch and deck | the GS02 winch, drum, levelwind and platform azimuth; the perch the kite starts from and returns to | [12](#12-module-ground-station-perch-and-deck) |
| Flight controller | Makani's M600 controller, compiled from Makani's source, with land or offshore parameters | [13](#13-module-flight-controller-and-flight-modes) |
| Platform and sea | the OC3 spar as a rigid body in six degrees of freedom; waves and water forces from SeaState and HydroDyn | [14](#14-module-platform-and-sea) |
| Mooring and farms | MoorDyn lines for one spar, or one mooring system for a farm with shared lines | [15](#15-module-mooring-and-farms) |
| Coupling and time steps | what passes between the modules every 10 ms, and how units of a farm keep in step | [16](#16-module-coupling-and-time-steps) |

Besides whole flights, the program runs **short aerodynamic windows**: a wing held in the wind, flying a circular
crosswind loop, or flying Makani's nominal loop on its tether, with six vortex methods, rotors, gusts and wind shear.

**Hardware.** The large sums of the free wake run on all CPU cores with a tree code, or on an NVIDIA GPU; the program
finds out what the computer has. A farm needs one CPU thread per kite.

## 2. Installation

**Requirements.** Windows 10 or 11, 64-bit; 8 GB of memory (16 GB for long vortex flights); about 3.3 GB of disk for
the unpacked program and examples, and room for your own runs (a whole table flight stores about 1 GB of records). An
NVIDIA GPU with a current driver is optional.

**Steps.**

1. Download `OpenFAWE-Studio-2.0.0-rc3-win64.zip` from the Releases page of the repository.
2. Check it: in PowerShell, `Get-FileHash .\OpenFAWE-Studio-2.0.0-rc3-win64.zip` must print the SHA-256 shown on the
   release page.
3. Unzip it into a short folder whose path has only English letters, digits and spaces, for example `C:\OpenFAWE`. The
   hydrodynamic libraries cannot open input files under other paths, and Windows limits a path to 260 characters.
4. Start `OpenFAWE Studio.exe`. The program is not code-signed: if Windows shows "Windows protected your PC", choose
   "More info", then "Run anyway".

**Self-test.** In a command prompt in the program folder:

```
start /wait "" "OpenFAWE Studio.exe" --self-test
echo %errorlevel%
```

The program has no console, so it prints nothing; `start /wait` waits for it and `echo %errorlevel%` then shows 0 when
no part failed. The self-test opens and draws every example, flies a short land flight, a short floating flight on the
spar and a short two-spar farm flight and compares each, record by record, with what the same source gave when the
program was built, writes ParaView, CSV and video files, and compares the GPU wake sum with the CPU tree code when an
NVIDIA driver is present. Its report `self-test.json` is written to `%USERPROFILE%\OpenFAWE Studio runs\self-test-<time>`.
"passed": true means no part failed; a part that cannot run on this computer is marked `null`. On another computer the
short flights are usually not identical to the last digit; the report then gives the largest scaled difference for
information ([chapter 17](#17-scope-and-limitations)).

**First run.** The numerical kernels are compiled the first time they are used (a minute or two) and cached in your
user folder.

**Uninstalling.** Delete the program folder, and if you wish `%USERPROFILE%\OpenFAWE Studio runs` (your runs) and
`%LOCALAPPDATA%\numba` (the cache).

## 3. The window

![The OpenFAWE Studio window after the first second of a free flight, with its five areas numbered](media/studio-window.png)

| Area | What it does |
|---|---|
| **1 Toolbar** (top) | Run, Pause, Stop; Open run, Import job run, Play replay; Export CSV, Export ParaView, Screenshot, Export video; colour scheme; the switches Wake, Rings, Bound Gamma, Arrows, Follow; the views Near, Far, Iso, Top, Side, Front, Rear; in a farm, *Plots of:* to choose the unit; About |
| **2 Simulation set-up** (left) | Every setting of a new simulation, in groups: motion, aircraft and method, floating platform, array layout, inflow, time and wake, rotors, drawing. Settings the chosen motion does not use are greyed |
| **3 3-D view** (centre) | The kite, wake, rotor rings, tether and ground station; for floating runs also the spar, its mooring lines and the moving sea; for farms the whole field. Drag to rotate, wheel to zoom, right-drag to pan |
| **4 Time slider** (below the view) | Moves through the stored frames of a run |
| **5 Plots** (bottom) | Any recorded quantity against time, updated while a simulation runs |
| **Status line** (bottom edge) | What the program is doing, the run folder, the period reached and, in a farm, how many kites are still flying |

## 4. Example flights

The examples sit in the program's data folder, `_internal\examples` next to `OpenFAWE Studio.exe`; **Open run** starts
there until you have runs of your own. Each has a `run` folder that the program opens, and beside it `case.json` (what
the flight is, how it was computed and how the records were thinned), and for single flights `trajectory.csv` and
`energy-by-mode.csv`.

**Floating and farm examples.**

| Example | What to look at |
|---|---|
| `floating-spar-8ms` … `floating-spar-14ms` | the whole flight on the OC3 spar in Makani's JONSWAP sea (significant height 1.5 m, peak period 6.5 s), winds from 8 to 14 m/s in steps of 2 m/s: the platform's six motions while the kite takes off, flies its loops and lands |
| `floating-fixed-deck-8ms` … `floating-fixed-deck-14ms` | the same flights with the deck held still; compare the two to see what the platform's motion changes |
| `array-l3-still` | three spars in a row on shared lines in still water, every kite flying its own whole flight |
| `array-l3-jonswap` | the same farm in Makani's sea |

These were flown on Makani's aerodynamic tables at an air density of 1.22 kg/m³. The table flights stored no wave field,
so the replay draws the sea level. In the farm replays the lines are drawn as static catenaries through the recorded
platform poses.

**Land examples (from 1.0).**

| Example | Aerodynamics | Wind | What to look at |
|---|---|---|---|
| `e4-tables-10ms` | Makani's tables in every mode | uniform 10 m/s | the whole flight with the power system, mode by mode |
| `bprime6-vortex-10ms` | vortex step method with free wake and rotor rings in the flying modes, tables in hover | uniform 10 m/s | the helical tip vortices of a whole flight |
| `vortex-8ms` | as above | uniform 8 m/s | loops that use more energy than they make |
| `vortex-12ms` | as above | uniform 12 m/s | the flight of the land animation |
| `vortex-shear-10ms` | as above | shear exponent 1/7, 10 m/s at 21 m | the gain from faster wind aloft |
| `f3-vortex-turbulent` | as above | IEC 61400-1 normal turbulence, class B, mean 10 m/s | the controller holding the loops in gusts |
| `cycle-power-curve` | tables; vortex | 6–14 m/s | per flight: crosswind power, overhead energy and break-even crosswind time (CSV with a README) |

The records of every example are thinned to keep the package small: the flying modes every 0.1 s, the others every
1 s, every change of mode, and a 3-D frame at intervals stated in `case.json`. The flights themselves were computed
every 10 ms, and the energy accounts were summed over every period before thinning.

**Data use.** The examples, their results and the media made from them are covered by the
[data-use terms](../DATA-USE.md): they may be used to check an installation, to learn the program and to compare with
your own simulations, citing the repository, but not republished or used as the data of a publication or a thesis
without the author's written permission.

## 5. Replay, 3-D view and plots

1. **Open run** and choose an example's `run` folder or one of your own runs.
2. **Play replay** steps through the stored frames; the slider jumps to any frame.
3. **Colour** chooses how wake filaments are shaded: blue by the size of their circulation, red and blue by its sign,
   or one colour. **Wake** and **Rings** show or hide the wing's wake and the rotors' rings; **Bound Gamma** colours the
   wing by its bound circulation; **Arrows** shows the wind and the aerodynamic force; **Follow** keeps the kite in the
   middle of the view.
4. **Floating runs** add the spar at its recorded pose, the ground station on its deck, the mooring lines from the
   fairleads to the anchors, and the sea surface, moving with the run's own wave field when one was stored.
5. **Farm runs** open as the whole field: every unit's kite, tether, spar and ground station at its place in the farm,
   the anchor lines, and the shared lines with their clumps hanging where they are. The plots show one unit at a time
   (*Plots of:*).
6. The plots show any recorded quantity; for whole flights the defaults are the ground power and ground energy, and for
   floating runs the platform's surge, sway, heave, roll, pitch and yaw are among the choices.

## 6. Export

| Export | What you get | Notes |
|---|---|---|
| **Export CSV** | one row per record, one column per recorded number (vectors and matrices split into components) | in a farm, the unit shown |
| **Export ParaView** | a `paraview` folder with one `.vtp` file per part (wing surfaces, wake, rings, fuselage, tether, ground station, and for floating runs the platform and its mooring lines) and stored frame, the trajectory, and `run.pvd`, which ParaView opens as a time series | in a farm, the whole field with a collection file; ParaView 5.10 or newer |
| **Screenshot** | a PNG of the 3-D view | |
| **Export video** | an animated GIF of the stored frames; MP4 if `ffmpeg` is on the PATH | at most 600 GIF frames; a farm video is exported from a unit's own folder |

## 7. Running a simulation

Choose the motion and its settings on the left and press **Run**. The simulation runs in its own process; **Pause**
and **Stop** act on it, and what has been computed is kept when you stop. Each run is stored in
`%USERPROFILE%\OpenFAWE Studio runs\<date>-<time>-<name>`. The program refuses a combination it cannot fly before it
starts and says why.

**Floating whole flight.**

| Setting | Choices |
|---|---|
| Platform | OC3 spar; fixed deck (the spar's deck height, held still); fixed base on land |
| Sea | still water, regular waves or JONSWAP (spar only) |
| Significant height, peak period | 0 for Makani's design sea, or both given |
| Wave seed | empty for the seed of the OpenFAST test, or a whole number |
| Wind speed | 0 for the parameter file's 10 m/s, or 3–25 m/s |

The kite flies on Makani's tables with the power system and the blown wing. A whole flight is about 144 000 control
periods of 10 ms.

**Array whole flight.** Choose the **Array layout** — L2, two spars side by side, or L3, three in a row — and still
water or Makani's JONSWAP sea. The program checks that the computer has one CPU thread per kite. While the kites fly
the status line shows the period and the number of units still flying; the 3-D view fills when the flight ends.
*Pause* and *Stop* act between periods. A unit that ends with an error ends the farm run, and the status names the unit
and the reason. On Windows the farm flies in still water; farms in waves are offered as replays.

**Land whole flight** ("Free flight").

| Setting | Meaning |
|---|---|
| Aerodynamics | Makani's tables; or the vortex method in the flying modes (hover and the perch stay on the tables); or the vortex method with the rotor slipstream tube and the rotors' induced inflow |
| Power system | motors, stacked power system and tether loss, with the energy account |
| Rotor slipstream | the slipstream's effect on the wing, with the tables |
| Kept wake rows | rows of free wake kept behind the wing (vortex choices); default 1 872 |
| Periods | control periods of 0.01 s; 0 flies the whole flight |
| Store frame every / Store wake every | how often a 3-D frame and a frame with the wake are stored |
| Compute | for the vortex choices: CPU tree code, or CPU and GPU |

On Makani's tables a whole flight takes about three and a half hours on one CPU core; with the vortex method one to two
days, depending on the wake length and the GPU.

**Short windows** (Motion: fixed, circle, Makani loop).

| Group | Settings |
|---|---|
| Aircraft and method | four M600 models; six vortex methods; the summation (CPU tree code, CPU direct sum, GPU, CPU + GPU); CPU threads |
| Motion | fixed in the wind with incidence and sideslip; a circular loop (centre height, radius, speed); Makani's nominal loop with a tether |
| Inflow | wind speed; power-law shear and its reference height; a 1 − cos gust along, across or vertical to the wind |
| Time and wake | time step, number of steps, vortex core, rows that move freely, rows kept |
| Rotors | the eight actuator discs with their vortex rings: speed, nodes per ring, core at the surfaces, ring steps kept |
| Drawing | fuselage (drawn, not in the aerodynamics), tether, ground station, how often a frame is stored |

## 8. Output files

Every run folder holds:

| File | Content |
|---|---|
| `spec.json` | every setting of the run, the program version, the controller library and its SHA-256, the wind, the reference area and chord |
| `records.jsonl` | one JSON line per time step (short windows) or control period (whole flights): time, mode, pose, velocities, forces and moments, coefficients, tether tension, rotor speeds and thrusts, and with the power system the energies of the period |
| `frames/frame_NNNNNN.npz` | the stored 3-D frames: pose, surfaces, wake nodes and circulations, rings, tether nodes |
| `status.json` | state (running, complete, stopped, failed), steps, how the flight ended, the energy account by mode |
| `settings.json` | (whole flights) the settings of the flight model as it ran |

A **floating** run adds:

- `floating.json` — the platform, its place in the 3-D world, the sea and seabed levels, the mooring lines (anchors,
  fairleads, length, weight, stiffness) as read from the run's MoorDyn input, and the SHA-256 of the HydroDyn, SeaState
  and MoorDyn inputs;
- `wave-field.npz` — with waves, the wave field of the run's own SeaState input, used to draw the moving sea;
- in `records.jsonl`, the spar's position and orientation every period (`base_x`) and its six motions
  (`studio_platform_*`).

A **farm** run holds `array.json` (the layout, each unit's place, the farm's MoorDyn input and its lines), `array/` (each
unit's flight records and the farm's line tensions, every 10 periods) and `units/1`, `units/2` (and `units/3`), each a
floating run folder that opens on its own.

**Signs and frames.** Positions are in the ground frame of the flight, z up. Ground energy is positive when it is
delivered to the ground. The body axes of `rotation` point from nose to tail (x), to starboard (y) and up (z); `Xg` is in
Makani's ground frame (x north, y east, z down). Platform motions follow OpenFAST's platform frame. Every record key with
its unit and meaning is listed in [Appendix A](record-keys.md).

## 9. Module: kite and aerodynamics

**What it represents.** The M600 airframe as one rigid body: a wing of 25.66 m span, the fuselage, the horizontal and
vertical tails with their control surfaces, and eight rotor pylons. Mass, inertia and geometry come from Makani's M600
parameter files in [`cases`](../cases).

**Two ways to get the loads.**

- *Makani's tables.* The aerodynamic database of the M600 (Makani's baseline tables with spoiler offsets and the hover
  model) gives force and moment coefficients from incidence, sideslip, body rates and flap deflections. This is the
  path of every floating and farm flight, and of hover and the perch in every flight.
- *The vortex step method with a free wake* [1]. The wing and tails are lifting surfaces whose sections follow
  two-dimensional polars; every time step they shed vortex filaments that move with the local flow and form the free
  wake. In the land whole flight it is used in the flying modes; in the short windows six variants are offered (vortex
  step method, lifting line and vortex lattice, each with a free or a straight wake).

**Settings.** Aerodynamics, kept wake rows, store wake every, vortex core and compute ([chapter 7](#7-running-a-simulation)).

**Records.** Incidence, sideslip, airspeed, the aerodynamic force and moment in body axes, coefficients; with the vortex
method the bound circulation along the span and the wake in the stored frames.

**Checked by** [V1](#v1-aerodynamics-against-published-data) and [V2](#v2-the-free-wake).

## 10. Module: rotors and power system

**What it represents.** Eight rotors on the two pylons. In hover and transition they drive the kite as propellers; in
crosswind flight the wind turns them and the motors work as generators. Thrust and torque come from Makani's Rev4 rotor
tables. The motors and the stacked power system turn shaft power into electrical power, and the tether carries it to
the ground station with its own resistive loss.

**Energy account.** In every control period the program books the energy of the rotor shafts, the aerodynamics, the
motors (electrical and mechanical), the ground, the tether loss and the energy stored in the spinning rotors and the
power system; the sums must close. `status.json` and `energy-by-mode.csv` give the ground energy of every flight mode.

**In the vortex method** the rotors' wakes are actuator discs with vortex rings, or an undeformed slipstream tube with
the rotors' induced inflow.

**Settings.** Power system, rotor slipstream; in the short windows rotor speed, ring nodes and ring steps kept.

**Records.** Rotor speeds, thrusts and torques, motor and bus power, ground power and the energies of each period.

**Checked by** [V5](#v5-the-whole-flight).

## 11. Module: tether

**What it represents.** The tether as a chain of point masses joined by elastic segments, with aerodynamic drag on each
segment and the bridle at the kite. Its free length changes as the drum turns: nodes are added or removed at the drum
end during payout and reel-in. The model follows Makani's simulator and uses its 19 nodes at full length (425.8 m).

**Ends.** The kite end is the bridle point; the ground end is the levelwind and drum of the ground station, which on
the spar sits on the moving deck. The tension at the ground end is the force the platform module receives.

**Records.** Tension at both ends, free length, payout speed and the node positions in the stored frames.

**Checked by** [V4](#v4-tether-and-ground-station).

## 12. Module: ground station, perch and deck

**What it represents.** The GS02 ground station: the platform that turns in azimuth to follow the kite, the drum and
winch that pay out and reel in the tether, the levelwind, and the transform between the reel configuration and the
high-tension configuration of crosswind flight. The perch holds the kite before take-off and after landing; contact
with it is modelled by Makani's three contact points.

**On the spar** the ground station stands on the deck, so its azimuth, drum and perch move with the platform. On the
fixed deck it stands at the same height but does not move.

**Records.** Ground-station mode and transform stage, platform azimuth, drum angle and speed, perch contact forces.

**Checked by** [V4](#v4-tether-and-ground-station).

## 13. Module: flight controller and flight modes

**What it represents.** Makani's M600 flight controller, compiled from Makani's C source into a library that the program
calls every 10 ms, as Makani's simulator does. It reads the simulated state directly (ideal sensors). The released
library does not use the GNU Scientific Library: its linear-algebra routines were replaced by the program's own
implementation ([V3](#v3-makanis-flight-controller)). Two parameter sets are included: Makani's land test site, and
Makani's offshore test site, which the floating and farm flights use.

**The flight modes.** The controller flies sixteen modes in a fixed order.

![The sixteen flight modes in the order they are flown](media/flight-modes.svg)

| Mode | What happens |
|---|---|
| PilotHover | the start: hover held by pilot commands before the automatic sequence |
| Perched | on the perch, rotors idle |
| HoverAscend | lifts off the perch and climbs a few metres |
| HoverPayOut | hovers while the winch pays out the tether |
| HoverPrepTransformGsUp | prepares the ground station's transform to high tension |
| HoverTransformGsUp | the ground station turns its drum and platform into high tension |
| HoverFullLength | hovers at full tether length |
| HoverAccel | accelerates out of hover |
| TransIn | transition from hover into crosswind flight |
| CrosswindNormal | crosswind loops: the rotors generate power |
| CrosswindPrepTransOut | prepares the transition out of crosswind |
| HoverTransOut | transition back to hover |
| HoverPrepTransformGsDown | prepares the transform back to reel |
| HoverTransformGsDown | the ground station turns back |
| HoverReelIn | hovers while the tether is reeled in |
| HoverDescend | descends onto the perch |

**Records.** The flight mode, the gates the controller checks, its commands to the flaps and rotors, and the controller
library's SHA-256 in `spec.json`.

**Checked by** [V3](#v3-makanis-flight-controller) and [V5](#v5-the-whole-flight).

## 14. Module: platform and sea

**What it represents.** The OC3 Hywind spar of the OpenFAST regression tests [3, 4]: a column reaching 120 m below the
water line, held by three catenary lines. The program moves it as a rigid body with six degrees of freedom. Every
control period it takes the forces of the water from HydroDyn and SeaState, the forces of the lines from the mooring
module, gravity, and the pull of the tether at the deck, and advances the platform's motion.

**The sea.** SeaState builds the wave kinematics: still water, regular waves, or an irregular JONSWAP sea with a given
significant height, peak period and random seed. HydroDyn turns them into forces on the spar from potential-flow
coefficients and viscous drag, as set up in the OpenFAST test it comes from. Both are the libraries of OpenFAST 5.0.0, compiled
for Windows and called through their C interfaces.

**Inputs.** The HydroDyn, SeaState and MoorDyn input files of the OC3 test case, with the sea set by the run's settings.
`floating.json` records their SHA-256.

**Records.** The spar's position and orientation (`base_x`), the six platform motions (`studio_platform_*`), and for the
moving sea the stored wave field.

**Checked by** [V7](#v7-the-floating-platform-and-the-mooring).

## 15. Module: mooring and farms

**One spar.** MoorDyn [5] computes the three lines as lumped-mass cables lying on the seabed and rising to the fairleads,
with their weight, axial stiffness and drag; it returns the line forces on the spar every period.

**Farms.** Layout L2 places two spars side by side, L3 three in a row, 400 m apart. Neighbours are joined by a shared
line that hangs between their fairleads; a clump weight at its middle is sized so that at rest each shared line pulls
on a fairlead as one of the spar's own lines does. The middle spar of L3 keeps two anchor lines, the end spars two of
their three. One MoorDyn system carries all the lines of the farm, so a pull on one spar reaches its neighbours
through the shared lines.

**Records.** Line tensions at fairleads and anchors (`array/` in a farm, every 10 periods), and the line shapes drawn in
the 3-D view.

**Checked by** [V7](#v7-the-floating-platform-and-the-mooring).

## 16. Module: coupling and time steps

**One control period (10 ms).** The controller reads the state and sets its commands. The kite, rotors and tether are
advanced with the tether's ground end at the deck's position and velocity, and the platform is advanced with the
tether's pull at the deck together with the forces from HydroDyn, SeaState and MoorDyn; the ground station moves with
the platform. Inside the period the tether is integrated with steps of 1 ms.

**Farms.** Each kite flies in its own process with its own controller, tether and spar. Every period the farm's single
MoorDyn system receives the pose of every spar and returns the line forces on each, and the units advance together,
period by period, so that none runs ahead of the others.

**What is not coupled.** The spars do not affect each other through the water; in the farm flights the kites' wakes do
not reach the other kites ([chapter 17](#17-scope-and-limitations)).

**Checked by** [V7](#v7-the-floating-platform-and-the-mooring) and [V6](#v6-repeatability-across-machines-and-restarts).

## Validation

Every module was checked against its own reference, then coupled and checked again. Each bound was written down before
the run it judged. The results below passed on those bounds; checks that did not pass on the bound first written are
in [chapter 17](#17-scope-and-limitations).

### V1 Aerodynamics against published data

- **Independent code.** Given the same input, the open-source vortex-step-method code [2] reproduces the program's
  vortex step method to 1e-9 on the rigid M600 wing and within 0.3 % in lift and 0.9 % in drag on the TU Delft V3 kite
  [1].
- **RANS and wind tunnel (TU Delft V3 kite).** The lift agrees with RANS within 3.1 % [1]; at 5.4° and 7.4° the lift of
  the polar-coupled methods lies within −12 % to +5 % of the wind-tunnel values. At low incidence lift and pitching
  moment differ from the measurements for every code compared, RANS included.
- **M600.** The straight-wake methods are within −1.6 % to +0.8 % of the open-source code's lift.

### V2 The free wake

- The wake length needed is fixed by the far field of the starting vortex; the vortex core must stay below the narrowest
  panel width [1].
- **CPU and GPU sums.** The tree code and the GPU match the exact direct sum within the bounds set beforehand; in double
  precision the GPU agrees with the tree code within 2e-15 m/s on wakes of 468 to 3 744 rows.

### V3 Makani's flight controller

- The library is compiled from Makani's C source without change and called every 10 ms.
- **Windows against Linux.** Over the first 4 000 control periods of the whole flight every discrete quantity (flight
  mode, gates, ground-station mode) matched at every period and the continuous ones within 3.6e-12; two Windows runs
  were identical to the last bit.
- **Without the GNU Scientific Library.** The replacement routines were compared with the GSL on 10 500 random matrices
  and on every system the controller solved in its first 2 000 periods: QR factorisations, column permutations,
  singular values and error codes agree. Flown in closed loop for 42 000 periods with both libraries, every flight mode
  began at the same period and the ground energy agreed to 1.0e-11. The whole land flight on Windows with the released
  library ended at the same period as the reference (143 601), with every mode the same length and the net ground
  energy within 2.7e-11.

### V4 Tether and ground station

Both were transcribed from Makani's simulator (C++) and compared with Makani's own code, compiled unchanged and driven
with the same inputs:

- **Tether** — full length on a circle and paying out at 2 m/s from 100 to 220 m, each with and without wind: node
  positions within 2e-14 of the tether length, node velocities within 4e-12 of 50 m/s, end forces within 1.3e-10
  relative, the same active nodes at every sample.
- **Ground station** — reeling at 1 and 2 m/s, the transform to high tension and holding high tension with the detwist
  following the loop, 6 001 to 24 001 samples each: discrete states identical at every sample, continuous states
  identical or within 3e-19, outputs within 1.4e-12 ([chapter 17](#17-scope-and-limitations)).

### V5 The whole flight

- **The flight completes**: from the perch through the sixteen modes in order and back onto the perch, every gate passed
  by the controller itself.
- **The energy account closes** in every control period within 9.0e-7 times the bound written for it on land; on the
  spar the per-period account closes to 9.2e-16 against a bound of 1e-9.
- **Repeatable**: the same flight in two processes gives identical records.
- **Turbulent wind**: the IEC 61400-1 normal turbulence field (class B, from TurbSim) has the requested mean and standard
  deviations (hub-height intensity 18.34 %; the three standard deviations within 4e-7 of the request), and the program
  reads it exactly as OpenFAST's InflowWind does at 48 050 grid points and 1 000 random points.
- **Vortex method in a whole land flight** (`bprime6-vortex-10ms`): ends normally; the energy account closes in every
  period; all 53 832 periods of the five vortex modes were solved by the vortex method, one of them by the fallback that
  treats the panels of largest residual by strip theory.

### V6 Repeatability across machines and restarts

- Records do not depend on whether wake frames are stored.
- A flight killed twice and resumed gave records, energy account and end identical to the uninterrupted flight. The
  program itself does not resume: a stopped flight keeps its records up to the stop.
- On another machine a flight is in general not identical to the last bit ([chapter 17](#17-scope-and-limitations)).
- **A whole floating flight, Windows against Linux.** The flight computed by the Windows program kept the Linux flight's
  sequence of flight modes and every mode's length (bound 1 %), its whole ground energy (bound 1e-6) and its largest
  platform offset (bound 1 cm).

### V7 The floating platform and the mooring

- **Against OpenFAST in irregular waves.** With the same HydroDyn, SeaState and MoorDyn inputs and JONSWAP seas of 1.5 m
  and 6 m significant height over 1 200 s, the root-mean-square difference of each platform motion stays within 1.5 % of
  OpenFAST's standard deviation of that motion (bound 2 %), and the fairlead tensions within 0.04 % of OpenFAST's
  largest tension (bound 2 %).
- **Forces in flight.** The platform motion of a coupled flight, played through OpenFAST's own HydroDyn and MoorDyn
  drivers, gives back the water and line forces used in the flight within 0.4 % and 1.7 % (root-mean-square difference
  over standard deviation, crosswind phase).
- **Two MoorDyn versions.** The C library used in flight and OpenFAST's Fortran MoorDyn, moved through the same platform
  motions, agree within 0.16 % in fairlead tension once both have converged in line discretisation.
- **Shared lines against FAST.Farm 5.0** [6]. Two floating platforms on a shared line with a clump, in still water and in
  waves of two phase relations: platform motions within 1.5 %, line tensions within 0.35 %; replaying FAST.Farm's own
  platform motions for 600 s gives all eleven line tensions within 0.114 %.
- **Time steps.** Halving the tether's step (1 ms to 0.5 ms) moved the compared quantities of a floating flight by at
  most 4.9e-5, halving the coupling step (10 ms to 5 ms) by at most 6.4e-4, both against a bound of 1e-2.
- **Energy of the platform.** The work done on the spar by the tether, water, lines and gravity balances its change of
  energy within 7.0e-4 (bound 1e-3).
- **The program against its scripts.** A floating flight and a farm flight in the program reproduce, period by period
  and bit for bit, the scripts with which the offshore results were computed.

## 17. Scope and limitations

**The kite and the land system.**

- The kite is a rigid body; the wing does not bend or twist.
- The controller runs with ideal sensors: it reads the simulated state directly, without Makani's estimator and sensor
  models.
- In hover and on the perch the aerodynamics come from Makani's whole-aircraft tables, also in vortex-method flights.
- The tether does not touch the ground or the sea.
- Only the M600 is offered; its control and data are Makani's. The V3 soft kite and the MegAWES rigid kite come with the
  next version.
- **Differences in the last digits grow over a whole flight.** The closed loop amplifies them: two whole flights whose
  wind-shear exponent differed by one part in 10^12 ended 20.9 s apart (1 338.6 s and 1 317.7 s) with net ground
  energies 1.3 % apart (−387.8 and −393.0 MJ), both with 20 crosswind loops. Compare a flight on another computer with
  the examples at this level, not digit by digit.
- **The land vortex-method examples** (all land examples but `e4-tables-10ms`) were computed with the research build of
  the controller library, which uses the GNU Scientific Library; they were not recomputed with the released library.
- **Checks that did not pass on the bound first written and were then read a second way.**
  - *Linear algebra without the GSL, function by function.* The solutions of the controller's 8×5 thrust-allocation
    systems (condition number about 2.5e4) differed from the GSL's by up to 6.6e-11 against a bound of 1e-12·(1 + |x|),
    and the rank of 248 rank-deficient random matrices differed when counted with a tolerance below their rounding
    noise. Read against the rounding scale of each system (|Δx| ≤ 8·κ·ε·|x|) the largest ratio was 4.4 of 8; with a
    tolerance above the rounding noise every rank agreed. The closed-loop and whole-flight checks of V3 then passed on
    the bounds first written.
  - *Ground-station outputs.* In two of the four comparisons with Makani's C++ one tether-force component differed by
    1.38e-12 against a bound of 1e-12; compared as vectors the outputs agree within 1.1e-15.
- **Checks that did not pass and were not read a second way.** Each comes from a method of Makani's simulator that the
  program keeps as it is.
  - *The variable-length tether at full length against the fixed-length tether:* node forces 7.8e-11 apart against
    1e-12; Makani finds the first segment's length by repeated addition, 8e-14 m off half a segment, and the tether's
    stiffness enlarges that.
  - *The static catenary with a short tether:* within 0.30 % at the full 425.8 m, but at 80 m up to 2.7 % in tension
    and 2.4 %–4.0 % in sag, and at 200 m 0.6 %–1.0 %, against 0.5 %: 19 nodes are coarse for a short tether.
  - *At rest on the perch:* with gravity and the contacts only the kite moved 40 mm and turned 0.8° in 10 s against 5 mm
    and 0.1°; Makani's contact friction is viscous below 1 m/s, so the kite creeps. In a whole flight the kite spends
    some ten seconds on the perch.

**The floating system and farms.**

- The farm flights use Makani's tables; the kites' wakes do not reach the other kites.
- The spars do not interact through the water: each HydroDyn sees the undisturbed sea at its own place.
- Hover and the perch use the whole-aircraft tables, as on land.
- The fixed deck and the fixed base have no platform motion; the deck height is the spar's at rest.
- The shared lines were compared with FAST.Farm on the platforms of FAST.Farm's own shared-mooring test, not on the OC3
  spar; no tank data of a shared mooring are public.
- The Windows program cannot compute a farm in waves (its wave library lacks the farm version); such farms are replays.
- The Windows HydroDyn and SeaState libraries and the Linux ones built from the same source agree to below 2e-8 of each
  force component's largest value under prescribed motion, not bit for bit.
- Above Makani's design wind range the controller may not finish a whole flight; such flights end early and say why.
- Results are research output and are not validated for design, certification or safety decisions.

## 18. Questions and answers

**The program does not start.** Unzip the whole folder first; use a short path with English letters only; check that
the antivirus did not quarantine a file; run the self-test ([chapter 2](#2-installation)) and read `self-test.json`.

**A floating flight ends with an error at the start.** The path of the program folder probably holds characters other than English
letters, digits and spaces; move the folder (for example to `C:\OpenFAWE`).

**The array choice is grey or refused.** The computer has fewer CPU threads than the layout has kites, or a sea with
waves was chosen on Windows.

**The GPU choices are grey.** No usable NVIDIA GPU was found: update the driver, or use the CPU choices, which give the
same results.

**MP4 export fails.** Install ffmpeg and put it on the PATH, or export a GIF.

**My numbers differ from the examples.** Rounding differs between processors and thread counts, and the closed loop
amplifies such differences over a whole flight; [chapter 17](#17-scope-and-limitations) says by how much.

## 19. References

[1] Y. Tian, S. Wang, *Free-vortex-wake dynamics of airborne wind energy kites in crosswind flight*, arXiv:2610.37313
(2026). [doi:10.48550/arXiv.2610.37313](https://doi.org/10.48550/arXiv.2610.37313)

[2] O. Cayon, M. Gaunaa, R. Schmehl, *Fast aero-structural model of a leading-edge inflatable kite*, Energies 16 (2023)
3061. [doi:10.3390/en16073061](https://doi.org/10.3390/en16073061). Code: [Vortex-Step-Method](https://github.com/awegroup/Vortex-Step-Method), TU Delft

[3] J. Jonkman, *Definition of the Floating System for Phase IV of OC3*, NREL/TP-500-47535, National Renewable Energy
Laboratory (2010).

[4] OpenFAST, version 5.0.0, National Renewable Energy Laboratory. https://github.com/OpenFAST/openfast (Apache-2.0):
HydroDyn, SeaState and MoorDyn, and the OC3 spar's regression-test inputs.

[5] M. Hall, A. Goupee, *Validation of a lumped-mass mooring line model with DeepCwind semisubmersible model test
data*, Ocean Engineering 104 (2015) 590–603.

[6] J. Jonkman, J. Annoni, G. Hayman, B. Jonkman, A. Purkayastha, *Development of FAST.Farm: a new multi-physics
engineering tool for wind-farm design and analysis*, AIAA SciTech 2017, paper 2017-0454.
