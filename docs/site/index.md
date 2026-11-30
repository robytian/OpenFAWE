# OpenFAWE

**Simulation of floating airborne wind energy: the Makani M600 on a moored spar and in farms on shared mooring lines,
whole flights with the kite's own controller, a free vortex wake and the OpenFAST hydrodynamic and mooring libraries.**

```{image} _generated/media/openfawe-floating-system.png
:alt: The floating system in OpenFAWE - the Makani M600 on the moored OC3 spar at one instant of a vortex-method whole flight, with the helical wake of its wing and rotors, the tether, the three mooring lines and the sea surface of the run
:width: 100%
```

```{rst-class} hero-caption
```
One instant of a vortex-method whole flight on the OC3 spar: the wake of the wing (blue) and rotors (orange), the
tether, the spar on the run's own sea surface and its three mooring lines, all as recorded by the run.

OpenFAWE Studio 2.0 is a Windows program that flies the Makani M600 from its perch to crosswind power and back while
the ground station rides on a floating platform, alone or in a farm of two or three spars that share their mooring
lines. The land system of version 1.0 is part of it. The source it is built from is published under Apache-2.0. The
2.0.0-rc3 pre-release computes the M600 only; the V3 soft kite and the MegAWES rigid kite come with the next version.

| | |
|---|---|
| **Floating whole flight** | GS02 on the deck of the OC3 spar; the spar a rigid body in six degrees of freedom, moved by the sea and pulled by the tether |
| **Sea and mooring** | SeaState and HydroDyn for waves and water forces, MoorDyn for the lines (OpenFAST 5.0.0); still water, regular waves or JONSWAP |
| **Farms** | Two or three spars 400 m apart on shared lines with clump weights; one mooring system for the farm, every kite with its own controller |
| **Kite** | Makani's flight controller (land or offshore parameters), tables or the vortex step method with a free wake, eight rotors, motors and power system |
| **Hardware** | Tree code on all CPU cores, or an NVIDIA GPU for the wake sums; one CPU thread per kite in a farm |
| **Output** | Replay with the moving sea, platforms and lines; plots of the platform's motions; ParaView, CSV, screenshots, GIF and MP4 |

## Where to start

- **Use the program**: [Getting started](getting-started.md) - download, check, open an example flight.
- **Learn the program module by module**: the [user guide](guide/index.md) ([中文](zh/index.md)).
- **See how it was checked**: [Validation](guide/validation.md) - each module against its reference, then coupled.
- **Work with the source**: [Source code](source-code.md) - install, run the tests, reproduce the paper.
- **Cite**: [Citing OpenFAWE](citing.md).

```{toctree}
:caption: Getting started
:maxdepth: 1
:hidden:

getting-started
```

```{toctree}
:caption: User guide
:maxdepth: 2
:hidden:

guide/index
guide/what-it-computes
guide/installation
guide/window
guide/examples
guide/replay
guide/export
guide/running
guide/output-files
guide/kite-aerodynamics
guide/rotors-power
guide/tether
guide/ground-station
guide/controller
guide/platform-sea
guide/mooring-farms
guide/coupling
guide/validation
guide/limitations
guide/faq
guide/references
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

reference/record-keys
source-code
```

```{toctree}
:caption: Project
:maxdepth: 1
:hidden:

changelog
citing
licence
```

```{toctree}
:caption: 中文
:maxdepth: 2
:hidden:

zh/index
zh/what-it-computes
zh/installation
zh/window
zh/examples
zh/replay
zh/export
zh/running
zh/output-files
zh/kite-aerodynamics
zh/rotors-power
zh/tether
zh/ground-station
zh/controller
zh/platform-sea
zh/mooring-farms
zh/coupling
zh/validation
zh/limitations
zh/faq
zh/references
zh/record-keys
```
