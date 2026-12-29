<p align="center">
  <a href="docs/media/openfawe-v2-floating-orbit.mp4"><img src="docs/media/openfawe-v2-floating-orbit.gif" alt="OpenFAWE 2.0: the Makani M600 on the moored OC3 spar, its vortex-method flight stopped in time while the camera circles the spar, the tether, the three mooring lines, the moving sea and the helical free vortex wake of the kite's wing and rotors" width="100%"></a>
</p>

<h1 align="center">OpenFAWE</h1>

<p align="center">
  <b>Open-source simulation of floating airborne wind energy</b><br>
  OpenFAWE Studio 2.0 · Makani M600 on a moored spar and in shared-mooring farms · free vortex wake · HydroDyn, SeaState and MoorDyn · CPU and GPU
</p>

<p align="center">
  <a href="https://github.com/robytian/OpenFAWE/releases"><img src="https://img.shields.io/github/v/release/robytian/OpenFAWE?include_prereleases&color=1f7ea2&label=release" alt="release"></a>
  <a href="https://doi.org/10.48550/arXiv.2610.37313"><img src="https://img.shields.io/badge/arXiv-2610.37313-b31b1b" alt="arXiv 2610.37313"></a>
  <img src="https://img.shields.io/badge/program-Windows%2064--bit-0f2738" alt="program: Windows 64-bit">
  <img src="https://img.shields.io/badge/offshore-OpenFAST%205.0.0%20libraries-2b6f8e" alt="offshore: OpenFAST 5.0.0 libraries">
  <img src="https://img.shields.io/badge/source%20licence-Apache--2.0-4a5560" alt="source licence: Apache-2.0">
</p>

<p align="center">
  <a href="#openfawe-studio-20">Studio 2.0</a> ·
  <a href="#farms-on-shared-moorings">Farms</a> ·
  <a href="#example-flights">Example flights</a> ·
  <a href="#how-it-was-checked">How it was checked</a> ·
  <a href="#papers-and-their-data">Papers</a> ·
  <a href="#the-land-system-openfawe-studio-10">Land system</a> ·
  <a href="#cite">Cite</a>
</p>

---

The picture above stops one vortex-method flight of the M600 on the OC3 Hywind spar at the moment the kite leaves its
crosswind loops, and walks the camera once around it. Everything drawn is the run's own state at that instant: the
spar's pose on the sea, the sea surface from the run's SeaState wave field, the three catenary mooring lines, the
tether, and the wake that the wing (blue, shaded by the size of its circulation) and the rotors (orange) have shed
during the last loops.

## OpenFAWE Studio 2.0

OpenFAWE Studio is a Windows program. Version 2.0 puts the ground station of the Makani M600 on a floating platform
and lets several floating units share their mooring lines. The kite flies from its perch to crosswind power and back
under Makani's own flight controller, while the platform under it heaves, pitches and drifts in the sea.

| | |
|---|---|
| **Floating whole flight** | The GS02 ground station on the deck of the OC3 spar; the platform is a rigid body with six degrees of freedom, pulled by the tether and moved by the sea, and it carries the ground station under the kite |
| **Sea and mooring** | HydroDyn and SeaState for the water's forces, MoorDyn for the lines (the OpenFAST 5.0.0 libraries, called every 10 ms); still water, regular waves or JONSWAP seas |
| **Farms** | Two spars side by side or three in a row, 400 m apart, on shared lines with a clump weight in the middle; every kite with its own controller in its own process, one mooring system for the farm |
| **Reference base** | The same flight with the deck held still, to separate what the platform's motion changes |
| **Kite and power** | Makani's aerodynamic tables or the vortex step method with a free wake and rotor rings; eight rotors, motors and the stacked power system with an energy account per flight mode |
| **Output** | 3-D replay with the moving sea, platforms and lines; plots of the platform's six motions; ParaView, CSV and video exports that carry the platform |

**This version computes the Makani M600 only.** The V3 soft kite and the MegAWES rigid kite come with the next
version.

**Get it.** Download `OpenFAWE-Studio-2.0.0-rc3-win64.zip` from
[Releases](https://github.com/robytian/OpenFAWE/releases) and compare its SHA-256 with the release page. Unzip it into a
short folder whose path holds only English letters, digits and spaces, such as `C:\OpenFAWE` (the hydrodynamic
libraries cannot open other paths), and start `OpenFAWE Studio.exe`; the program is not code-signed, so answer Windows
with "More info" and "Run anyway". **Open run** → `floating-spar-10ms\run` or `array-l3-jonswap\run` → **Play replay**;
or pick **Floating whole flight** or **Array whole flight** as the motion and press **Run**.
`start /wait "" "OpenFAWE Studio.exe" --self-test` checks an installation.

The [user guide](docs/user-guide.md) ([中文](docs/user-guide.zh.md)) is organised by module: the program and its
windows first, then the kite, rotors and power, tether, ground station and controller, platform and sea, mooring and
farms, and how each of them was checked.

## Farms on shared moorings

<p align="center">
  <a href="docs/media/openfawe-v2-farm-flight.mp4"><img src="docs/media/openfawe-v2-farm-flight.gif" alt="Two OC3 spars 400 m apart in still water, joined by a shared mooring line with a clump weight, each M600 flying its crosswind loops on its own tether while the platforms move; the coloured lines trace the last ten seconds of each kite" width="100%"></a>
</p>

Two spars 400 m apart, joined by one shared line with a clump weight at its middle and held by their own anchor lines,
each carrying an M600 that flies its own whole flight. The animation plays 42 s of the vortex-method array flight six
times faster than real time, as both kites fly their last crosswind loops; the coloured lines trace where each kite
was in the ten seconds before. Kite poses, tethers and platform poses are the run's records; the lines are drawn as
static catenaries through the recorded platform poses.

## Example flights

The program comes with 17 examples; each flight opens as a run of your own.

| Example | What it is |
|---|---|
| `floating-spar-8ms` … `floating-spar-14ms` | whole flights on the OC3 spar in Makani's JONSWAP sea (significant height 1.5 m, peak period 6.5 s), winds from 8 to 14 m/s in steps of 2 m/s |
| `floating-fixed-deck-8ms` … `floating-fixed-deck-14ms` | the same four flights with the deck held still |
| `array-l3-still`, `array-l3-jonswap` | three spars in a row on shared lines, in still water and in Makani's sea; every kite's whole flight |
| `e4-tables-10ms` | the land flight of 1.0 on Makani's tables, with the power system |
| `bprime6-vortex-10ms`, `vortex-8ms`, `vortex-12ms`, `vortex-shear-10ms`, `f3-vortex-turbulent` | land flights on the vortex method and its free wake, in steady, sheared or IEC turbulent wind |
| `cycle-power-curve` | the break-even crosswind time of a whole land flight, 6–14 m/s (CSV) |

The floating and array examples were flown on Makani's aerodynamic tables; their replays draw a level sea, because
the table flights stored no wave field.

## How it was checked

Each module was first compared with its own reference, then coupled to the others and checked again, always against a
bound fixed before the run. The [validation chapter](docs/user-guide.md#validation) lists every check. In short:

- **Platform and sea.** In JONSWAP seas of 1.5 m and 6 m the six platform motions stay within 1.5 % of OpenFAST's own
  standard deviations and the fairlead tensions within 0.04 % of its largest tension.
- **Shared lines.** Against FAST.Farm 5.0, two floating platforms on a shared line with a clump agree within 1.5 % in
  motion and 0.35 % in line tension; replaying FAST.Farm's platform motions gives all eleven line tensions within
  0.114 %.
- **Coupling in flight.** Feeding the platform motion of a coupled flight to OpenFAST's HydroDyn and MoorDyn drivers
  gives back the water and mooring forces that the flight used, within 0.4 % and 1.7 % over the crosswind phase.
- **Windows against Linux.** A whole floating flight from the Windows program keeps the Linux flight's sequence of
  flight modes, every mode's length within 1 %, the ground energy within 1e-6 and the largest platform offset within
  1 cm.
- **The land modules** (1.0): aerodynamics against wind-tunnel, RANS and open-source vortex-step results, the free
  wake's convergence, Makani's controller rebuilt from source, the tether and ground station against Makani's own C++,
  and the closed energy account of the whole flight.

## Papers and their data

| Folder | Paper |
|---|---|
| [`paper/paper3`](paper/paper3) | *OpenFAWE: An open framework for coupled floating airborne wind energy kite dynamics—Part II: Floating kites and arrays*, submitted to Energy: figure data, figure scripts and the three videos |
| [`paper/paper2`](paper/paper2) | *Launch and landing energy of an onboard-generation airborne wind energy kite from single flights to annual operation*, manuscript: figure data, table data, the scripts of the annual analysis and of the figures, and two videos |
| [`paper/arxiv1-slow-surge`](paper/arxiv1-slow-surge) | Y. Tian, *Slow platform surge modulates the crosswind power of a floating airborne wind energy kite*, arXiv preprint (2026): flight records and figure scripts |
| [`paper/arxiv2-recovery`](paper/arxiv2-recovery) | Y. Tian, *Recovery dynamics and loads of a floating airborne wind energy kite in extreme wind and sea states*, arXiv preprint (2026): flight records, figure and table scripts |
| [`paper/paper1`](paper/paper1) | Y. Tian, S. Wang, *Free-vortex-wake dynamics of airborne wind energy kites in crosswind flight*, submitted to Physics of Fluids, [arXiv:2610.37313](https://doi.org/10.48550/arXiv.2610.37313): code and data |

## The land system (OpenFAWE Studio 1.0)

<p align="center">
  <a href="docs/media/openfawe-v1-whole-flight-12ms.mp4">
    <img src="docs/media/openfawe-v1-crosswind-12ms.gif" alt="The Makani M600 on land in crosswind loops at 12 m/s with the free vortex wake of its wing and rotors; click for the whole flight from the perch and back" width="80%">
  </a>
</p>

Version 1.0 flies the M600 from the GS02 ground station on land: perch, hover, payout, transition, crosswind loops,
transition out, reel-in and landing, with the winch, the lumped-mass tether, the eight rotors and the power system.
The animation is 48 s of crosswind flight at 12 m/s with the computed wake; click it for the whole flight. Everything
of 1.0 is still in 2.0, and the six land examples ship with it.

**Speed of the wake sums.** The induced velocity of the free wake on 20 570 targets, from the source code on a rented
Linux server (NVIDIA RTX 4090 D, 22 CPU threads), median of five calls:

| Wake | CPU, 1 thread | CPU, 22 threads | GPU, double | GPU, mixed |
|---|---|---|---|---|
| 468 rows, 102 k segments | 2.07 s | 0.16 s | 0.14 s | 0.07 s |
| 936 rows, 205 k segments | 2.26 s | 0.20 s | 0.19 s | 0.13 s |
| 1 872 rows, 410 k segments | 2.59 s | 0.27 s | 0.30 s | 0.39 s |
| 3 744 rows, 820 k segments | 3.43 s | 0.52 s | 0.53 s | 0.52 s |

The exact direct sum takes 6.6–50 s on the same 22 threads. Every mode agrees with the CPU tree code: the GPU in double
precision to within 2e-15 m/s, in mixed precision within a tenth of the tree code's own error.

## Source code: quick start

Python 3.12 or newer.

```bash
git clone https://github.com/robytian/OpenFAWE.git && cd OpenFAWE
python -m venv .venv
.venv/bin/pip install -e ".[fast,paper,test]"          # Windows: .venv\Scripts\pip
.venv/bin/python -m unittest discover -s tests -t .
```

In release 1.0.0, 2 of the 831 tests failed and were published as they are: the variable-length tether at full
length against the fixed-length one (`tests/test_variable_line.py`) and the kite at rest on the perch
(`tests/test_perch.py`); both come from methods taken over from Makani unchanged, and the
[limitations](docs/user-guide.md#17-scope-and-limitations) give the causes. The test run of the 2.0 pre-release on a clean copy of this
repository is one of the checks still open; its floating modules call the OpenFAST 5.0.0 libraries (HydroDyn,
SeaState, MoorDyn).

One M600 on its crosswind loop at 9 m/s with its tether, a few steps on the CPU tree code:

```bash
.venv/bin/python paper/paper1/crosswind/c3_pair.py local/runs/demo --single --laps 1 --steps 50
```

## Repository layout

| Folder | Content |
|---|---|
| [`src/openfawe`](src/openfawe) | `aero` (wing methods, wakes, Biot–Savart backends), `rotor`, `flight` (with the interface to Makani's flight controller), `tether`, `ground` (ground station, perch, deck seat, winds, the whole flight), `power`, `floating` (platform, HydroDyn and SeaState interface, MoorDyn and the farm's shared lines), `structure`, archives and rendering |
| [`apps/studio`](apps/studio) | OpenFAWE Studio: the program, its packaging scripts and its tests |
| [`cases`](cases) | Kite, rotor, tether, ground-station and offshore site models |
| [`tests`](tests) | Unit and regression tests |
| [`paper`](paper) | Code and data of the papers: `paper1` (Physics of Fluids), `paper2` (launch and landing energy, manuscript), `paper3` (Energy), and the two arXiv preprints `arxiv1-slow-surge` and `arxiv2-recovery` |
| [`docs`](docs) | The user guide, the documentation site, design documents and the media of this page. Its `tasks` subfolder holds scripts the program loads at run time (the whole flight on the vortex method, the floating and array drivers, the energy account); the folder names there carry the numbers of development records that are not published |
| [`third_party`](third_party) | Licences and attributions of ported and transcribed sources; Makani's flight controller (land and offshore parameters); the OpenFAST licence, Python interface and OC3 inputs |

## Cite

```bibtex
@misc{Tian2026OpenFAWE,
  author        = {Tian, Yinong and Wang, Shan},
  title         = {Free-vortex-wake dynamics of airborne wind energy kites in crosswind flight},
  year          = {2026},
  eprint        = {2610.37313},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2610.37313}
}
```

The software itself is described in [`CITATION.cff`](CITATION.cff) (GitHub: *Cite this repository*).

## Status

OpenFAWE is simulation software for floating airborne wind energy systems. The repository holds the source of what
OpenFAWE Studio runs, published as it is, with the internal labels of its development records still in the comments:
the aerodynamic module of paper 1 (release 0.2.0), the land whole flight (1.0.0) and the floating platform, mooring
and farms (2.0 pre-release). Results are research output and are not validated for design use.

## Data use

The example flights distributed with OpenFAWE Studio and their results, the videos and pictures made from them, and
the data and videos in `paper/paper2/` and `paper/paper3/` belong to the papers above. Until they are published they may be
used to check an installation, to learn the program and to compare with your own simulations, citing this repository;
they may not be republished or used as the data of a publication or a thesis without the author's written
permission. The same holds for the data of the two arXiv preprints (`paper/arxiv1-slow-surge/data/`,
`paper/arxiv2-recovery/data/`). Contact: yinong.tian@tecnico.ulisboa.pt. The terms in full are in [DATA-USE.md](DATA-USE.md).

## Licence

Source code, models and scripts: Copyright (c) 2026 Yinong Tian, Apache License 2.0; see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Ported and transcribed parts keep their licences: the Vortex-Step-Method (MIT), OpenFAST/OLAF and
OpenFAST's HydroDyn, SeaState and MoorDyn (Apache-2.0), MoorDyn-C (BSD) and Makani's M600 models and controller
(Apache-2.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`third_party/`](third_party). The Windows
programs under Releases are free for non-commercial use, see [LICENSE-BINARIES.md](LICENSE-BINARIES.md). The example
flights, their results and the media made from them are under the [data-use terms](DATA-USE.md), not under
Apache-2.0.

Questions and bug reports: please open an issue.

## 中文说明

OpenFAWE 是漂浮式空中风能系统仿真模拟软件。2.0 预发布版的 Windows 程序 OpenFAWE Studio
把 Makani M600 的地面站放到系泊的 OC3 单柱浮式平台上：风筝在 Makani 自己的飞行控制器下从栖架起飞、转入横风圈发电、
再落回栖架，平台在海浪里随之运动；水动力与系泊用 OpenFAST 5.0.0 的 HydroDyn、SeaState 与 MoorDyn。两台或三台浮式
平台可以共用系泊缆组成阵列，每台风筝各自完成整次飞行。气动可选 Makani 的气动表或带自由尾迹的涡步法，旋翼、电机与
电力系统一起算。这一版只能计算 M600，V3 软翼与 MegAWES 刚性翼在下一版加入。

下载 Releases 里的 `OpenFAWE-Studio-2.0.0-rc3-win64.zip`，解压到只含英文字母、数字与空格的短路径（如 `C:\OpenFAWE`），
运行 `OpenFAWE Studio.exe`。帮助文档按模块编写，见[中文帮助文档](docs/user-guide.zh.md)。`paper/` 文件夹里是三篇论文的代码与数据：
`paper1`（投 Physics of Fluids）、`paper2`（起降能耗与全年运行，稿件）与 `paper3`（投 Energy），以及两篇 arXiv 预印本的数据与
作图脚本：`arxiv1-slow-surge`（平台慢纵荡对交叉风功率的影响）与 `arxiv2-recovery`（极端风浪下的回收）。计算结果为研究结果，不能用于设计。

**数据使用**：随 OpenFAWE Studio 发布的示例飞行及其结果、用它们做的视频与图，以及 `paper/paper2/`、`paper/paper3/` 中的数据与视频，
属于上面两篇论文。在论文发表之前，可用于检查安装、学习本程序以及与您自己的仿真结果对比，并请引用本仓库；未经作者
书面许可，不得重新发布，也不得作为论文或学位论文的数据使用。联系：yinong.tian@tecnico.ulisboa.pt。条款全文见
[DATA-USE.md](DATA-USE.md)。两篇 arXiv 预印本的数据（`paper/arxiv1-slow-surge/data/`、`paper/arxiv2-recovery/data/`）适用同样的条款。
