<div align="center">

# Festival AI-RAN Energy Twin

### Can a radio network see the crowd coming? Predictive small-cell sleep control in a ray-traced digital twin of downtown Austin during a synthetic festival week

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Sionna RT](https://img.shields.io/badge/NVIDIA%20Sionna%20RT-2.2.1-76B900?logo=nvidia&logoColor=white)](https://nvlabs.github.io/sionna/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1-0081A5)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-6E4C9F)](https://stable-baselines3.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Simulation only](https://img.shields.io/badge/data-simulation%20only-lightgrey)](#scope-and-limitations)

<img src="docs/preview.gif" width="720" alt="Animated preview: photoreal downtown Austin at night, small cells glowing on or asleep as the festival crowd moves">

<sub>Preview of the 45 s explainer video. <a href="docs/p2_festival_ai_ran.mp4">Watch the full video (MP4)</a>.</sub>

<img src="09_figures/map_0800_2330.png" width="760" alt="Map of the downtown Austin twin: macro sites and small cells, on or asleep, at 08:00 and 23:30 on a held-out festival day">

</div>

---

## Overview

A festival turns a quiet downtown into a crowd of thousands within minutes, then empties it again. Small cells
that carry the peak sit nearly idle for most of the day, but a cell in **deep sleep needs about 10 minutes to
wake up**, too slow to react to a show letting out. This project asks whether a controller that **forecasts the
crowd** can sleep those cells most of the day and still have them awake when the surge arrives.

The pipeline:

1. **Digital twin** of about 1 km² of downtown Austin (Convention Center, East 6th, Rainey St, Congress Ave,
   2nd Street). 311 buildings from City of Austin footprints and OpenStreetMap.
2. **Network:** 5 rooftop macro sites (15 sectors, 46 dBm, 4×8 arrays, 5 selectable tilts) and 14 street-level
   small cells (33 dBm) at the event hot spots. All share one 100 MHz carrier at 3.6 GHz.
3. **Ray tracing (NVIDIA Sionna RT):** path-gain tables for every cell, every macro tilt and every 5 m street
   point (11,696 points).
4. **Synthetic crowds:** 36 festival-style days, 06:00–03:00 in 5-minute steps, with published event schedules,
   show-end exoduses, unannounced pop-up shows and live-video uploaders.
5. **Fast surrogate environment:** association with cell offsets, load-weighted interference, truncated-Shannon
   rates, QoS admission, and an energy model with light and deep sleep. Wrapped as a Gymnasium environment.
6. **Controllers:** always on, load threshold, event schedule, **predictive AI** (a gradient-boosted crowd
   forecast plus a network search), **PPO reinforcement learning**, and a non-causal oracle bound.
7. **Evaluation** on days never used for training, plus stress tests.

> **Simulation only.** All crowds and traffic are **synthetic**. No operator data or event data was used, and no
> real operator or live network is represented. Channels are ray-traced from open building data, without drive
> tests. "SXSW-style" describes the shape of the synthetic schedule, nothing more.

## Key results

Six held-out festival days, mean per day, compared with keeping every cell on the same day:

<table>
<tr>
<td align="center"><b>48 %</b><br><sub>small-cell energy saved<br>by the predictive AI (14.6 kWh/day)</sub></td>
<td align="center"><b>1.21 %</b><br><sub>user-steps below QoS<br>vs 1.42 % always on, 2.28 % threshold rule</sub></td>
<td align="center"><b>−28 %</b><br><sub>users below QoS in the show-end surge<br>vs the reactive threshold rule</sub></td>
<td align="center"><b>3.8 %</b><br><sub>of total RAN energy<br>(macros dominate and stay on)</sub></td>
</tr>
</table>

| Controller (6 test days) | Small-cell energy saved | Total RAN saved | Users below QoS | Show-end surge¹ | Sleep/wake switches per day |
|---|---:|---:|---:|---:|---:|
| Always on | 0 % | 0 % | 1.42 % | 3.25 % | 0 |
| Load threshold (reactive) | 68.4 % | 4.9 % | 2.28 % | 3.80 % | 38 |
| Event schedule | 42.9 % | 3.4 % | 1.86 % | 3.70 % | 42 |
| **Predictive AI** | **48.4 %** | **3.8 %** | **1.21 %** | **2.75 %** | 202 |
| Predictive AI, no coverage guard² | 59.4 % | 4.7 % | 1.38 % | 3.10 % | 268 |
| PPO (reinforcement learning)³ | 28.5 % | 2.4 % | 1.00 % | 2.49 % | 909 |
| Oracle (knows the current crowd, wakes instantly) | 68.0 % | 5.2 % | 1.34 % | 2.96 % | 623 |

<sub>¹ From 10 min before to 40 min after the East 6th headliner's scheduled end. ² Ablation, explained under
<a href="#what-the-ai-does">What the AI does</a>. ³ PPO also steers macro tilt; the other controllers keep the
default 6° tilt.</sub>

<p align="center"><img src="09_figures/tradeoff.png" width="640" alt="Energy saved versus users below QoS for every controller"></p>

**How to read this:**

- **The threshold rule saves the most energy but loses the most users.** Its cells are asleep when the crowd
  arrives, and deep sleep takes 10 minutes to undo.
- **The predictive AI sits on the good side of the trade-off.** It saves about half of the small-cell energy
  and has slightly fewer users below QoS than leaving everything on.
- **The oracle shows the ceiling.** With perfect knowledge of the current crowd, about 68 % of small-cell
  energy can be saved at roughly always-on quality.
- **PPO is the most conservative.** It has the fewest users below QoS but saves the least energy and switches
  cells constantly (about 3.6 times per 5-minute step). In this project, the hand-built forecast-plus-search
  controller beats 600,000 steps of RL on energy.
- **Fewer active cells can mean better service here.** All cells share one carrier, so each active small cell
  adds interference to its neighbours. Sleeping the right cells raises SINR for the rest. This depends on the
  model (co-channel deployment, load-weighted interference) and would be smaller with a dedicated small-cell
  carrier.

### Stress tests (days never used for training)

| Scenario | Always on: below QoS | Threshold: saved / below QoS | **Predictive AI: saved / below QoS** | PPO: saved / below QoS |
|---|---:|---:|---:|---:|
| Festival test days (6) | 1.42 % | 68.4 % / 2.28 % | **48.4 % / 1.21 %** | 28.5 % / 1.00 % |
| Ordinary weekday, no events (2) | 0.18 % | 85.7 % / 2.63 % | **51.9 % / 0.56 %** | 25.4 % / 0.29 % |
| Unannounced pop-up show (2) | 2.33 % | 68.9 % / 3.11 % | **49.3 % / 1.84 %** | 28.7 % / 1.50 % |
| Crowds 1.5× training (2) | 4.74 % | 51.7 % / 5.34 % | **50.8 % / 3.09 %** | 29.9 % / 2.81 % |
| Convention Center macro site down (6) | 1.63 % | 62.4 % / 5.85 % | **35.4 % / 1.38 %** | 28.4 % / 1.38 % |

<p align="center"><img src="09_figures/scenarios.png" width="820" alt="Energy saved and change in users below QoS per scenario and controller"></p>

Where the AI falls short (reported, not hidden):

- **On an ordinary weekday the AI is worse than always on** (0.56 % vs 0.18 % below QoS). With few users, people
  appear unannounced in spots only a sleeping small cell can reach. The oracle reaches 0.18 %, so better
  prediction could still close the gap.
- **The crowd forecaster is worse than "same as now" on weekdays** (MAE 5.1 vs 4.0 users per zone). It was
  trained only on festival days.
- **The threshold and schedule rules save more energy on weekdays** (86 % and 81 %), but at 10–15 times the QoS
  loss.
- **The single-environment speed is about 600 steps/s on a laptop CPU,** below the 1,000 steps/s target.

## What the AI does

<p align="center"><img src="09_figures/day_timeline.png" width="720" alt="Users, small cells on and users below QoS over a held-out festival day"></p>

Every 5 minutes, the **predictive AI**:

1. **Forecasts** each zone's active users 15 minutes ahead. The forecaster is a gradient-boosted tree model
   (scikit-learn) using recent counts, time of day and the *published* event schedule. Pop-up shows are not in
   the schedule, so it only sees them through the counts.
   - On held-out festival days its MAE is 12.4 users per zone, against 23.7 for persistence; in the busiest
     quarter of steps, 20.7 against 39.5.
2. **Projects** the last measured crowd forward with the forecast, and **searches** for the smallest set of active
   small cells that keeps users below QoS within 0.3 % of the all-on case, both now and in 10 minutes.
3. **Wakes early.** A cell needed in 10 minutes starts waking now. A cell sleeps only after 15 minutes unused.
   It takes light sleep if an event in its zone starts or ends within 30 minutes, otherwise deep sleep.
4. **Applies a coverage guard.** Seven small cells are the only usable coverage for some street segments. They
   may use light sleep (wakes within one step) but never deep sleep. Without the guard the AI saves 11 points
   more energy but loses more users, mostly on quiet days (0.95 % vs 0.56 % on weekdays).

<p align="center"><img src="09_figures/surge_zoom.png" width="620" alt="Small cells on and users below QoS around the show-end surge, threshold rule vs predictive AI"></p>

The **PPO agent** (Stable-Baselines3, 600,000 steps, 8 parallel environments, 70 min on CPU) sees the time of
day, the zone counts, the forecasts and the schedule. It also sees each cell's state, load, users and failures,
and each macro sector's tilt and load.

- **Actions:** per small cell, on, light sleep or deep sleep; per macro sector, a tilt.
- **Reward:** −energy − 40 × (share of users below QoS) − 0.002 × switches.
- **Training data:** random training days, with each zone's crowd randomly scaled by 0.85–1.25×.

## Validation of the surrogate

The controllers run in a fast surrogate, not in the ray tracer. `08_validation/validate_surrogate.py` compares
the surrogate's 5 m path-gain tables, lone-user SINR and serving cell against Sionna RT's PathSolver (exact paths
to point receivers) at 400 random street points.

| Check (400 street points, all cells on) | Result |
|---|---|
| Path gain, table vs PathSolver (1,121 cell–point pairs within 30 dB of the best cell) | median bias +0.1 dB, MAE 6.5 dB, 90th percentile 17.4 dB |
| Lone-user SINR | median bias +0.9 dB, MAE 5.7 dB, 90th percentile 13.3 dB |
| Same serving cell | 82 % of points |
| Same coverage decision (SINR ≥ −6 dB) | 99.75 % of points |

<p align="center"><img src="08_validation/validation.png" width="720" alt="Radio-map table vs PathSolver path gain and SINR"></p>

The tables are unbiased but noisy point by point. A 5 m radio-map cell averages over positions that an exact
point does not, and the radio map is a Monte Carlo estimate. Coverage decisions agree almost everywhere. The
serving cell differs at 18 % of points, mostly where two cells are within a few dB of each other. **Controller
rankings are therefore more trustworthy than the absolute percentages.**

**AODT:** the project brief targets NVIDIA Aerial Omniverse Digital Twin. AODT 1.6 needs Ubuntu 24.04 and a
data-centre or workstation GPU (L40/L40S class or RTX 6000 Ada/Blackwell), so it cannot run on the laptop used
here. Everything therefore runs on Sionna RT, the brief's documented fallback. No AODT results are claimed. A
replay of key moments in AODT on a cloud GPU is the planned next validation.

## Reproduce

```bash
git clone https://github.com/fidel-makatia/festival-ai-ran-energy-twin.git
cd festival-ai-ran-energy-twin
pip install -r requirements.txt        # install the CUDA build of PyTorch / Mitsuba for GPU ray tracing

python 01_scene/build_scene.py         # OSM + City of Austin footprints -> Sionna scene
python 02_network/layout.py            # macro sites on rooftops, small cells at hot spots
python 03_raytrace/radiomaps.py        # path-gain tables (GPU, a few minutes)
python 04_traffic/crowd.py             # 36 synthetic days
python 07_agents/forecast.py           # crowd forecaster
python 07_agents/train_ppo.py          # PPO (about 70 min on 8 CPU workers)
python 07_agents/evaluate.py           # all controllers, all scenarios
python 08_validation/validate_surrogate.py
python 09_figures/make_figures.py
```

All parameters are in [`config.yaml`](config.yaml). Seed 12. The days are split 24 train / 6 test, plus
2 weekday, 2 surprise and 2 big days, and test days are never seen in training. Software versions are in
[`versions.json`](versions.json): Python 3.12, Sionna RT 2.2.1, PyTorch 2.6, Stable-Baselines3 2.6, on an RTX
4070 Laptop GPU.

## Assumptions

| Item | Value | Source / note |
|---|---|---|
| Carrier | 3.6 GHz, 100 MHz TDD (70 % DL), NF 7 dB | Typical n78 mid-band |
| QoS target | DL ≥ 5 Mbps per active user; UL ≥ 2 Mbps for live-video uploaders; SINR ≥ −6 dB | Brief |
| Traffic | Sessions transfer 10 % (DL) / 30 % (UL) of the time; 8–12 % of people active | Assumed |
| Link | Truncated Shannon, α = 0.6, max 5.5 b/s/Hz | 3GPP TR 36.942 A.1 style (no MATLAB link tables) |
| Power model | Small cell: active 0.45 + 0.55 × load; light sleep 0.25; deep sleep 0.05 with a 10 min wake-up. Macro sector = 8× a small cell, always on | **Structure** from 3GPP TR 38.864; the **values are this project's assumptions**, not the TR tables |
| Absolute scale | Small cell 200 W at full load | Assumed, used only for kWh figures |

**Explainer video (Blender 5.2 + ffmpeg).** It reuses the photoreal Austin scene from the companion project
[fr3-antenna-to-city-beam-ai](https://github.com/fidel-makatia/fr3-antenna-to-city-beam-ai), which is expected
next to this repo:

```powershell
python 10_video/prep_video_data.py   # replays the predictive AI on a held-out day, crowd-density frames
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P 10_video/make_clip_real.py -- --pct 67 --samples 20 --fstep 2
python 10_video/composite.py         # captions + encode
```

## Scope and limitations

- **The surrogate is analytic:**
  - interference is weighted by cell load and iterated twice;
  - admission is best-first per cell;
  - there are no proportional-fair scheduler dynamics, HARQ or mobility handovers inside a 5-minute step.
- **The interference benefit of sleeping cells depends on the co-channel deployment** assumed here.
- **The energy model is relative.** kWh figures depend on the assumed 200 W scale.
- **Coverage is static.** Path gains come from the ray tracer and do not change with the crowd (no body
  blockage or vehicles).
- **The ACL-at-Zilker-Park scenario in the brief was not run.** Zilker Park is outside the ray-traced 1 km area.
  Generalisation is tested on ordinary weekdays, unannounced shows, 1.5× crowds and a site outage instead.
- **No action masking in PPO.** Invalid transitions (for example, asking a waking cell to wake) are no-ops in the
  environment.

## Structure

```
01_scene/        OSM + City of Austin buildings -> Sionna RT scene
02_network/      macro sites (rooftops) and small cells (hot spots)
03_raytrace/     Sionna RT path-gain tables: cells x tilts x 5 m grid
04_traffic/      synthetic festival / weekday / surprise / big days
06_env/          fast surrogate physics + Gymnasium environment
07_agents/       forecaster, controllers, PPO training, evaluation
08_validation/   surrogate vs Sionna RT PathSolver
09_figures/      figures (PNG + SVG)
common/          config, plot style, versions
config.yaml      every parameter
```

## Data sources and licences

- **Buildings:** City of Austin building footprints (2013, open data) and © OpenStreetMap contributors (ODbL).
- **Streets:** © OpenStreetMap contributors (ODbL).
- **Crowds, schedules and traffic:** synthetic, generated by `04_traffic/crowd.py`.
- **Video only:** USDA NAIP aerial imagery via the USGS National Map (public domain).
- **Code:** MIT licence.
