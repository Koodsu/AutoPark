# ParkPilot

A 2D simulated autonomous parking stack, built to show measurable engineering responses
to the most common owner complaints about consumer "self-driving" parking features:
indecisive shuffling, crawling, crooked parking, bad spot choice, parking in restricted
places, close-range blindness, phantom braking and more. It is a research simulator, not a
product, and has no affiliation with any manufacturer.

- **Backend** (Python 3.12, numpy, pydantic, FastAPI): simulated camera-only perception
  with an occupancy grid that remembers, lined and line-less spot detection with legality
  rules, destination-aware explainable ranking, Hybrid A* with Reeds-Shepp, final-pose
  refinement, a safety supervisor, and a decision state machine with commitment and a
  fallback ladder.
- **Frontend** (TypeScript, React, Canvas 2D): live HMI with the chosen spot, ranked
  alternatives and reasons, the planned path, the current state and why, clearance
  gauges, click-to-override, pause/abort/speed and a baseline toggle.

Motivation and the complaint-to-capability map: [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md).

![Garage with pillars](docs/img/garage_pillars.png)

## Before / after

`make bench` runs all 20 scenarios x 5 seeds for ParkPilot and a deliberately naive
baseline (first visible spot, no legality checks, no gear-change penalty, timed
re-planning, memoryless single-frame perception, no persistence filter, constant crawl,
line-centred nose-in, no fallback, and on cold start: no parked map, UNKNOWN = free) on
two camera rigs: HW4 without a bumper camera and HW4 with one. Full report, with
per-rig and per-scenario tables and a before/after table against the previous camera
model: [docs/BENCHMARK.md](docs/BENCHMARK.md).

Parking scenarios (16), HW4 rig:

| Metric | Baseline, no bumper cam | ParkPilot, no bumper cam | Baseline, bumper cam | ParkPilot, bumper cam |
|---|---:|---:|---:|---:|
| Park success rate (excl. expected handbacks) | 28% | 97% | 23% | 99% |
| Collisions (total) | 5 | 0 | 10 | 0 |
| Curb contacts (total) | 2 | 0 | 0 | 0 |
| Legality violations (total) | 5 | 0 | 4 | 0 |
| Missed hazards (total) | 0 | 0 | 0 | 0 |
| False stops (total) | 949 | 135 | 1138 | 103 |
| Gear changes per park | 8.2 | 2.5 | 9.5 | 2.7 |
| Re-plans per park | 18.0 | 0.5 | 19.8 | 0.5 |
| Time to park (s) | 56.1 | 48.9 | 56.7 | 49.1 |
| Mean speed (m/s) | 0.63 | 1.15 | 0.62 | 1.14 |
| Peak jerk excl. emergency stops (m/s^3) | 5.6 | 2.7 | 4.4 | 2.4 |
| Final lateral error (m) | 0.14 | 0.04 | 0.10 | 0.04 |
| Final heading error (deg) | 2.8 | 0.5 | 3.1 | 0.4 |
| Walking distance (m) | 18.0 | 12.7 | 12.9 | 12.7 |
| Selection matches oracle | 28% | 100% | 47% | 100% |
| Abort/handback with reason | 0% | 100% | 0% | 100% |

Across 220 ParkPilot runs (both rigs, cold start and sentry runs included): 0
collisions, 0 curb contacts, 0 legality violations, 0 missed hazards, 0 departure
contacts. Every run that did not park handed back with a reason. With the previous,
more forgiving camera model ParkPilot parked 100% (46.8 s, 35 false stops over 80 runs)
and the baseline 64%; the HW4 blind bands cost ParkPilot about 2 s per park and some
garage_pillars runs (see below), and cost the baseline far more.

![The baseline in dance_spot_opens: memoryless perception, it stops for every flicker](docs/img/baseline_memoryless.png)

## HW4 realism & cold start

The camera model follows the HW4 layout researched in
[docs/HW4_CONSTRAINTS.md](docs/HW4_CONSTRAINTS.md): ground visibility is geometric
(each camera's mounting height and lowest viewing angle decide how close to the car a
point of a given height can be seen), which leaves a band in front of the bumper and
beside the front fenders where low objects are invisible. Two rig presets exist:
`hw4_no_bumper` (default) and `hw4_bumper` (adds a bumper camera that sees the ground
about 0.1 m ahead). The rig is selectable in the HMI and in `parkpilot bench --rigs`.

The hard case is **cold start**: the car wakes up parked, and whatever was put in the
blind band while it slept is invisible. Four `wake_*` scenarios cover it (a 0.3 m post
in front, a bollard by the fender, a cone that appeared while parked, and a lost parked
map). ParkPilot runs a depart mission (WAKE -> VERIFY -> REVEAL -> DEPART):

- **Parked map.** The occupancy grid and the swept path are saved at park time and
  restored on wake; occupied cells are kept, free-space confidence decays with a 3 h
  half-life (the area could have changed), and the swept path stays free longest.
- **UNKNOWN is not free.** Near-field cells that nothing vouches for are UNKNOWN and are
  treated as occupied by the body (not the mirrors) in the collision checker.
- **Reveal maneuvers.** If the intended way out crosses UNKNOWN cells and no comparable
  path avoids them, the car picks a short, guard-free creep (straight or full lock,
  either gear) that maximizes the unverified cells its cameras would see, minus a
  length cost, and repeats up to four times. The purpose is shown in the banner and the
  decision log.
- **Handback** with the specific region ("check for low objects ...") when nothing
  verifies the way out. Sentry mode (optional) invalidates cells where something moved
  near the car while it was parked; with it off, `wake_object_appeared` is still safe.

Cold start, 5 seeds per row (departure contacts / departed):

| Scenario | Baseline, no bumper cam | ParkPilot, no bumper cam | Baseline, bumper cam | ParkPilot, bumper cam |
|---|---:|---:|---:|---:|
| `wake_pillar_front` | 5 / 0% | 0 / 100% | 0 / 100% | 0 / 100% |
| `wake_low_post_side` | 5 / 0% | 0 / 100% | 4 / 20% | 0 / 100% |
| `wake_object_appeared` | 5 / 100% | 0 / 100% | 5 / 100% | 0 / 100% |
| `wake_memory_lost` | 10 / 0% | 0 / 100% | 0 / 100% | 0 / 100% |

ParkPilot has 0 hazards missed and 0 unjustified handbacks. Only `wake_memory_lost`
needs reveals (2 reveals, 9.3 s and 2.05 m of verification without a bumper camera);
elsewhere the parked map already knows the object and the guarded path goes around it.
The HMI draws UNKNOWN as violet hatching and still-unverified cells on the way out in
magenta, and a Cold start panel shows the rig, the parked-map trust and the reveal.

![Reveal maneuver in wake_memory_lost: reversing to let the cameras see ahead of the bumper](docs/img/cold_start_reveal.png)

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), Node 22 with pnpm, and Chromium for the
end-to-end test.

```bash
make install     # uv sync + pnpm install
make dev         # backend on :8000, Vite on :5173 (proxying /api and /ws)
# open http://localhost:5173, pick a scenario (e.g. garage_pillars, charger_stall,
# unmarked_lot) and press Start
make test        # backend pytest (coverage >= 85%) + frontend vitest
make lint        # ruff, ruff format, mypy --strict, tsc, eslint, prettier
make bench       # full A/B benchmark -> docs/BENCHMARK.md and docs/img/bench_*.png
make e2e         # Playwright: park in charger_stall; leave wake_pillar_front
make schema      # export the protocol JSON Schema and regenerate TS types
```

CLI: `uv run parkpilot list | serve | bench | export-schema` (from `backend/`).

## Controls

| Control | What it does |
|---|---|
| Scenario, ParkPilot/Baseline, seed, Start | start a run of either system on any scenario |
| Click a spot (map or list) | override the choice; the car acknowledges and re-plans, and the choice is remembered for that location |
| Pause / Resume, speed | pause the sim or run it at 0.5x-8x |
| Abort | stop safely and hand back control |
| Ground truth | overlay true obstacles, agents and zones (debug) |
| Preferences | entry direction (auto, nose-in, reverse-in, pull-through), unlocks (placard, charging, expectant, permit), ranking weights |
| Mouse drag / wheel | pan / zoom |

Map legend: green = eligible (with rank), blue = chosen, red X = restricted, amber ? =
not yet verified, grey = occupied, dashed = line-less (inferred) stall; blue/orange path
= forward/reverse; red circles = confirmed moving agents.

![Charger stall](docs/img/charger_stall.png)

## Architecture

Python backend under `backend/parkpilot/` with the dependency direction
`core <- vehicle/world <- perception <- spots/planning <- behavior <- sim <- api`; the
planner and behavior layers only see perception output, never ground truth. The browser
frontend renders frames and sends commands; it has no autonomy logic. The pydantic wire
protocol is exported as JSON Schema and compiled to TypeScript, and CI fails on drift.
Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROTOCOL.md](docs/PROTOCOL.md),
and the ADRs in [docs/adr/](docs/adr/).

![Yielding to a pedestrian](docs/img/dynamic_agents_yield.png)

## Known limitations

- 2D only: no heights beyond a "low object" flag, no ramps, no 3D garage structure.
- Simulated perception: ray-cast depth with noise models, not real images; painted-line
  observations carry their identity (data association is simulated). No real sensor data.
- Kinematic bicycle model, not a dynamic one (no tyre slip, no load transfer).
- Ego localization is assumed perfect.
- Planning latency is not simulated (the sim pauses while Hybrid A* runs).
- Line-less inference only offers gaps between two parked vehicles, not open row ends.
- Pure Python: Hybrid A* runs ~1-2 ms per expansion. In tight aisles it can exhaust its
  budget; it then retries with 3x the budget and a finer steering set before the fallback
  ladder moves on.
- HW4 model: camera poses and fields of view are estimates, not measured calibration.
  The rear fisheye and the bumper camera are assumed to see the ground about 0.1-0.15 m
  from the bumper; with a narrower rear view every reverse out of a spot would be
  unverifiable. Camera degradation (sun glare, dirt/blockage, flicker), a camera health
  monitor, coverage-aware behavior and perception latency are not modelled yet.
- The UNKNOWN guard is used by the depart mission only; parking missions rely on the
  memory grid and the supervisor as before.
- Sentry mode is simplified: it invalidates map cells near tracks of things that moved
  near the parked car; it does not detect objects that were placed without being seen.
- The baseline re-plans on a 2 s timer rather than every perception frame (every frame
  would be slower to benchmark and only worse for the baseline).

## Where ParkPilot still underperforms

- `dynamic_agents`: about 20 s lost yielding per run. The car waits until predicted
  conflicts clear, including for a car that backs out and then drives slowly ahead of it.
  A car-following mode was tried; it cut yield time to ~15 s but made time-to-park worse
  (more gear changes behind a slow car), so it was not kept.
- Raw peak jerk reaches 40 m/s^3 (the emergency brake build-up limit) in scenarios where
  a pedestrian steps out from between parked cars and is confirmed late. Peak jerk
  excluding those genuine emergency stops is ~2-5 m/s^3.
- `garage_pillars` under HW4: 7/10 park; in 3 runs a pillar base seen late blocks the
  last re-plan and the car hands back with a reason (the old camera model parked 5/5).
- More false stops under HW4 (135 and 103 per 80 runs vs 35): the visibility edge of a
  low curb slides with the car and looks like a mover for a few frames.
- Charge port within 0.6 m of the charger (was 0.5 m with the previous camera model).
- Charger alignment depends on mounting: with the port 0.33 m inside the rear bumper and
  no bumper overhang in the 2D model, a pedestal *behind* the stall head cannot get within
  0.5 m. The scenarios use pedestals on the stall line and a wall box on the garage side
  wall, as many installations do.
- REFINE corrections add time and gear changes in tight or noisy (night) spots
  (night_bollards: up to 7 gear changes in one seed).
