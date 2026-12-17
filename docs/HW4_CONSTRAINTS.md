# HW4 (AI4) Sensor Constraints and Gap Analysis

Status: research complete; implementation proposed (see [Plan](#implementation-plan)).
Researched: December 2026.

ParkPilot's camera model was written as a generic "camera-only car": four cameras pointing
front, rear, left and right, the same blind distance all the way round, and one lighting
value for the whole car. Having 360° coverage on paper is not the same as being able to
see what matters during a parking maneuver. This document records what is publicly known
about Tesla's Hardware 4 (AI4) sensor suite, the constraints that follow from it, and how
far ParkPilot models each one.

## 1. What HW4 actually has

| Item | What is known | Confidence |
|---|---|---|
| Camera count | 8 external cameras on HW3 and AI4; AI4 drops HW3's third front unit (one housing is a dummy) | Multiple enthusiast sources [1][2] |
| Camera layout (Model Y manual) | 2 on the windshield above the mirror; 1 in each door (B) pillar; 1 in each front fender (side repeaters, rear-facing); 1 above the rear plate; **1 above the front grille on vehicles that have it** | Tesla owner's manual [3] |
| Resolution | Front: about 2896×1876 (about 5 MP; HW3 was 1280×960). Side and rear: about 1448×938 (about 1.4 MP) | Enthusiast sources [2][4]. The "5 MP" figure applies to the front cameras only |
| Field of view and range | **Not published for AI4.** Tesla's earlier Autopilot page (HW2/HW3) listed max distances: wide forward 60 m, main forward 150 m, narrow forward 250 m, forward-looking side (B-pillar) 80 m, rearward-looking side (repeater) 100 m, rear 50 m | From memory of Tesla's former page, **not re-verified this session**. Treat as configurable defaults |
| Front bumper camera | Cybertruck from launch; Model Y "Juniper" (2025, with a washer); Model S/X 2026 refresh; Model 3 refreshes from late 2025. **Not on** Model 3 Highland 2023–24, pre-2025 Model Y, or pre-2026 S/X (DIY retrofit only) | Multiple reports [5][6][7] |
| Ultrasonic sensors | Removed in 2022–23. Vision-based Park Assist replaced them | [8] |
| Radar | "Phoenix" HD radar returned on HW4 **Model S/X only** (76–77 GHz). Not on Model 3/Y | [9][10] |
| Camera cleaning | Windshield cameras are cleared by the wipers. The Juniper bumper camera has a washer. **B-pillar, repeater and rear cameras have no cleaning** | [5]; owner reports [11] |
| Calibration | Cameras must calibrate before some features work (typically after 32–40 km of driving) | Tesla owner's manual [3] |
| Compute | About 3–5× HW3 compute; must run at low power and low latency. Earlier hardware could not process all 8 feeds at full rate and resolution. No published latency or frame-rate figures | Mixed sources [12] |

## 2. Constraints that matter for parking

**H1. Front near-field blind zone without a bumper camera.** The forward cameras sit
behind the windshield, roughly 1.3 m up and about 2 m behind the front bumper, so the hood
hides the ground for some distance ahead of the bumper. Tesla's own Park Assist manual
warns that "shorter objects that are detected (such as curbs or low barriers) can move
into a blind spot" and that the car "cannot alert you about an object while it is in a
blind spot" [13]. For cars without a bumper camera, this is the main source of front curb
strikes. The Actually Smart Summon crashes NHTSA investigated involved failing to detect
posts and parked vehicles [14].

**H2. Side near-field coverage is indirect.** No camera looks straight down the side of the
car. The B-pillar cameras look forward and outward, and the repeaters look backward. The
ground beside the doors, wheels and front corners is seen obliquely, from above and behind
or in front. Low objects next to the wheels (curbs, wheel stops, a parking block at the
front corner) are the hardest case. This matters for parallel parking and tight stalls.

**H3. Coverage is not uniform.** Side and rear cameras have roughly a quarter of the front
cameras' pixels. Depth from monocular and temporal cues degrades faster with distance on
those cameras, so reversing (the most common parking direction) uses the weaker sensors.

**H4. Individual cameras fail independently.** Tesla lists direct sun, glare, dirt, rain,
fog, snow, condensation and low light as conditions that can make features unavailable
[15]. Owners report B-pillar cameras blinded by low sun or flickering tree shadows, and the
rear camera "almost continuously blocked" in the wet [11]. A real parking run often has one
or two degraded cameras, not a uniformly darker world.

**H5. Degradation must be detected and reported.** NHTSA upgraded its FSD visibility
investigation (about 3.2 million vehicles) to an engineering analysis. Its core finding is
that the system "fails to detect and/or warn the driver appropriately under degraded
visibility conditions such as glare and airborne obscurants" [16][17]. A credible parking
system must know when a camera it is relying on is degraded and act on it.

**H6. Fleet heterogeneity.** The same software runs on cars with and without a bumper
camera, and with and without radar. The planner cannot assume the best sensor set.

**H7. Latency and frame rate.** Perception output arrives some time after the photons do.
At parking speeds this costs centimetres, which matters when the clearance target is
0.3–0.5 m.

**H8. Calibration.** A newly delivered car, or one after a windshield or camera
replacement, has reduced or no perception until calibration completes.

## 3. How ParkPilot models each constraint today

| # | Constraint | Current model | Gap |
|---|---|---|---|
| H1 | Front near-field blind zone | One global `low_blind_range` = 1.4 m around the whole body | ⚠️ Not tied to camera placement. Doesn't differ between front, sides and rear, or with or without a bumper camera |
| H2 | Indirect side coverage | Two cameras on the doors looking straight sideways (90° yaw) | ❌ **Optimistic.** HW4 has no side-looking camera. The model sees the side near-field better than the real car |
| H3 | Non-uniform resolution | Range differs per camera; noise is global | ⚠️ No per-camera noise or resolution |
| H4 | Per-camera degradation | One global `lighting` scalar | ❌ No sun direction, glare, dirt, rain or per-camera blockage |
| H5 | Detect and report degradation | None | ❌ The stack doesn't know which cameras are degraded and can't tell the driver |
| H6 | Fleet variants | One fixed rig | ❌ No bumper-camera or radar variants |
| H7 | Latency | Perception at 10 Hz, zero latency | ❌ Already listed as a known limitation |
| H8 | Calibration | Always calibrated | ❌ (low priority) |
| — | Object permanence for the blind zone | Occupancy grid remembers low objects after they leave view | ✅ Directly addresses H1/H2, once the blind zones are modelled correctly |
| — | Uncertainty-aware margins | Margins widen with the frame's noise sigma | ✅ Mechanism exists; should become per-sector (see plan) |
| — | No ultrasonics | Camera-only model | ✅ |

**Bottom line:** the architecture is right: memory grid, uncertainty-aware margins,
explained decisions. But the sensor model is more generous than HW4, especially at the
sides and per camera. The current benchmark results (0 collisions, 0 curb contacts) were
earned against an easier sensor suite than the real car's.

## 4. Implementation plan

Each item becomes its own commit with tests, keeping every commit green.

1. **`feat(perception)`: HW4 camera rig presets.**
   - Replace the generic rig with the real layout: windshield main and wide, two B-pillar
     cameras (forward-outward), two repeaters (rearward-outward), rear, and an optional
     bumper camera.
   - Each camera gets a mount height and a per-camera resolution class that scales depth
     noise.
   - Presets: `hw4_no_bumper` (Model 3 Highland 2023–24 / pre-2025 Model Y),
     `hw4_bumper` (2025+ Model Y), and `hw4_bumper_radar` (S/X), with radar as an
     informational flag only.
   - Scenarios choose a preset; the default is the harder `hw4_no_bumper`.
2. **`feat(perception)`: geometric ground-visibility blind zones.**
   - Replace the global `low_blind_range` with a per-camera minimum ground distance derived
     from mount height and the hood or body occlusion line.
   - A low object is visible only if some camera sees its ground contact.
   - This yields a realistic blind band in front of the bumper (without the bumper camera)
     and beside the front wheels.
3. **`feat(world,perception)`: per-camera degradation.**
   - Scenario-level sun azimuth and elevation (glare when the sun is within a cone of a
     camera axis).
   - Per-camera blockage: dirt or rain on the rear camera, condensation on a B-pillar, with
     onset and recovery times.
   - Flickering shadows produce intermittent dropouts.
4. **`feat(perception)`: camera health monitor (H5).**
   - Estimate each camera's health from its own output (dropout rate, contrast and
     consistency proxies), never from scenario truth.
   - Publish a per-sector coverage map: which directions around the car are currently
     trustworthy.
5. **`feat(safety,planning)`: coverage-aware behavior.**
   - Margins widen per sector when coverage drops.
   - The planner penalises driving into sectors that are blind *now* and *unremembered*.
   - The final approach creeps slower when the sector toward the goal is blind.
   - If a required sector is lost mid-maneuver, the stack holds position, waits briefly
     for recovery, then hands back with a specific reason ("rear camera obscured"). This is
     the fix for the NHTSA warn-the-driver finding.
6. **`feat(perception)`: latency model (H7).** Configurable perception latency (default
   100 ms) with ego-motion compensation of stale frames. Measure the clearance cost.
7. **`feat(hmi)`: camera status panel.**
   - Per-camera health, a coverage wedge overlay on the canvas, and degradation messages
     in the decision log.
   - Vehicle-variant and sun controls in the scenario panel.
8. **`feat(scenarios)`: new scenarios.**
   - `low_sun_glare`: sun behind the stall while reversing.
   - `dirty_rear_camera`: rain-blocked rear camera, so reverse-in must fall back to nose-in
     or hand back.
   - `front_curb_no_bumper_cam`: a wheel stop and curb in a nose-in stall, without a bumper
     camera.
   - `bpillar_shadow_flicker`
   - `variant_comparison`: the same lot run with each rig preset.
9. **`docs`.** Rerun the full benchmark across all presets, report results per vehicle
   variant, and update the README limitations honestly. Expect some numbers to get worse;
   that's the point.

Explicitly out of scope: real image rendering, learned perception, and actual radar
fusion. Radar is a flag only, since Tesla's radar is on S/X only and its parking role is
unpublished.

## Sources

1. Not a Tesla App, how to check HW3 vs AI4: https://www.notateslaapp.com/news/2173/how-to-check-if-your-tesla-has-hardware-4-ai4-or-hardware-3
2. TSLNA, HW3 vs HW4: https://tslna.com/en/tesla-hw3-vs-hw4-fsd/
3. Tesla Model Y owner's manual, cameras and components: https://www.tesla.com/ownersmanual/modely/en_cl/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html
4. HW4 overview (camera resolutions): https://www.blogordie.com/2023/09/hw4-tesla-new-self-driving-hardware/
5. Model Y Juniper front bumper camera confirmed: https://www.teslaoracle.com/2025/01/26/tesla-model-y-juniper-has-a-front-bumper-camera-for-fsd-and-more-confirmed/
6. Model S/X refresh with new Autopilot camera: https://www.notebookcheck.net/Model-S-refresh-offers-the-longest-ever-range-on-a-Tesla-along-with-new-Autopilot-camera.1036182.0.html
7. Model 3 refresh adds front bumper camera: https://www.notebookcheck.net/Model-3-Refresh-Tesla-adds-front-bumper-camera-restores-turn-signal-stalk-in-Asian-markets.1131080.0.html
8. Vision Park Assist without ultrasonic sensors: https://www.notebookcheck.net/Tesla-Vision-only-Park-Assist-without-ultrasonic-sensors-rolls-out-to-more-cars-but-performance-varies.703262.0.html
9. Model X HW4 radar confirmed: https://insideevs.com/news/671961/tesla-model-x-hardware-4-radar-confirmed/
10. How Tesla's FSD hardware has changed: https://www.notateslaapp.com/news/3521/how-teslas-fsd-hardware-has-changed-over-the-years
11. Owner reports on pillar and rear camera blockage: https://teslamotorsclub.com/tmc/threads/camera-efficiency.208893/
12. HW4 teardown (compute): https://www.notebookcheck.net/Tesla-self-driving-Hardware-4-HW4-teardown-from-upcoming-Model-X-reveals-significant-upgrades-and-consolidated-AMD-CPU-GPU-infotainment-board-no-retrofit-possible-in-current-Tesla-cars.695921.0.html
13. Tesla Model Y owner's manual, Park Assist: https://www.tesla.com/ownersmanual/modely/en_nz/GUID-005E1645-B0F5-49A0-9C59-44828B60D184.html
14. NHTSA PE24033 (Actually Smart Summon): https://static.nhtsa.gov/odi/inv/2024/INOA-PE24033-35917.pdf
15. CleanTechnica, Tesla's camera weather problem: https://cleantechnica.com/2026/03/20/teslas-camera-weather-problem-is-serious
16. Electrek, NHTSA upgrades FSD visibility investigation: https://electrek.co/2026/03/19/nhtsa-upgrades-tesla-fsd-visibility-investigation-3-2-million-vehicles/
17. Jalopnik, low-visibility investigation: https://jalopnik.com/2127568/nhtsa-tesla-fsd-low-visibility-investigation-is-moving-closer-to-a-recall
