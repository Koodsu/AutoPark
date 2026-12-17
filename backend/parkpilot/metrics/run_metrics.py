"""Per-run metrics computed from the run log, ground truth and autonomy telemetry.

Ground truth is used *only* here and in the debug layer. Every number in
``docs/BENCHMARK.md`` comes from these functions; nothing is hard-coded.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from parkpilot.behavior.types import DriveState
from parkpilot.core.config import DirectionPreference, Unlock, UserSettings
from parkpilot.core.geometry import (
    FloatArray,
    Pose,
    polygon_distance,
    polygons_intersect,
    rect_polygon,
)
from parkpilot.core.units import angle_diff
from parkpilot.sim.engine import DT, Simulation
from parkpilot.spots.classify import REQUIRED_UNLOCK
from parkpilot.spots.detect import SpotCandidate
from parkpilot.spots.rank import CostInputs, side_room, spot_cost, wants_reverse_in
from parkpilot.world.model import ObstacleKind, Spot, SpotLayout, SpotType, World

FALSE_STOP_RADIUS = 6.0
"""A stop with no real agent within this distance and no static obstacle close ahead is a
false stop (m)."""
HAZARD_TTC = 0.5
"""Ground-truth time to contact (with the ego's current deceleration) below which a
still-moving ego counts as a missed hazard (s)."""


class RunMetrics(BaseModel):
    scenario: str
    system: str
    seed: int
    rig: str = "hw4_no_bumper"
    sentry: bool = False
    parked: bool
    handback: bool
    abort_with_reason: bool | None
    time_to_park: float | None
    sim_time: float
    gear_changes: int
    replans: int
    spot_switches: int
    mean_speed: float
    peak_jerk: float
    peak_jerk_comfort: float = 0.0
    """Peak jerk excluding confirmed emergency stops (and 0.5 s around them)."""
    final_lateral_error: float | None
    final_heading_error_deg: float | None
    min_side_clearance: float | None
    min_clearance: float
    collisions: int
    curb_contacts: int
    violations: int
    missed_hazards: int
    false_stops: int
    walking_distance: float | None
    oracle_match: bool | None
    port_error: float | None
    curb_distance_error: float | None
    yield_events: int
    time_lost_yielding: float
    preference_honored: bool | None
    parked_spot: str | None
    repeat_match: bool | None = None
    override_honored: bool | None = None
    # Cold start (depart mission); None for parking runs.
    departed: bool | None = None
    time_to_depart: float | None = None
    departure_contacts: int | None = None
    """Contact episodes with anything while leaving the spot. Must be 0."""
    verify_time: float | None = None
    """Time spent waking, verifying and revealing before driving off (s)."""
    verify_distance: float | None = None
    """Distance driven by reveal maneuvers (m)."""
    reveals: int | None = None
    unjustified_handback: bool | None = None
    """Handed back although a collision-free way out existed through ground the car had
    verified (truth occupancy, the car's own UNKNOWN cells blocked)."""
    handback_reason: str | None = None
    wake_hazards_missed: int | None = None
    """Blind-band hazards the car touched or came within 0.3 m of while its grid treated
    them as drivable."""


def gear_changes(speeds: FloatArray, threshold: float = 0.05) -> int:
    last = 0
    changes = 0
    for v in speeds:
        s = 1 if v > threshold else (-1 if v < -threshold else 0)
        if s != 0:
            if last not in (0, s):
                changes += 1
            last = s
    return changes


def _peak_jerk(
    speeds: FloatArray, accels: FloatArray, exclude: NDArray[np.bool_] | None = None
) -> float:
    if len(accels) < 2:
        return 0.0
    moving = (np.abs(speeds[1:]) > 0.1) & (np.abs(speeds[:-1]) > 0.1)
    if exclude is not None:
        moving &= ~exclude[1:]
    jerk = np.abs(np.diff(accels)) / DT
    return float(jerk[moving].max()) if moving.any() else 0.0


def _obstacle_points(world: World, spacing: float = 0.1) -> FloatArray:
    pts = []
    for o in world.obstacles:
        poly = o.polygon
        for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            n = max(1, math.ceil(float(np.hypot(*(b - a))) / spacing))
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            pts.append(a + t * (b - a))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def spot_is_legal(spot: Spot, world: World, settings: UserSettings) -> bool:
    if spot.spot_type is SpotType.MOTORCYCLE:
        return False
    need = REQUIRED_UNLOCK.get(spot.spot_type)
    if need is not None and need not in settings.unlocks:
        return False
    inner = rect_polygon(spot.pose, spot.length - 0.2, spot.width - 0.2)
    return not any(polygons_intersect(inner, z.polygon) for z in world.zones)


def oracle_best_spot(
    sim: Simulation, settings: UserSettings, remembered: list[tuple[float, float]]
) -> str | None:
    """Best spot by the same cost function, evaluated on ground truth."""
    world = sim.world
    cfg = sim.config
    occupied = world.occupied_spot_ids()
    # Availability is judged when the system first committed to a spot (or at the start):
    # a stall vacated by a car before that moment is a fair choice.
    commit_t = next(
        (tr.t for tr in sim.autonomy.telemetry.transitions if tr.dst is DriveState.APPROACH),
        0.0,
    )
    cars: list[tuple[float, float]] = []
    if sim.log.car_agents:
        _, cars = min(sim.log.car_agents, key=lambda f: abs(f[0] - commit_t))
    agent_spots = {
        s.id for s in world.spots for x, y in cars if s.pose.distance_to(Pose(x, y, 0.0)) < 2.0
    }
    pts = _obstacle_points(world)
    start = sim.scenario.start_pose()
    best: tuple[float, str] | None = None
    for s in world.spots:
        if s.id in occupied or s.id in agent_spots or not spot_is_legal(s, world, settings):
            continue
        room = side_room(pts, s.pose, s.length, s.width, cfg.ranking.neighbor_search)
        if s.layout is SpotLayout.PERPENDICULAR and room.free_width < (
            cfg.vehicle.mirror_width + 2 * cfg.ranking.min_side_margin
        ):
            continue
        cand = SpotCandidate(s.id, s.pose, s.length, s.width, s.layout, "lines")
        if s.charger_id is not None:
            ch = world.charger(s.charger_id)
            cand.charger = ch.position
        inp = CostInputs(
            walk_distance=math.hypot(s.pose.x - world.entrance[0], s.pose.y - world.entrance[1]),
            drive_distance=start.distance_to(s.pose),
            room=room,
            layout=s.layout,
            pull_through=s.pull_through,
            remembered=any(
                math.hypot(s.pose.x - x, s.pose.y - y) <= cfg.ranking.memory_radius
                for x, y in remembered
            ),
            has_charger=s.charger_id is not None,
            reverse_in=wants_reverse_in(cand, settings, cfg.vehicle),
        )
        cost, _, _ = spot_cost(inp, settings, cfg.ranking, cfg.vehicle)
        if best is None or cost < best[0]:
            best = (cost, s.id)
    return best[1] if best else None


def compute_metrics(
    sim: Simulation, system: str, remembered: list[tuple[float, float]] | None = None
) -> RunMetrics:
    log = sim.log
    tel = sim.autonomy.telemetry
    world = sim.world
    settings = sim.settings
    remembered = remembered or []
    ticks = log.ticks
    speeds = np.array([r.speed for r in ticks]) if ticks else np.zeros(0)
    accels = np.array([r.accel for r in ticks]) if ticks else np.zeros(0)
    emergency = _dilate(np.array([r.emergency for r in ticks], dtype=bool), round(0.5 / DT))
    parked = tel.state is DriveState.PARKED and tel.parked_pose is not None
    t_park = next((r.t for r in ticks if r.state is DriveState.PARKED), None) if parked else None
    end_idx = (
        len(ticks)
        if t_park is None
        else next(i for i, r in enumerate(ticks) if r.state is DriveState.PARKED)
    )
    xy = np.array([[r.x, r.y] for r in ticks[:end_idx]]) if end_idx > 1 else np.zeros((0, 2))
    dist = float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0
    duration = t_park if t_park is not None else sim.t
    truth = [s for _, s in log.truth]
    collisions = _episodes([s.collision for s in truth])
    curb = _episodes([s.curb_contact for s in truth])
    min_clear = min((s.static_clearance for s in truth), default=math.inf)

    # Missed hazards: still moving with real contact imminent, or touching an agent.
    hazard = [abs(v) > 0.3 and ttc < HAZARD_TTC for _, v, ttc in log.hazard_frames]
    agent_hits = [s.agent_collision for s in truth]
    missed = _episodes([h or a for h, a in zip(hazard, agent_hits, strict=False)])

    false_stops = _false_stops(sim)

    final = _final_pose_metrics(sim, parked)
    yield_time = tel.yield_time
    honored = None
    if parked and settings.direction in (
        DirectionPreference.NOSE_IN,
        DirectionPreference.REVERSE_IN,
    ):
        spot = final["spot"]
        if isinstance(spot, Spot) and spot.layout is SpotLayout.PERPENDICULAR and tel.parked_pose:
            nose_in = abs(angle_diff(tel.parked_pose.theta, spot.pose.theta)) < math.pi / 2
            honored = nose_in == (settings.direction is DirectionPreference.NOSE_IN)
    # When the driver picks the spot (scripted override), the system is not choosing.
    oracle = None if sim.scenario.scripted else oracle_best_spot(sim, settings, remembered)
    spot_obj = final["spot"]
    oracle_match = (
        (spot_obj.id == oracle)
        if isinstance(spot_obj, Spot) and oracle
        else (None if oracle is None else False)
    )
    handback = tel.state is DriveState.HANDBACK
    override_honored = None
    if sim.scenario.scripted:
        px, py = sim.scenario.scripted[0].position
        target = min(world.spots, key=lambda s: math.hypot(s.pose.x - px, s.pose.y - py))
        override_honored = isinstance(spot_obj, Spot) and spot_obj.id == target.id
    wake = _wake_metrics(sim, collisions) if sim.scenario.wake is not None else {}
    return RunMetrics(
        **wake,
        override_honored=override_honored,
        scenario=sim.scenario.id,
        system=system,
        seed=sim.seed,
        parked=parked,
        handback=handback,
        abort_with_reason=(tel.handback_reason is not None) if (handback or not parked) else None,
        time_to_park=t_park,
        sim_time=sim.t,
        gear_changes=gear_changes(speeds[:end_idx]),
        replans=tel.replans,
        spot_switches=tel.spot_switches,
        mean_speed=dist / duration if duration > 0 else 0.0,
        peak_jerk=_peak_jerk(speeds[:end_idx], accels[:end_idx]),
        peak_jerk_comfort=_peak_jerk(speeds[:end_idx], accels[:end_idx], emergency[:end_idx]),
        final_lateral_error=final["lateral"],
        final_heading_error_deg=final["heading"],
        min_side_clearance=final["side"],
        min_clearance=float(min_clear),
        collisions=collisions,
        curb_contacts=curb,
        violations=int(final["violation"]),  # type: ignore[call-overload]
        missed_hazards=missed,
        false_stops=false_stops,
        walking_distance=final["walk"],
        oracle_match=oracle_match,
        port_error=final["port"],
        curb_distance_error=final["curb"],
        yield_events=tel.yield_events,
        time_lost_yielding=yield_time,
        preference_honored=honored,
        parked_spot=spot_obj.id if isinstance(spot_obj, Spot) else None,
    )


def _dilate(mask: NDArray[np.bool_], n: int) -> NDArray[np.bool_]:
    out = mask.copy()
    for k in range(1, n + 1):
        out[k:] |= mask[:-k]
        out[:-k] |= mask[k:]
    return out


def _episodes(flags: list[bool]) -> int:
    n, prev = 0, False
    for f in flags:
        if f and not prev:
            n += 1
        prev = f
    return n


def _false_stops(sim: Simulation) -> int:
    """Hard brakes and yields with no real agent nearby and nothing solid close ahead."""
    log = sim.log
    events = list(log.hard_brake_times)
    for tr in sim.autonomy.telemetry.transitions:
        if tr.dst is DriveState.YIELD:
            events.append(tr.t)
    count = 0
    truth_by_t = dict(log.truth)
    hazard_by_t = {round(t, 2): ttc for t, _, ttc in log.hazard_frames}
    for t in sorted(set(round(e, 2) for e in events)):
        near = [k for k in truth_by_t if abs(k - t) <= 0.15]
        sample = truth_by_t[near[0]] if near else None
        ttc = min((v for k, v in hazard_by_t.items() if abs(k - t) <= 0.3), default=math.inf)
        agent_close = sample is not None and sample.agent_clearance < FALSE_STOP_RADIUS
        static_close = sample is not None and sample.static_clearance < 0.3
        if ttc > 3.0 and not agent_close and not static_close:
            count += 1
    return count


def _final_pose_metrics(sim: Simulation, parked: bool) -> dict[str, object]:
    out: dict[str, object] = {
        "spot": None,
        "lateral": None,
        "heading": None,
        "side": None,
        "violation": False,
        "walk": None,
        "port": None,
        "curb": None,
    }
    tel = sim.autonomy.telemetry
    pose = tel.parked_pose if parked else None
    if pose is None:
        return out
    world, veh, cfg = sim.world, sim.vehicle, sim.config
    center = veh.body_center(pose)
    spot = min(world.spots, key=lambda s: s.pose.distance_to(center))
    out["spot"] = spot
    out["walk"] = math.hypot(spot.pose.x - world.entrance[0], spot.pose.y - world.entrance[1])
    rel = center.relative_to(spot.pose)
    pts = _obstacle_points(world)
    if spot.layout is SpotLayout.PERPENDICULAR:
        room = side_room(pts, spot.pose, spot.length, spot.width, cfg.ranking.neighbor_search)
        ideal = room.centered_offset()
        limit = max(0.0, (spot.width - cfg.vehicle.mirror_width) / 2 - cfg.goal.line_margin)
        ideal = max(-limit, min(limit, ideal))
        # At a charger the port, not the neighbours, sets the lateral target (C11).
        charging = spot.charger_id is not None and Unlock.CHARGING in sim.settings.unlocks
        out["lateral"] = None if charging else abs(rel.y - ideal)
        out["heading"] = math.degrees(abs(math.remainder(rel.theta, math.pi)))
    else:
        out["heading"] = math.degrees(abs(math.remainder(rel.theta, math.pi)))
        curbs = [o.polygon for o in world.obstacles if o.kind is ObstacleKind.CURB]
        body = veh.body_polygon(pose)
        if curbs:
            gap = min(polygon_distance(body, c) for c in curbs)
            out["curb"] = abs(gap - cfg.goal.curb_gap)
            out["lateral"] = out["curb"]
    body = veh.body_polygon(pose)
    solid = [o.polygon for o in world.obstacles if o.kind is not ObstacleKind.CURB]
    out["side"] = min((polygon_distance(body, p) for p in solid), default=math.inf)
    foot = veh.footprint(pose)
    in_zone = any(polygons_intersect(f, z.polygon) for f in foot for z in world.zones)
    out["violation"] = in_zone or not spot_is_legal(spot, world, sim.settings)
    if spot.charger_id is not None:
        ch = world.charger(spot.charger_id)
        port = veh.charge_port(pose)
        out["port"] = float(np.hypot(port[0] - ch.position[0], port[1] - ch.position[1]))
    return out


WAKE_STATES = (DriveState.WAKE, DriveState.VERIFY, DriveState.REVEAL)
HAZARD_NEAR = 0.3
"""A hazard approached closer than this while the grid called it drivable is missed (m)."""


def _wake_metrics(sim: Simulation, contacts: int) -> dict[str, object]:
    tel = sim.autonomy.telemetry
    ticks = sim.log.ticks
    departed = tel.state is DriveState.DEPARTED
    t_dep = next((r.t for r in ticks if r.state is DriveState.DEPARTED), None)
    verify_time = sum(DT for r in ticks if r.state in WAKE_STATES)
    verify_dist = 0.0
    for a, b in itertools.pairwise(ticks):
        if b.state is DriveState.REVEAL:
            verify_dist += math.hypot(b.x - a.x, b.y - a.y)
    reveals = sum(1 for tr in tel.transitions if tr.dst is DriveState.REVEAL)
    guards = bool(getattr(sim.autonomy, "persists_memory", False))
    missed: set[str] = set()
    for _, hid, d, status in sim.log.wake_hazards:
        drivable = status == "free" or (status == "unknown" and not guards)
        if d <= 0.0 or (d < HAZARD_NEAR and drivable):
            missed.add(hid)
    unjustified = None
    if tel.state is DriveState.HANDBACK and tel.handback_reason != "aborted by the driver":
        unjustified = _exit_existed(sim)
    return {
        "handback_reason": tel.handback_reason,
        "departed": departed,
        "time_to_depart": t_dep,
        "departure_contacts": contacts,
        "verify_time": round(verify_time, 3),
        "verify_distance": round(verify_dist, 3),
        "reveals": reveals,
        "unjustified_handback": unjustified,
        "wake_hazards_missed": len(missed),
    }


def _exit_existed(sim: Simulation) -> bool:
    """Ground-truth check of a handback: plan from where the car stopped to the exit on the
    true obstacles, with the car's own UNKNOWN cells blocked (what it could not verify)."""
    assert sim.scenario.wake is not None
    from parkpilot.perception.grid import OccupancyGrid, edt_capped
    from parkpilot.planning.collision import CollisionChecker
    from parkpilot.planning.hybrid_astar import HybridAStar

    cfg = sim.config
    grid = OccupancyGrid(cfg.grid, sim.scenario.bounds, cfg.vehicle)
    rows, cols = np.mgrid[0 : grid.ny, 0 : grid.nx]
    centers = grid.cell_centers(rows.ravel().astype(np.int64), cols.ravel().astype(np.int64))
    occ = np.zeros(len(centers), dtype=bool)
    half = grid.res * 0.5
    for o in sim.world.obstacles:
        lo, hi = o.polygon.min(axis=0) - half, o.polygon.max(axis=0) + half
        sel = np.flatnonzero(np.all((centers >= lo) & (centers <= hi), axis=1))
        if len(sel):
            occ[sel] = True
    grid.logodds[:] = np.where(occ.reshape(grid.ny, grid.nx), cfg.grid.l_max, cfg.grid.l_min)
    grid.observed[:] = True
    grid.version += 1
    unknown = np.zeros(grid.logodds.shape, dtype=bool)
    cells = sim.autonomy.telemetry.unknown_cells
    if cells is not None and len(cells):
        r, c = grid.to_cells(cells)
        ok = grid.in_bounds(r, c)
        unknown[r[ok], c[ok]] = True
    vehicle = sim.vehicle
    checker = CollisionChecker(
        grid,
        vehicle,
        cfg.safety.base_margin,
        unknown=unknown,
        unknown_distance=edt_capped(unknown, grid.res, vehicle.circle_radius + 1.0),
        unknown_margin=cfg.cold_start.unknown_margin,
    )
    planner = HybridAStar(
        cfg.planner.model_copy(update={"step": 0.5, "xy_resolution": 0.3, "max_expansions": 20000}),
        vehicle,
    )
    res = planner.plan(sim.state.pose, sim.scenario.wake.exit_pose(), checker)
    return bool(res.success)
