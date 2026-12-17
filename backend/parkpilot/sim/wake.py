"""Cold-start set-up: build the map the car had when it parked, then restore it at wake-up.

The parked map is not authored by hand: the car's own perception runs along the scenario's
arrival path on the world as it was then (without the objects that appeared while it was
parked). The swept path is the body's footprint along that path. With sentry mode on,
perception keeps running at a low rate while visitors come by; tracks that come close to
the car invalidate the remembered free space around them.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from parkpilot.core.config import ParkPilotConfig
from parkpilot.core.geometry import FloatArray, Pose, points_in_convex_polygon
from parkpilot.core.units import angle_diff
from parkpilot.perception.grid import OccupancyGrid
from parkpilot.perception.memory import (
    ParkedMemory,
    capture,
    invalidate_near,
    memory_trust,
    restore,
)
from parkpilot.perception.pipeline import Perception
from parkpilot.scenarios.schema import Scenario, agent_specs, build_world
from parkpilot.vehicle.model import VehicleModel
from parkpilot.world.agents import AgentSet
from parkpilot.world.model import World

ARRIVAL_STEP = 0.25
"""Spacing of the replayed arrival poses (m): 10 Hz perception at 2.5 m/s."""
SENTRY_PERIOD = 0.5
"""Sentry perception period while parked (s)."""


@dataclass(slots=True)
class WakeInfo:
    memory_restored: bool
    trust: float
    """Confidence factor applied to remembered free space."""
    sentry: bool
    sentry_events: int
    """Times sentry saw something come within ``sentry_radius`` of the car."""
    memory: ParkedMemory | None


def arrival_poses(sc: Scenario) -> list[Pose]:
    """The arrival path densified to :data:`ARRIVAL_STEP`, ending at the parked pose."""
    assert sc.wake is not None
    keys = [Pose(x, y, math.radians(h)) for x, y, h in sc.wake.arrival] + [sc.start_pose()]
    out = [keys[0]]
    for a, b in itertools.pairwise(keys):
        d = math.hypot(b.x - a.x, b.y - a.y)
        n = max(1, math.ceil(d / ARRIVAL_STEP))
        dth = angle_diff(b.theta, a.theta)
        for k in range(1, n + 1):
            f = k / n
            out.append(Pose(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.theta + f * dth))
    return out


def prepare_wake(
    sc: Scenario,
    config: ParkPilotConfig,
    perception: Perception,
    persists_memory: bool,
    seed: int,
) -> WakeInfo:
    """Build the parked map and (for stacks that persist it) load it into ``perception``."""
    wake = sc.wake
    assert wake is not None
    cs = config.cold_start
    rng = np.random.default_rng(seed + 7919)
    before = build_world(sc, appeared=False)
    pre = Perception(config, sc.bounds)
    poses = arrival_poses(sc)
    t0 = -(len(poses) * 0.1 + wake.visit_duration + 1.0)
    for i, p in enumerate(poses):
        pre.update(t0 + i * 0.1, p, before, [], rng)
    mem = capture(pre.grid, poses)
    parked = poses[-1]
    events = 0
    if cs.sentry:
        after = build_world(sc)
        agents = AgentSet.from_specs(config.agents, agent_specs(sc, wake.visitors))
        foot = VehicleModel(config.vehicle).footprint(parked)
        n = max(1, math.ceil(wake.visit_duration / SENTRY_PERIOD))
        t1 = t0 + len(poses) * 0.1
        for k in range(n):
            tt = t1 + k * SENTRY_PERIOD
            # Agents move in small steps; sentry only samples every SENTRY_PERIOD.
            for j in range(10):
                agents.step(
                    k * SENTRY_PERIOD + j * SENTRY_PERIOD / 10, SENTRY_PERIOD / 10, parked, foot
                )
            out = pre.update(tt, parked, after, agents.active(), rng)
            for tr in out.tracks:
                if not tr.may_be_moving(config.tracker) or not len(tr.points):
                    continue
                d = pre.grid._body_distance(parked, tr.points)
                close = tr.points[d <= cs.sentry_radius]
                if len(close):
                    events += 1
                    invalidate_near(mem, pre.grid, close, cs.sentry_invalidate)
    trust = memory_trust(wake.parked_hours, cs, watched=cs.sentry)
    restored = persists_memory and wake.memory == "persisted"
    if restored:
        restore(perception.grid, mem, trust, cs.verify_free)
    return WakeInfo(restored, trust if restored else 0.0, cs.sentry, events, mem)


def wake_hazards(sc: Scenario, world: World) -> list[tuple[str, FloatArray]]:
    """Ground-truth polygons of a cold-start scenario's blind-band hazards (metrics only)."""
    if sc.wake is None:
        return []
    out = []
    for i in sc.wake.hazards:
        ob = world.obstacles[_obstacle_index(world, i)]
        out.append((ob.id, ob.polygon))
    out += [(o.id, o.polygon) for o in world.obstacles if o.id.startswith("appeared")]
    return out


def _obstacle_index(world: World, i: int) -> int:
    prefix = f"obs{i}_"
    return next(k for k, o in enumerate(world.obstacles) if o.id.startswith(prefix))


def grid_status(grid: OccupancyGrid, poly: FloatArray) -> str:
    """What a grid says about the cells under ``poly``: occupied, unknown or free."""
    lo_x, lo_y = poly.min(axis=0)
    hi_x, hi_y = poly.max(axis=0)
    xs = np.arange(lo_x, hi_x + 1e-9, grid.res * 0.5)
    ys = np.arange(lo_y, hi_y + 1e-9, grid.res * 0.5)
    pts = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    pts = pts[points_in_convex_polygon(pts, poly)]
    if not len(pts):
        pts = poly.mean(axis=0, keepdims=True)
    rows, cols = grid.to_cells(pts)
    ok = grid.in_bounds(rows, cols)
    lo = grid.logodds[rows[ok], cols[ok]]
    if (lo > grid.cfg.occupied_threshold).any():
        return "occupied"
    if (~grid.observed[rows[ok], cols[ok]] | (lo > 0.0)).any():
        return "unknown"
    return "free"
