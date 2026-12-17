"""Parked-map persistence, decay and the UNKNOWN near-field mask."""

import numpy as np

from parkpilot.core.config import ColdStartConfig, GridConfig, SensorConfig, VehicleConfig
from parkpilot.core.geometry import Pose
from parkpilot.perception.camera import CameraRig
from parkpilot.perception.grid import OccupancyGrid
from parkpilot.perception.memory import capture, invalidate_near, memory_trust, restore
from parkpilot.world.model import Obstacle, ObstacleKind, World, circle_polygon

VEH = VehicleConfig()
RIG = CameraRig(SensorConfig(), VEH)
BOUNDS = (-20.0, -20.0, 20.0, 20.0)
CS = ColdStartConfig()


def _drive_in(world: World) -> tuple[OccupancyGrid, list[Pose]]:
    grid = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    rng = np.random.default_rng(0)
    poses = [Pose(x, 0.0, 0.0) for x in np.arange(-12.0, 0.01, 0.25)]
    for i, p in enumerate(poses):
        grid.update(RIG.sense(0.1 * i, p, world, [], rng))
    return grid, poses


def _front_band_cells(grid: OccupancyGrid, ego: Pose) -> tuple[np.ndarray, np.ndarray]:
    # 0.3-1.0 m ahead of the front bumper, across the car's width.
    pts = ego.to_world(np.array([[x, y] for x in (4.1, 4.4, 4.7) for y in (-0.6, 0.0, 0.6)]))
    return grid.to_cells(pts)


def test_memory_trust_halves_per_half_life_and_sentry_keeps_it() -> None:
    assert memory_trust(0.0, CS, watched=False) == 1.0
    assert abs(memory_trust(CS.memory_half_life_h, CS, watched=False) - 0.5) < 1e-9
    assert memory_trust(100.0, CS, watched=True) == 1.0


def test_fresh_memory_vouches_for_the_front_band_and_stale_memory_does_not() -> None:
    world = World(BOUNDS, (0, 19), "t")
    grid, poses = _drive_in(world)
    parked = poses[-1]
    mem = capture(grid, poses)
    # Freshly parked: the band in front of the bumper was seen on the way in.
    fresh = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    restore(fresh, mem, memory_trust(0.5, CS, False), CS.verify_free)
    r, c = _front_band_cells(fresh, parked)
    assert not fresh.unknown_near(parked, CS.near_field)[r, c].any()
    # Overnight: free space no longer vouches; the band is UNKNOWN.
    stale = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    restore(stale, mem, memory_trust(12.0, CS, False), CS.verify_free)
    assert stale.unknown_near(parked, CS.near_field)[r, c].all()


def test_occupied_memory_survives_decay() -> None:
    post = Obstacle("p", ObstacleKind.POST, circle_polygon((4.25, -0.75), 0.15), 0.3)
    world = World(BOUNDS, (0, 19), "t", obstacles=[post])
    grid, poses = _drive_in(world)
    mem = capture(grid, poses)
    stale = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    restore(stale, mem, memory_trust(12.0, CS, False), CS.verify_free)
    r, c = stale.to_cells(np.array([4.25, -0.75]))
    assert stale.occupied()[int(r), int(c)]


def test_sentry_invalidates_memory_where_someone_came_close() -> None:
    world = World(BOUNDS, (0, 19), "t")
    grid, poses = _drive_in(world)
    parked = poses[-1]
    mem = capture(grid, poses)
    invalidate_near(mem, grid, np.array([[4.5, 0.0]]), 0.8)
    g = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    restore(g, mem, 1.0, CS.verify_free)
    unknown = g.unknown_near(parked, CS.near_field)
    r, c = g.to_cells(np.array([4.4, 0.0]))
    assert unknown[int(r), int(c)]
    r, c = g.to_cells(np.array([0.0, -2.0]))  # far from the visitor: still vouched for
    assert not unknown[int(r), int(c)]


def test_swept_path_is_known_free_and_body_is_never_unknown() -> None:
    world = World(BOUNDS, (0, 19), "t")
    grid, poses = _drive_in(world)
    parked = poses[-1]
    mem = capture(grid, poses)
    assert mem.swept[grid.to_cells(np.array([-3.0, 0.0]))].item()
    g = OccupancyGrid(GridConfig(), BOUNDS, VEH)
    g.mark_body_free(parked, CS.contact_strip)
    r, c = g.to_cells(parked.to_world(np.array([[1.0, 0.0], [3.85, 0.0]])))
    assert not g.unknown_near(parked, CS.near_field)[r, c].any()
