"""The collision checker's UNKNOWN guard (cold start)."""

import numpy as np

from parkpilot.core.config import GridConfig, VehicleConfig
from parkpilot.core.geometry import Pose
from parkpilot.perception.grid import OccupancyGrid, edt_capped
from parkpilot.planning.collision import CollisionChecker
from parkpilot.vehicle.model import VehicleModel

VEH = VehicleModel(VehicleConfig())


def _setup() -> tuple[OccupancyGrid, np.ndarray]:
    grid = OccupancyGrid(GridConfig(), (-10, -10, 10, 10), VEH.config)
    unknown = np.zeros(grid.logodds.shape, dtype=bool)
    # A patch of UNKNOWN 0.5 m ahead of the front bumper of a car at the origin.
    pts = np.array([[x, y] for x in np.arange(4.3, 4.8, 0.05) for y in np.arange(-0.3, 0.3, 0.05)])
    r, c = grid.to_cells(pts)
    unknown[r, c] = True
    return grid, unknown


def test_body_may_not_enter_unknown_cells() -> None:
    grid, unknown = _setup()
    d = edt_capped(unknown, grid.res, 4.0)
    guard = CollisionChecker(grid, VEH, 0.1, unknown=unknown, unknown_distance=d)
    plain = CollisionChecker(grid, VEH, 0.1)
    here, ahead = np.array([[0.0, 0.0, 0.0]]), np.array([[0.8, 0.0, 0.0]])
    assert guard.free(here)[0] and plain.free(ahead)[0]
    assert not guard.free(ahead)[0]
    under = guard.unknown_cells_under(np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]))
    assert under.sum() > 0 and not (under & ~unknown).any()


def test_unknown_is_checked_against_the_body_only_not_the_mirrors() -> None:
    grid = OccupancyGrid(GridConfig(), (-10, -10, 10, 10), VEH.config)
    unknown = np.zeros(grid.logodds.shape, dtype=bool)
    c = VEH.config
    mirror_x = c.length - c.rear_overhang - c.mirror_from_front
    # UNKNOWN directly below the left mirror, outside the body: low, so the mirror passes.
    r, col = grid.to_cells(Pose(0, 0, 0).to_world(np.array([[mirror_x, c.width / 2 + 0.3]])))
    unknown[r, col] = True
    here = np.array([[0.0, 0.0, 0.0]])
    guard = CollisionChecker(grid, VEH, 0.1, unknown=unknown)
    assert guard.free(here)[0]
    # The same cell holding a known obstacle does block: the mirror would hit it.
    grid.logodds[unknown] = grid.cfg.l_max
    grid.version += 1
    assert not CollisionChecker(grid, VEH, 0.1).free(here)[0]
