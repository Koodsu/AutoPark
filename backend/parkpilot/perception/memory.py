"""Parked-map persistence: what the car remembers about its surroundings when it wakes up.

When the car parks it saves its occupancy grid and the cells its body swept on the way in
(those were free when it drove over them). On wake-up the snapshot is restored with a
confidence that decays with the parked duration:

* occupied cells keep their evidence (walls and pillars do not walk away);
* free evidence is scaled by ``0.5 ** (hours / half_life)``: an hour-old "nothing there" is
  still worth something, last night's is not, because people put things down next to
  parked cars;
* with sentry-style change detection the cameras kept watching while parked: free memory
  does not decay, but anywhere a track came close to the car is invalidated.

Cells whose restored evidence is too weak to vouch for them are UNKNOWN to the planner
(:meth:`OccupancyGrid.unknown_near`). Nothing here reads ground truth: the snapshot is the
grid the car built with its own cameras.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from parkpilot.core.config import ColdStartConfig
from parkpilot.core.geometry import FloatArray, Pose
from parkpilot.perception.grid import OccupancyGrid


@dataclass(slots=True)
class ParkedMemory:
    logodds: NDArray[np.float32]
    observed: NDArray[np.bool_]
    low: NDArray[np.bool_]
    tall: NDArray[np.bool_]
    swept: NDArray[np.bool_]
    """Cells the body passed over on the way into the spot."""
    parked_pose: Pose
    invalidated: NDArray[np.bool_]
    """Cells sentry saw something approach while parked."""


def body_cells(grid: OccupancyGrid, poses: list[Pose]) -> NDArray[np.bool_]:
    """Union of the cells inside the body rectangle over ``poses``."""
    out = np.zeros(grid.logodds.shape, dtype=bool)
    v = grid.vehicle
    reach = float(np.hypot(v.length, v.width))
    for p in poses:
        r0, c0, r1, c1 = grid._window(p, reach)
        if r1 <= r0 or c1 <= c0:
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        centers = grid.cell_centers(rr.ravel(), cc.ravel())
        inside = grid._body_distance(p, centers) <= 0.0
        out[rr.ravel()[inside], cc.ravel()[inside]] = True
    return out


def capture(grid: OccupancyGrid, swept_poses: list[Pose]) -> ParkedMemory:
    """Snapshot the grid at park time together with the swept path."""
    return ParkedMemory(
        logodds=grid.logodds.copy(),
        observed=grid.observed.copy(),
        low=grid.low.copy(),
        tall=grid.tall.copy(),
        swept=body_cells(grid, swept_poses),
        parked_pose=swept_poses[-1],
        invalidated=np.zeros(grid.logodds.shape, dtype=bool),
    )


def invalidate_near(
    mem: ParkedMemory, grid: OccupancyGrid, points: FloatArray, radius: float
) -> None:
    """Sentry: something approached the car at ``points``; forget free space around them."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(pts):
        return
    for x, y in pts:
        r0, c0, r1, c1 = grid._window(Pose(float(x), float(y), 0.0), radius)
        if r1 <= r0 or c1 <= c0:
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        centers = grid.cell_centers(rr.ravel(), cc.ravel())
        d = np.hypot(centers[:, 0] - x, centers[:, 1] - y)
        sel = d <= radius
        mem.invalidated[rr.ravel()[sel], cc.ravel()[sel]] = True


def memory_trust(hours: float, cfg: ColdStartConfig, watched: bool) -> float:
    """Confidence factor applied to remembered free space after ``hours`` parked."""
    if watched:
        return 1.0
    return float(0.5 ** (max(hours, 0.0) / max(cfg.memory_half_life_h, 1e-6)))


def restore(grid: OccupancyGrid, mem: ParkedMemory, trust: float, verify_free: float) -> None:
    """Load a parked snapshot into ``grid`` with free-space confidence scaled by ``trust``.

    Remembered free space that decays above ``verify_free`` no longer vouches for anything:
    those cells are restored as unobserved (UNKNOWN) until the cameras see them again."""
    gc = grid.cfg
    lo = mem.logodds.astype(np.float32).copy()
    occupied = lo > gc.occupied_threshold
    free = lo < 0.0
    lo[free] *= trust
    # The swept path was driven over: strong free evidence at arrival, decayed like the rest.
    sweep = mem.swept & ~occupied
    lo[sweep] = np.minimum(lo[sweep], gc.l_min * trust)
    observed = mem.observed | sweep
    # Sentry saw something come close here: whatever memory said about free space is void.
    inv = mem.invalidated & ~occupied
    lo[inv] = np.maximum(lo[inv], 0.0)
    observed &= ~inv
    observed &= (lo <= verify_free) | (lo > 0.0)
    grid.logodds[:] = lo
    grid.observed[:] = observed
    grid.low[:] = mem.low
    grid.tall[:] = mem.tall
    grid.transient[:] = False
    grid.version += 1
