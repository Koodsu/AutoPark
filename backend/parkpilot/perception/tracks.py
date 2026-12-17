"""Detection clustering and track persistence filtering (C8, C12).

Hits are clustered into objects; compact clusters become tracks with an alpha-beta filter on
position and velocity. A track is only *confirmed* after ``confirm_frames`` consecutive
detections. The safety supervisor ignores unconfirmed tracks for hard braking (shadows and
puddles flicker in and out), but uses confirmed moving tracks immediately via TTC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from parkpilot.core.config import TrackerConfig
from parkpilot.core.geometry import FloatArray
from parkpilot.perception.camera import CueObservation


@dataclass(slots=True)
class Track:
    id: int
    position: FloatArray
    velocity: FloatArray
    extent: float
    points: FloatArray
    hits: int = 1
    misses: int = 0
    age: int = 1
    reverse_lights: bool = False
    moving_frames: int = 0
    innovation: float = 1.0
    """Running average of the prediction residual (m): small for real movers, large for
    flickering clutter that jumps around (shadows, puddles)."""
    latched_dynamic: bool = False
    free_space_frames: int = 0
    """Recent frames in which most hits landed on cells the grid had confidently seen
    free: something moved *into* free space. Static objects revealed by parallax land on
    unknown or occupied cells instead."""
    first_points: FloatArray | None = None
    """Hits when the track was born; both ends of a real mover leave them behind."""
    origin: FloatArray | None = None
    """Where the track was first seen; net displacement separates movers from parallax."""
    still_frames: int = 0
    """Matched frames since the track last showed sustained motion."""

    def confirmed(self, cfg: TrackerConfig) -> bool:
        return self.hits >= cfg.confirm_frames

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.velocity))

    @property
    def displacement(self) -> float:
        if self.origin is None:
            return 0.0
        return float(np.hypot(*(self.position - self.origin)))

    def is_dynamic(self, cfg: TrackerConfig) -> bool:
        """Moving agent: sustained speed *and* real net travel, or a reverse-light cue.

        The centroid of a static object drifts as different faces come into view, so speed
        alone would misclassify parked cars as movers and erase them from memory.
        """
        if not self.confirmed(cfg):
            return False
        if self.latched_dynamic and self.still_frames >= cfg.unlatch_frames:
            self.latched_dynamic = False
        if self.latched_dynamic:
            return True
        moving = (
            self.moving_frames >= cfg.moving_frames
            and self.displacement >= cfg.min_travel
            and self.free_space_frames >= cfg.free_space_frames
            and self.innovation <= cfg.max_innovation
        )
        if moving:
            # Once a track has proven it moves, it stays a mover: a pedestrian who pauses
            # in front of the car is still a pedestrian. A reverse-light cue alone does not
            # latch: for a frame it can attach to a parked neighbor whose cluster merged
            # with the backing car, which would then be a "mover" forever.
            self.latched_dynamic = True
        return moving or self.reverse_lights

    def may_be_moving(self, cfg: TrackerConfig) -> bool:
        """A provisional mover for *prediction only* (never for erasing memory).

        Proving motion takes a few frames of net travel; a pedestrian stepping out from
        between parked cars, seen late by the forward-outward pillar cameras, is already in
        the aisle by then. Yielding to a confirmed, consistent track that is moving into
        free space costs little; ignoring it until proven costs a missed hazard.
        """
        if self.is_dynamic(cfg):
            return True
        if not self.confirmed(cfg) or self.innovation > cfg.max_innovation:
            return False
        if self.moving_frames >= cfg.provisional_frames and self.free_space_frames >= 1:
            return True
        # Free-space evidence can be missing where the cameras saw little ground (between
        # parked cars, below the HW4 hood line). A pedestrian-sized cluster that has
        # translated as a whole, both edges, by the travel a mover needs is not parallax on
        # a static outline.
        return (
            self.extent < 1.0
            and self.speed <= cfg.walker_max_speed
            and self.moving_frames >= cfg.moving_frames
            and self.displacement >= cfg.min_travel
            and self.both_ends_moved(cfg.min_travel)
        )

    def both_ends_moved(self, distance: float) -> bool:
        """True if the leading *and* trailing edges advanced along the motion direction.

        A static object seen from a moving car reveals more of itself, so its centroid
        drifts, but the edge that was visible from the start stays put. A real mover
        translates as a whole.
        """
        if self.first_points is None or len(self.first_points) == 0 or len(self.points) == 0:
            return False
        sp = self.speed
        if sp < 1e-6:
            return False
        u = self.velocity / sp
        p0, p1 = self.first_points @ u, self.points @ u
        return bool(p1.min() - p0.min() >= distance and p1.max() - p0.max() >= distance)


def cluster_points(points: FloatArray, radius: float) -> list[NDArray[np.int64]]:
    """Grid-hash clustering: points in 8-adjacent cells of size ``radius`` are linked.

    This is single-linkage with a linkage distance between ``radius`` and
    ``2 * sqrt(2) * radius``; it runs in O(cells) instead of O(points^2).
    """
    n = len(points)
    if n == 0:
        return []
    keys = np.floor(points / radius).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    index = {(int(k[0]), int(k[1])): i for i, k in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (kx, ky), i in index.items():
        for dx, dy in ((1, -1), (1, 0), (1, 1), (0, 1)):
            j = index.get((kx + dx, ky + dy))
            if j is not None:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    roots = np.array([find(i) for i in range(len(uniq))])
    labels = roots[inverse]
    order = np.argsort(labels, kind="stable")
    splits = np.flatnonzero(np.diff(labels[order])) + 1
    return [g.astype(np.int64) for g in np.split(order, splits)]


@dataclass(slots=True)
class Tracker:
    cfg: TrackerConfig
    tracks: list[Track] = field(default_factory=list)
    _next_id: int = 1
    _last_t: float | None = None

    def update(
        self,
        t: float,
        points: FloatArray,
        cues: list[CueObservation],
        prior_free: NDArray[np.bool_] | None = None,
        prior_occupied: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.bool_]:
        """Update tracks from this frame's hit points.

        ``prior_free`` flags hits on cells the occupancy grid had confidently seen free.

        Returns a mask over ``points`` marking hits that belong to confirmed *moving* tracks,
        so the occupancy grid can avoid smearing moving agents into its memory.
        """
        cfg = self.cfg
        dt = 0.1 if self._last_t is None else max(1e-3, t - self._last_t)
        self._last_t = t
        moving_mask = np.zeros(len(points), dtype=bool)
        clusters = []
        for idx in cluster_points(points, cfg.cluster_radius):
            pts = points[idx]
            extent = float(np.max(np.ptp(pts, axis=0))) if len(pts) > 1 else 0.0
            if extent <= cfg.max_extent and len(pts) >= cfg.min_points:
                clusters.append((idx, pts.mean(axis=0), extent))
        predicted = [tr.position + tr.velocity * dt for tr in self.tracks]
        used: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        if predicted and clusters:
            pred = np.array(predicted)
            cents = np.array([c[1] for c in clusters])
            dist = np.linalg.norm(pred[:, None, :] - cents[None, :, :], axis=2)
            ti_idx, ci_idx = np.nonzero(dist <= cfg.gate)
            pairs = sorted(
                zip(dist[ti_idx, ci_idx].tolist(), ti_idx.tolist(), ci_idx.tolist(), strict=True)
            )
        matched_tracks: set[int] = set()
        for _, ti, ci in pairs:
            if ti in matched_tracks or ci in used:
                continue
            matched_tracks.add(ti)
            used.add(ci)
            tr = self.tracks[ti]
            idx, centroid, extent = clusters[ci]
            residual = centroid - predicted[ti]
            tr.innovation = 0.7 * tr.innovation + 0.3 * float(np.hypot(*residual))
            if abs(extent - tr.extent) <= cfg.extent_jump:
                tr.position = predicted[ti] + cfg.alpha * residual
                tr.velocity = tr.velocity + (cfg.beta / dt) * residual
            else:
                # The cluster merged with or split from a neighbor: its centroid jump is
                # segmentation, not motion. Re-anchor on the new centroid, keep velocity.
                tr.position = centroid.copy()
            sp = float(np.hypot(*tr.velocity))
            if sp > cfg.max_speed:
                tr.velocity *= cfg.max_speed / sp
            tr.extent, tr.points = extent, points[idx]
            tr.hits += 1
            tr.misses = 0
            tr.age += 1
            tr.moving_frames = tr.moving_frames + 1 if tr.speed > cfg.dynamic_speed else 0
            # Single noisy frames above the speed threshold do not count as moving again.
            tr.still_frames = 0 if tr.moving_frames >= cfg.moving_frames else tr.still_frames + 1
            into_free = prior_free is not None and float(prior_free[idx].mean()) >= 0.5
            if prior_occupied is not None and float(prior_occupied[idx].mean()) > 0.2:
                into_free = False  # landing on remembered structure: a static outline
            tr.free_space_frames = tr.free_space_frames + 1 if into_free else tr.free_space_frames
            if tr.is_dynamic(cfg):
                moving_mask[idx] = True
        # Regain: a confirmed track that found no cluster in its gate (typically because the
        # cluster merged with a parked neighbor and its centroid jumped) takes over the
        # nearest unclaimed cluster within a wider gate instead of being re-born
        # unconfirmed. Losing a backing car for a few frames must not end a yield.
        for ti, tr in enumerate(self.tracks):
            if ti in matched_tracks or not tr.confirmed(cfg) or not clusters:
                continue
            best, best_d = -1, cfg.regain_gate
            for ci, (_, centroid, _) in enumerate(clusters):
                d = float(np.hypot(*(centroid - predicted[ti])))
                if ci not in used and d <= best_d:
                    best, best_d = ci, d
            if best < 0:
                continue
            matched_tracks.add(ti)
            used.add(best)
            idx, centroid, extent = clusters[best]
            tr.position = centroid.copy()
            tr.extent, tr.points = extent, points[idx]
            tr.hits += 1
            tr.misses = 0
            tr.age += 1
            if tr.is_dynamic(cfg):
                moving_mask[idx] = True
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_tracks:
                tr.misses += 1
                tr.hits = 0 if tr.hits < cfg.confirm_frames else tr.hits
                tr.age += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= cfg.max_misses]
        for ci, (idx, centroid, extent) in enumerate(clusters):
            if ci in used:
                continue
            self.tracks.append(
                Track(
                    self._next_id,
                    centroid.copy(),
                    np.zeros(2),
                    extent,
                    points[idx],
                    origin=centroid.copy(),
                    first_points=points[idx].copy(),
                )
            )
            self._next_id += 1
        for tr in self.tracks:
            tr.reverse_lights = any(
                c.reverse_lights
                and math.hypot(c.position[0] - tr.position[0], c.position[1] - tr.position[1])
                <= cfg.cue_radius
                for c in cues
            )
        return moving_mask

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.confirmed(self.cfg) and t.misses == 0]
