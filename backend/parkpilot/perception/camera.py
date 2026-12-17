"""Camera-only sensor simulation (C7, C8).

Each camera casts depth rays across its field of view against ground-truth obstacle edges
and dynamic agents. The model reproduces the failure modes owners complain about:

* **Geometric near-field blind zones (HW4, H1/H2).** Every camera has a mount height, a
  vertical field of view and, behind the windshield, the hood and beltline in front of it.
  A point at height ``H`` and horizontal distance ``t`` is visible only if its sight line
  clears both, so each ray has a *ground-visible distance* (the blind band in front of the
  bumper and beside the front wheels) and a height threshold that falls with distance. An
  object below the threshold is invisible: the ray "sees past" it, like a camera that only
  sees ground (or the car's own hood) there.
* **Lighting.** Depth noise grows and range and detection probability shrink at night.
* **Occlusion.** Only the first surface along a ray is returned.
* **False positives.** Shadows and puddles (scenario ``phantoms``) and random clutter produce
  short-lived spurious detections.

The output is a :class:`SensorFrame`. Ground-truth labels in it (``truth_*``) exist only for
metrics and the debug layer; the autonomy stack must not read them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from parkpilot.core.config import CameraConfig, SensorConfig, VehicleConfig
from parkpilot.core.geometry import FloatArray, Pose, segment_intersections
from parkpilot.world.agents import AgentState
from parkpilot.world.model import Feature, FeatureKind, PaintedLine, World


@dataclass(frozen=True, slots=True)
class LineObservation:
    line_id: str
    """Data association is simulated: the observation carries the painted line's identity."""
    a: tuple[float, float]
    b: tuple[float, float]


@dataclass(frozen=True, slots=True)
class FeatureObservation:
    kind: FeatureKind
    label: str
    position: tuple[float, float]


@dataclass(frozen=True, slots=True)
class CueObservation:
    """A visual intent cue on a detected agent (reverse lights of a car backing out)."""

    position: tuple[float, float]
    reverse_lights: bool


@dataclass(slots=True)
class SensorFrame:
    t: float
    ego: Pose
    origins: FloatArray
    """Ray origins (R, 2)."""
    directions: FloatArray
    """Unit ray directions (R, 2)."""
    ranges: FloatArray
    """Measured range per ray (R,); equals ``max_ranges`` where nothing was returned."""
    max_ranges: FloatArray
    hits: NDArray[np.bool_]
    """True where the ray returned a surface."""
    valid: NDArray[np.bool_]
    """False where depth estimation failed (dropout): no information, not free space."""
    noise_sigma: float
    """Depth noise scale this frame (m at 10 m range); drives uncertainty-aware margins."""
    lighting: float
    ground_min: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Per ray: horizontal distance from the lens at which the ground is visible. Closer
    ground is hidden by the hood or the vertical field of view: no free-space evidence."""
    ray_sigma: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Expected depth noise per ray at its measured range (m). Known from the camera's
    calibration and resolution class and the lighting, not from ground truth."""
    lines: list[LineObservation] = field(default_factory=list)
    features: list[FeatureObservation] = field(default_factory=list)
    cues: list[CueObservation] = field(default_factory=list)
    truth_phantom: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """Ground truth: which hits are false positives (metrics/debug only)."""
    hit_low: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """Per ray: the returned point is near the ground (stereo depth gives point height),
    i.e. a low object such as a curb or bollard rather than a car, wall or person."""
    hit_height: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Per ray: height of the object the returned point belongs to (vision depth gives 3D
    points; 0 for misses and false positives)."""

    @property
    def hit_points(self) -> FloatArray:
        pts = self.origins + self.directions * self.ranges[:, None]
        return np.asarray(pts[self.hits])


@dataclass(frozen=True, slots=True)
class _Segments:
    a: FloatArray
    b: FloatArray
    low: NDArray[np.bool_]
    height: FloatArray
    agent: NDArray[np.int64]
    """Index into the agent list, or -1 for static obstacles."""


AGENT_HEIGHT = {"pedestrian": 1.7, "cart": 1.0, "car": 1.5}
"""Ground-truth heights of dynamic agents (m)."""


def body_exit(
    origin: FloatArray, dirs: FloatArray, vehicle: VehicleConfig
) -> tuple[FloatArray, FloatArray]:
    """Where sight lines from a lens inside the body cross the body outline.

    ``origin`` (2,) and ``dirs`` (N, 2) are in the vehicle frame. Returns the horizontal
    distance to the crossing and the height of the body edge there (hood nose ahead,
    beltline at the sides, rear deck behind). Lenses on the body surface get distance 0.
    """
    v = vehicle
    front = v.length - v.rear_overhang - v.hood_setback
    rear = -v.rear_overhang
    half = v.width / 2
    dx, dy = dirs[:, 0], dirs[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(
            dx > 1e-9,
            (front - origin[0]) / dx,
            np.where(dx < -1e-9, (rear - origin[0]) / dx, np.inf),
        )
        ty = np.where(np.abs(dy) > 1e-9, (half - np.sign(dy) * origin[1]) / np.abs(dy), np.inf)
    tx = np.maximum(tx, 0.0)
    ty = np.maximum(ty, 0.0)
    side = ty < tx
    dist = np.where(side, ty, tx)
    height = np.where(side, v.beltline_height, np.where(dx > 0, v.hood_edge_height, v.deck_height))
    return np.asarray(dist), np.asarray(height)


@dataclass(frozen=True, slots=True)
class SightModel:
    """Per-ray vertical visibility: the lowest visible height as a function of distance."""

    height: FloatArray
    """Lens height per ray (m)."""
    tan_dep: FloatArray
    """Tangent of the steepest sight line in the vertical field of view."""
    edge_dist: FloatArray
    """Horizontal distance to the occluding body edge (inf: no body occlusion)."""
    edge_height: FloatArray

    def threshold(self, t: FloatArray) -> FloatArray:
        """Minimum visible height at horizontal distance ``t`` along each ray (broadcasts
        over a trailing axis of ``t``)."""
        h = self.height[..., None] if t.ndim > self.height.ndim else self.height
        tan = self.tan_dep[..., None] if t.ndim > self.height.ndim else self.tan_dep
        ed = self.edge_dist[..., None] if t.ndim > self.height.ndim else self.edge_dist
        eh = self.edge_height[..., None] if t.ndim > self.height.ndim else self.edge_height
        fov = h - t * tan
        with np.errstate(divide="ignore", invalid="ignore"):
            occ = np.where(np.isfinite(ed) & (ed > 1e-6), h - (h - eh) * t / ed, -np.inf)
        return np.asarray(np.maximum(np.maximum(fov, occ), 0.0))

    @property
    def ground_min(self) -> FloatArray:
        """Horizontal distance from the lens at which the ground itself becomes visible."""
        by_fov = self.height / np.maximum(self.tan_dep, 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            by_edge = np.where(
                np.isfinite(self.edge_dist) & (self.edge_dist > 1e-6),
                np.where(
                    self.height > self.edge_height,
                    self.edge_dist * self.height / (self.height - self.edge_height),
                    np.inf,
                ),
                0.0,
            )
        return np.asarray(np.maximum(by_fov, by_edge))


def sight_model(
    cams: tuple[CameraConfig, ...],
    cam_idx: NDArray[np.int64],
    local_dirs: FloatArray,
    vehicle: VehicleConfig,
) -> SightModel:
    """Sight model for rays (or arbitrary directions) ``local_dirs`` from cameras ``cam_idx``."""
    n = len(cam_idx)
    height = np.empty(n)
    tan_dep = np.empty(n)
    edge_dist = np.full(n, np.inf)
    edge_height = np.zeros(n)
    for ci, cam in enumerate(cams):
        sel = cam_idx == ci
        if not sel.any():
            continue
        height[sel] = cam.height
        tan_dep[sel] = math.tan(cam.max_depression)
        if cam.body_occluded:
            d, e = body_exit(np.array([cam.x, cam.y]), local_dirs[sel], vehicle)
            edge_dist[sel] = d
            edge_height[sel] = e
    return SightModel(height, tan_dep, edge_dist, edge_height)


class CameraRig:
    """Simulates every camera on the vehicle for one perception frame."""

    def __init__(self, sensor: SensorConfig, vehicle: VehicleConfig) -> None:
        self.cfg = sensor
        self.vehicle = vehicle
        origins, yaws, ranges, scales, cam_idx = [], [], [], [], []
        self.cameras = sensor.rig_cameras
        for ci, cam in enumerate(self.cameras):
            n = max(2, int(cam.fov / sensor.ray_resolution) + 1)
            for a in np.linspace(-cam.fov / 2, cam.fov / 2, n):
                origins.append((cam.x, cam.y))
                yaws.append(cam.yaw + a)
                ranges.append(cam.max_range)
                scales.append(cam.pixel_scale)
                cam_idx.append(ci)
        self._local_origins = np.array(origins, dtype=np.float64)
        self._local_yaws = np.array(yaws, dtype=np.float64)
        self._base_ranges = np.array(ranges, dtype=np.float64)
        self._pixel_scale = np.array(scales, dtype=np.float64)
        self.ray_camera = np.array(cam_idx, dtype=np.int64)
        """Index into :attr:`cameras` for every ray."""
        self._cams = [(np.array([c.x, c.y]), c.yaw, c.fov) for c in self.cameras]
        self._body_cx = vehicle.length / 2 - vehicle.rear_overhang
        local_dirs = np.stack([np.cos(self._local_yaws), np.sin(self._local_yaws)], axis=1)
        self.sight = sight_model(self.cameras, self.ray_camera, local_dirs, vehicle)
        self.ground_min = self.sight.ground_min
        """Per ray: horizontal distance from the lens where the ground becomes visible."""

    def _lighting_scale(self, lighting: float) -> tuple[float, float, float]:
        c = self.cfg
        dark = 1.0 - lighting
        noise_gain = 1.0 + c.night_noise_gain * dark
        range_scale = c.night_range_factor + (1.0 - c.night_range_factor) * lighting
        dropout = c.dropout + c.night_dropout * dark
        return noise_gain, range_scale, dropout

    def _segments(
        self, world: World, agents: list[AgentState], ego: Pose, reach: float
    ) -> _Segments:
        a_list, b_list, low_list, h_list, ag_list = [], [], [], [], []
        low_h = self.cfg.low_height
        polys: list[tuple[FloatArray, float, bool, int]] = [
            (o.polygon, o.height, o.is_low or o.height < low_h, -1) for o in world.obstacles
        ]
        polys += [
            (ag.polygon(), AGENT_HEIGHT.get(ag.spec.kind, 1.5), False, i)
            for i, ag in enumerate(agents)
        ]
        for poly, height, low, idx in polys:
            center = poly.mean(axis=0)
            radius = float(np.max(np.linalg.norm(poly - center, axis=1)))
            if math.hypot(center[0] - ego.x, center[1] - ego.y) - radius > reach:
                continue
            a_list.append(poly)
            b_list.append(np.roll(poly, -1, axis=0))
            low_list.append(np.full(len(poly), low))
            h_list.append(np.full(len(poly), height))
            ag_list.append(np.full(len(poly), idx))
        if not a_list:
            z = np.zeros((0, 2))
            return _Segments(
                z, z, np.zeros(0, dtype=bool), np.zeros(0), np.zeros(0, dtype=np.int64)
            )
        return _Segments(
            np.concatenate(a_list),
            np.concatenate(b_list),
            np.concatenate(low_list),
            np.concatenate(h_list),
            np.concatenate(ag_list).astype(np.int64),
        )

    def _body_distance(self, ego: Pose, points: FloatArray) -> FloatArray:
        """Distance from world points (..., 2) to the ego body rectangle."""
        local = (points - ego.xy) @ ego.rotation()
        dx = np.maximum(np.abs(local[..., 0] - self._body_cx) - self.vehicle.length / 2, 0.0)
        dy = np.maximum(np.abs(local[..., 1]) - self.vehicle.width / 2, 0.0)
        return np.asarray(np.hypot(dx, dy))

    def sense(
        self,
        t: float,
        ego: Pose,
        world: World,
        agents: list[AgentState],
        rng: np.random.Generator,
    ) -> SensorFrame:
        c = self.cfg
        noise_gain, range_scale, dropout = self._lighting_scale(world.lighting)
        origins = ego.to_world(self._local_origins)
        yaws = self._local_yaws + ego.theta
        dirs = np.stack([np.cos(yaws), np.sin(yaws)], axis=1)
        max_ranges = self._base_ranges * range_scale
        segs = self._segments(world, agents, ego, float(max_ranges.max()) + 1.0)
        t_mat = segment_intersections(origins, dirs, segs.a, segs.b)  # (R, S)
        if t_mat.shape[1]:
            # Hidden below the sight line (hood, beltline, vertical field of view).
            thr = self.sight.threshold(np.where(np.isfinite(t_mat), t_mat, 1e3))
            hidden = segs.height[None, :] <= thr
            t_mat = np.where(hidden, np.inf, t_mat)
            first = np.argmin(t_mat, axis=1)
            true_range = t_mat[np.arange(len(t_mat)), first]
        else:
            first = np.zeros(len(origins), dtype=np.int64)
            true_range = np.full(len(origins), np.inf)
        valid = rng.random(len(origins)) >= dropout
        hits = (true_range <= max_ranges) & valid
        sigma = (
            (c.range_noise_base + c.range_noise_per_m * np.where(hits, true_range, 0.0))
            * noise_gain
            * self._pixel_scale
        )
        measured = np.where(hits, true_range + rng.normal(0.0, 1.0, len(hits)) * sigma, max_ranges)
        measured = np.clip(measured, 0.05, max_ranges)
        phantom = np.zeros(len(hits), dtype=bool)
        measured, hits, phantom = self._inject_false_positives(
            world, origins, dirs, measured, hits, phantom, max_ranges, rng
        )
        expected_sigma = (
            (c.range_noise_base + c.range_noise_per_m * measured) * noise_gain * self._pixel_scale
        )
        frame = SensorFrame(
            ray_sigma=expected_sigma,
            t=t,
            ego=ego,
            origins=origins,
            directions=dirs,
            ranges=measured,
            max_ranges=max_ranges,
            hits=hits,
            valid=valid | hits,
            noise_sigma=(c.range_noise_base + c.range_noise_per_m * 10.0) * noise_gain,
            lighting=world.lighting,
            truth_phantom=phantom,
            hit_low=(segs.low[first] if len(segs.low) else np.zeros(len(hits), dtype=bool))
            & hits
            & ~phantom,
            hit_height=np.where(
                hits & ~phantom,
                segs.height[first] if len(segs.height) else 0.0,
                0.0,
            ),
            ground_min=self.ground_min,
        )
        if len(segs.agent):
            ray_agent = np.where(hits & ~phantom, segs.agent[first], -1)
            pts = frame.hit_points
            hit_agent = ray_agent[hits]
            for i in sorted({int(v) for v in ray_agent if v >= 0}):
                centroid = pts[hit_agent == i].mean(axis=0)
                frame.cues.append(
                    CueObservation(
                        (float(centroid[0]), float(centroid[1])), agents[i].reverse_lights
                    )
                )
        self._observe_semantics(frame, ego, world, segs, rng)
        return frame

    def _inject_false_positives(
        self,
        world: World,
        origins: FloatArray,
        dirs: FloatArray,
        measured: FloatArray,
        hits: NDArray[np.bool_],
        phantom: NDArray[np.bool_],
        max_ranges: FloatArray,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, NDArray[np.bool_], NDArray[np.bool_]]:
        measured, hits, phantom = measured.copy(), hits.copy(), phantom.copy()
        sources: list[tuple[FloatArray, float]] = []
        for ph in world.phantoms:
            if rng.random() < ph.rate:
                ang = rng.uniform(0, 2 * math.pi)
                r = ph.radius * math.sqrt(rng.random())
                sources.append(
                    (np.array(ph.position) + r * np.array([math.cos(ang), math.sin(ang)]), 0.0)
                )
        if rng.random() < self.cfg.clutter_rate:
            k = int(rng.integers(len(origins)))
            sources.append((origins[k] + dirs[k] * rng.uniform(2.0, float(max_ranges[k])), 0.0))
        for point, _ in sources:
            rel = point - origins
            dist = np.linalg.norm(rel, axis=1)
            along = np.einsum("ij,ij->i", rel, dirs)
            perp = np.abs(rel[:, 0] * dirs[:, 1] - rel[:, 1] * dirs[:, 0])
            cand = (along > 0) & (perp < 0.25) & (dist < max_ranges) & (dist < measured)
            for k in np.flatnonzero(cand)[:4]:
                measured[k] = dist[k]
                hits[k] = True
                phantom[k] = True
        return measured, hits, phantom

    def _visible(
        self, ego: Pose, points: FloatArray, segs: _Segments, max_range: float
    ) -> NDArray[np.bool_]:
        """Line-of-sight test from any camera to each point (tall obstacles occlude)."""
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        vis = np.zeros(len(points), dtype=bool)
        tall_a = segs.a[~segs.low]
        tall_b = segs.b[~segs.low]
        for cam_xy, yaw, fov in self._cams:
            origin = ego.to_world(cam_xy[None, :])[0]
            rel = points - origin
            dist = np.linalg.norm(rel, axis=1)
            bearing = np.arctan2(rel[:, 1], rel[:, 0]) - (ego.theta + yaw)
            bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
            ok = (np.abs(bearing) <= fov / 2) & (dist <= max_range) & (dist > 0.5)
            if not ok.any():
                continue
            idx = np.flatnonzero(ok)
            dirs = rel[idx] / dist[idx, None]
            tm = segment_intersections(
                np.repeat(origin[None, :], len(idx), 0), dirs, tall_a, tall_b
            )
            nearest = tm.min(axis=1) if tm.shape[1] else np.full(len(idx), np.inf)
            vis[idx[nearest >= dist[idx] - 0.3]] = True
        return vis

    def _observe_semantics(
        self, frame: SensorFrame, ego: Pose, world: World, segs: _Segments, rng: np.random.Generator
    ) -> None:
        c = self.cfg
        rng_scale = c.night_range_factor + (1.0 - c.night_range_factor) * world.lighting
        feat_range = c.feature_range * rng_scale
        visible_lines: list[PaintedLine] = [ln for ln in world.lines if ln.visible]
        if visible_lines:
            mids = np.array(
                [[(ln.a[0] + ln.b[0]) / 2, (ln.a[1] + ln.b[1]) / 2] for ln in visible_lines]
            )
            vis = self._visible(ego, mids, segs, feat_range * 1.3)
            for ln, v in zip(visible_lines, vis, strict=True):
                if v and rng.random() < 0.9:
                    na = rng.normal(0.0, c.line_noise, 2)
                    nb = rng.normal(0.0, c.line_noise, 2)
                    frame.lines.append(
                        LineObservation(
                            ln.id,
                            (ln.a[0] + float(na[0]), ln.a[1] + float(na[1])),
                            (ln.b[0] + float(nb[0]), ln.b[1] + float(nb[1])),
                        )
                    )
        feats: list[Feature] = world.features
        if feats:
            pos = np.array([f.position for f in feats])
            vis = self._visible(ego, pos, segs, feat_range)
            dist = np.linalg.norm(pos - ego.xy, axis=1)
            for f, v, d in zip(feats, vis, dist, strict=True):
                if not v:
                    continue
                p = c.feature_read_prob * (1.0 - 0.5 * d / feat_range)
                if f.kind in (
                    FeatureKind.PAINT_SYMBOL,
                    FeatureKind.HATCHING,
                    FeatureKind.CURB_PAINT,
                ):
                    p -= c.paint_night_penalty * (1.0 - world.lighting)
                if rng.random() < p:
                    jitter = rng.normal(0.0, 0.1, 2)
                    frame.features.append(
                        FeatureObservation(
                            f.kind,
                            f.label,
                            (f.position[0] + float(jitter[0]), f.position[1] + float(jitter[1])),
                        )
                    )
