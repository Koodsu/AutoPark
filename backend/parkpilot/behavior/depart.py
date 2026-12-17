"""Depart mission: wake up parked and leave the spot without driving into what the cameras
cannot see (cold start).

States: WAKE -> VERIFY -> (REVEAL -> VERIFY)* -> DEPART -> DEPARTED, or HANDBACK with a
reason that names the unverified region.

* **Unknown is not free.** Near-field cells that neither the cameras nor the restored
  parked map vouch for are UNKNOWN (:meth:`OccupancyGrid.unknown_near`). The collision
  checker used for planning *and* by the safety supervisor treats them as blocked for the
  body, so the car never moves its body onto ground nobody has verified.
* **Active perception.** If the intended way out crosses UNKNOWN cells, the car picks a
  short reveal maneuver (straight or full-lock, forward or reverse) that only drives over
  verified cells and maximises the number of those UNKNOWN cells its cameras would see
  from the end pose (ray-cast against the camera sight model and the occupied cells),
  minus a cost per metre. It drives it slowly, lets perception settle, and re-plans.
* **Handback with a reason.** If nothing can be revealed and no path through verified
  ground exists, it hands back and says where to look ("Can't verify the area ahead of the
  front bumper — check for low objects before driving").

Only perception output and the car's own calibration (camera mounts) are used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from parkpilot.behavior.driving import Driver
from parkpilot.behavior.machine import clearance_readouts
from parkpilot.behavior.types import (
    TERMINAL,
    Abort,
    AutonomyCommand,
    ControlOutput,
    DriveState,
    Telemetry,
    Transition,
)
from parkpilot.core.config import ParkPilotConfig
from parkpilot.core.geometry import FloatArray, Pose
from parkpilot.core.units import angle_diff
from parkpilot.perception.camera import CameraRig
from parkpilot.perception.grid import edt_capped
from parkpilot.perception.pipeline import PerceptionOutput
from parkpilot.planning.collision import CollisionChecker
from parkpilot.planning.hybrid_astar import HybridAStar, Path
from parkpilot.safety.supervisor import SafetyDecision, SafetySupervisor
from parkpilot.vehicle.model import VehicleModel, VehicleState


@dataclass(frozen=True, slots=True)
class Reveal:
    path: Path
    gain: int
    """UNKNOWN cells on the intended way out that the cameras would see from the end."""
    score: float
    description: str


def describe_region(cells: FloatArray, ego: Pose, vehicle: VehicleModel) -> str:
    """Plain-language location of ``cells`` relative to the car body."""
    v = vehicle.config
    if len(cells) == 0:
        return "around the car"
    loc = ego.to_local(cells)
    front_x, rear_x, _half = v.length - v.rear_overhang, -v.rear_overhang, v.width / 2
    votes = {
        "ahead of the front bumper": int(np.sum(loc[:, 0] > front_x)),
        "behind the rear bumper": int(np.sum(loc[:, 0] < rear_x)),
        "left": int(np.sum((loc[:, 0] >= rear_x) & (loc[:, 0] <= front_x) & (loc[:, 1] > 0))),
        "right": int(np.sum((loc[:, 0] >= rear_x) & (loc[:, 0] <= front_x) & (loc[:, 1] < 0))),
    }
    where = max(votes, key=lambda k: votes[k])
    if where in ("left", "right"):
        side = loc[:, 1] > 0 if where == "left" else loc[:, 1] < 0
        xs = loc[side & (loc[:, 0] >= rear_x) & (loc[:, 0] <= front_x), 0]
        mid = float(np.median(xs)) if len(xs) else 0.0
        part = "front wheel" if mid > v.wheelbase * 0.5 else "rear wheel"
        return f"beside the {where} {part}"
    return where


class DepartAutonomy:
    name = "parkpilot"
    persists_memory = True
    """Restores the parked map on wake-up (the baseline does not)."""

    def __init__(
        self,
        config: ParkPilotConfig,
        *,
        exit_pose: Pose,
    ) -> None:
        self.cfg = config
        self.cs = config.cold_start
        self.vehicle = VehicleModel(config.vehicle)
        self.exit = exit_pose
        self.planner = HybridAStar(config.planner, self.vehicle)
        self.wide_planner = HybridAStar(
            config.planner.model_copy(
                update={
                    "max_expansions": config.planner.max_expansions
                    * config.planner.retry_budget_factor,
                    "steer_samples": config.planner.retry_steer_samples,
                }
            ),
            self.vehicle,
        )
        # Threading between UNKNOWN patches near the car needs a finer lattice.
        self.fine_planner = HybridAStar(
            config.planner.model_copy(
                update={
                    "step": 0.5,
                    "xy_resolution": 0.3,
                    "steer_samples": config.planner.retry_steer_samples,
                    "max_expansions": config.planner.max_expansions
                    * config.planner.retry_budget_factor,
                }
            ),
            self.vehicle,
        )
        self.supervisor = SafetySupervisor(config.safety, config.tracker, self.vehicle)
        self.driver = Driver(config.control, config.speed, self.vehicle)
        # Calibration only (mount positions and sight lines), used to predict what a reveal
        # maneuver would let the cameras see.
        self.rig = CameraRig(config.sensor, config.vehicle)
        self.telemetry = Telemetry(state=DriveState.WAKE, reason="waking up: sensing surroundings")
        self._state = DriveState.WAKE
        self._t = 0.0
        self._perc: PerceptionOutput | None = None
        self._frames = 0
        self._woke = False
        self._unknown: NDArray[np.bool_] | None = None
        self._unknown_dist: FloatArray | None = None
        self._unknown_key: tuple[int, float, float, float] | None = None
        self._settle_from = 0
        self._reveals = 0
        self._replans = 0
        self._last_emergency = False

    # ------------------------------------------------------------------ public API
    @property
    def state(self) -> DriveState:
        return self._state

    @property
    def done(self) -> bool:
        return self._state in TERMINAL

    @property
    def settled(self) -> bool:
        return self.done

    def command(self, cmd: AutonomyCommand) -> str:
        if isinstance(cmd, Abort):
            if self._state is not DriveState.HANDBACK:
                self._handback("aborted by the driver")
            return "aborting: stopping and handing back control"
        return "spot selection is not available while leaving a spot"

    def step(
        self, t: float, dt: float, state: VehicleState, perc: PerceptionOutput | None
    ) -> ControlOutput:
        self._t = t
        if perc is not None:
            self._perc = perc
            self._frames += 1
            if not self._woke:
                # The ground under (and touching) the parked body is known free.
                perc.grid.mark_body_free(state.pose, self.cs.contact_strip)
                self._woke = True
            self.telemetry.clearances = clearance_readouts(perc, state.pose, self.vehicle)
            self._refresh_unknown(state.pose)
        if self._perc is None:
            return self.driver.hold(state, dt)
        handler = {
            DriveState.WAKE: self._wake,
            DriveState.VERIFY: self._verify,
            DriveState.REVEAL: self._reveal,
            DriveState.DEPART: self._depart,
            DriveState.DEPARTED: self._hold,
            DriveState.HANDBACK: self._hold,
        }[self._state]
        return handler(state, dt)

    # ------------------------------------------------------------------ helpers
    def _goto(self, dst: DriveState, reason: str) -> None:
        if dst is self._state and reason == self.telemetry.reason:
            return
        self.telemetry.transitions.append(Transition(self._t, self._state, dst, reason))
        self._state = dst
        self.telemetry.state = dst
        self.telemetry.reason = reason

    def _refresh_unknown(self, ego: Pose) -> None:
        assert self._perc is not None
        g = self._perc.grid
        key = (g.version, round(ego.x, 2), round(ego.y, 2), round(ego.theta, 2))
        if key == self._unknown_key:
            return
        self._unknown_key = key
        mask = g.unknown_near(ego, self.cs.near_field)
        self._unknown = mask
        self._unknown_dist = edt_capped(mask, g.res, self.vehicle.circle_radius + 1.0)
        rows, cols = np.nonzero(mask)
        self.telemetry.unknown_cells = g.cell_centers(rows.astype(np.int64), cols.astype(np.int64))

    def _margin(self) -> float:
        assert self._perc is not None
        return self.supervisor.margin(self._perc.noise_sigma)

    def _checker(self, fraction: float = 1.0, guard: bool = True) -> CollisionChecker:
        assert self._perc is not None
        return CollisionChecker(
            self._perc.grid,
            self.vehicle,
            self._margin() * fraction,
            unknown=self._unknown if guard else None,
            unknown_distance=self._unknown_dist if guard else None,
            unknown_margin=self.cs.unknown_margin,
        )

    def _start_checker(self, pose: Pose, guard: bool) -> CollisionChecker:
        """Full margin if the car is clear of it, else the supervisor's reduced margin (a
        car parked close to a wall must still be able to leave)."""
        here = np.array([[pose.x, pose.y, pose.theta]])
        for frac in (1.0, self.cfg.safety.check_margin_fraction, 0.0):
            ch = self._checker(frac, guard)
            if ch.free(here)[0]:
                return ch
        return self._checker(0.0, guard)

    def _plan(self, start: Pose, checker: CollisionChecker) -> Path | None:
        for planner in (self.planner, self.wide_planner, self.fine_planner):
            res = planner.plan(start, self.exit, checker)
            self.telemetry.plans += 1
            if res.success and res.path is not None:
                return res.path
        return None

    def _safety(self, state: VehicleState) -> SafetyDecision:
        assert self._perc is not None
        checker = self._checker(self.cfg.safety.check_margin_fraction)
        here = np.array([[state.pose.x, state.pose.y, state.pose.theta]])
        if not checker.free(here)[0]:
            checker = self._checker(0.0)
        decision = self.supervisor.evaluate(
            state, self.driver.remaining_poses(), self._perc, checker
        )
        self.telemetry.safety = decision
        if decision.emergency and not self._last_emergency:
            self.telemetry.hard_brakes += 1
        self._last_emergency = decision.emergency
        return decision

    def _at_exit(self, pose: Pose) -> bool:
        return (
            pose.distance_to(self.exit) <= self.cs.exit_tolerance
            and abs(angle_diff(pose.theta, self.exit.theta)) <= self.cs.exit_heading_tolerance
        )

    # ------------------------------------------------------------------ states
    def _wake(self, state: VehicleState, dt: float) -> ControlOutput:
        if self._frames >= self.cs.wake_frames:
            self._goto(DriveState.VERIFY, "awake: checking the way out")
        return self.driver.hold(state, dt)

    def _verify(self, state: VehicleState, dt: float) -> ControlOutput:
        if abs(state.speed) > self.cfg.behavior.stop_speed:
            return self.driver.hold(state, dt)
        if self._frames < self._settle_from:
            return self.driver.hold(state, dt)
        assert self._perc is not None
        pose = state.pose
        if self._at_exit(pose):
            self._goto(DriveState.DEPARTED, "out of the spot")
            return self.driver.hold(state, dt)
        plain = self._start_checker(pose, guard=False)
        intended = self._plan(pose, plain)
        if intended is None:
            self._handback("no way out of the spot found", state)
            return self.driver.hold(state, dt)
        guard = self._start_checker(pose, guard=True)
        need = guard.unknown_cells_under(intended.poses)
        g = self._perc.grid
        rows, cols = np.nonzero(need)
        need_pts = g.cell_centers(rows.astype(np.int64), cols.astype(np.int64))
        self.telemetry.unverified_cells = need_pts
        if not need.any():
            self.telemetry.reveal_purpose = None
            return self._start_depart(
                state, dt, intended, guard, "way out verified (cameras and parked map)"
            )
        where = describe_region(need_pts, pose, self.vehicle)
        guarded = self._plan(pose, guard)
        if guarded is not None and self._comparable(guarded, intended):
            return self._start_depart(
                state, dt, guarded, guard, f"leaving on verified ground only (avoiding {where})"
            )
        if self._reveals < self.cs.max_reveals:
            reveal = self._best_reveal(pose, need, guard)
            if reveal is not None:
                self._reveals += 1
                purpose = (
                    f"{reveal.description} to let the cameras see {where} "
                    f"({reveal.gain} unverified cells on the way out)"
                )
                self.telemetry.reveal_purpose = purpose
                self.driver.set_path(reveal.path, guard, abs(state.speed))
                self.telemetry.path = reveal.path
                self._goto(DriveState.REVEAL, f"reveal maneuver: {purpose}")
                return self.driver.hold(state, dt)
        if guarded is not None:
            return self._start_depart(
                state, dt, guarded, guard, f"leaving on verified ground only (avoiding {where})"
            )
        self._handback(f"Can't verify the area {where} — check for low objects before driving")
        return self.driver.hold(state, dt)

    @staticmethod
    def _comparable(guarded: Path, intended: Path) -> bool:
        """A path through verified ground only is taken directly when it is not much
        longer than the intended one and adds at most one gear change."""
        return (
            guarded.length <= intended.length * 1.25 + 2.0
            and guarded.gear_changes <= intended.gear_changes + 1
        )

    def _start_depart(
        self, state: VehicleState, dt: float, path: Path, checker: CollisionChecker, why: str
    ) -> ControlOutput:
        self.driver.set_path(path, checker, abs(state.speed))
        self.telemetry.path = path
        self._goto(DriveState.DEPART, why)
        return self.driver.hold(state, dt)

    def _reveal(self, state: VehicleState, dt: float) -> ControlOutput:
        decision = self._safety(state)
        limit = min(decision.speed_limit, self.cs.reveal_speed)
        blocked = decision.blocked_at is not None and decision.blocked_at < 0.3
        res = self.driver.step(state, dt, 0.0 if blocked else limit, decision.emergency)
        if (res.path_done or blocked) and abs(state.speed) < self.cfg.behavior.stop_speed:
            self.driver.clear()
            self._settle_from = self._frames + self.cs.settle_frames
            self._goto(
                DriveState.VERIFY,
                "reveal done: looking again" if not blocked else "reveal stopped: looking again",
            )
            return self.driver.hold(state, dt)
        return res.control

    def _depart(self, state: VehicleState, dt: float) -> ControlOutput:
        if self._at_exit(state.pose):
            self.driver.clear()
            self._goto(DriveState.DEPARTED, "out of the spot")
            return self.driver.hold(state, dt)
        decision = self._safety(state)
        if decision.yield_kind is not None:
            self.telemetry.reason = f"waiting: {decision.reason}"
            return self.driver.step(state, dt, 0.0, decision.emergency).control
        limit = min(decision.speed_limit, self.cs.depart_speed)
        blocked = decision.blocked_at is not None and decision.blocked_at < 1.2
        res = self.driver.step(state, dt, limit, decision.emergency)
        stopped = abs(state.speed) < self.cfg.behavior.stop_speed
        if (blocked or res.path_done) and stopped:
            self.driver.clear()
            self._replans += 1
            if self._replans > self.cfg.behavior.max_replans_per_spot * 2:
                self._handback("could not find a verified way out after several attempts")
                return self.driver.hold(state, dt)
            self._settle_from = self._frames + self.cs.settle_frames
            why = "path ahead not verified: checking again" if blocked else "re-checking"
            self._goto(DriveState.VERIFY, why)
            return self.driver.hold(state, dt)
        return res.control

    def _handback(self, why: str, state: VehicleState | None = None) -> None:
        del state
        self.telemetry.handback_reason = why
        self.driver.clear()
        self._goto(DriveState.HANDBACK, f"handing back control: {why}")

    def _hold(self, state: VehicleState, dt: float) -> ControlOutput:
        return self.driver.hold(state, dt)

    # ------------------------------------------------------------------ active perception
    def _primitives(self, pose: Pose) -> list[tuple[Path, str]]:
        """Straight and full-lock arcs, forward and reverse, of the configured lengths."""
        out: list[tuple[Path, str]] = []
        kmax = 1.0 / (self.vehicle.min_turn_radius * 1.05)
        step = 0.1
        for gear in (-1, 1):
            for kappa, turn in ((0.0, "straight"), (kmax, "left"), (-kmax, "right")):
                for d in self.cs.reveal_distances:
                    n = max(2, math.ceil(d / step) + 1)
                    s = np.linspace(0.0, d, n) * gear
                    if kappa == 0.0:
                        th = np.full(n, pose.theta)
                        x = pose.x + s * math.cos(pose.theta)
                        y = pose.y + s * math.sin(pose.theta)
                    else:
                        th = pose.theta + kappa * s
                        x = pose.x + (np.sin(th) - math.sin(pose.theta)) / kappa
                        y = pose.y - (np.cos(th) - math.cos(pose.theta)) / kappa
                    poses = np.stack([x, y, th], axis=1)
                    word = "reverse" if gear < 0 else "creep forward"
                    how = "straight" if turn == "straight" else f"steering {turn}"
                    out.append(
                        (
                            Path(poses, np.full(n, float(gear)), cost=d),
                            f"{word} {d:.1f} m {how}",
                        )
                    )
        return out

    def predicted_visible(self, pose: Pose) -> NDArray[np.bool_]:
        """Grid cells whose ground the cameras would see from ``pose``: beyond each ray's
        ground-visibility distance, within range and in front of the first occupied cell."""
        assert self._perc is not None
        g = self._perc.grid
        rig = self.rig
        origins = pose.to_world(rig._local_origins)
        yaws = rig._local_yaws + pose.theta
        dirs = np.stack([np.cos(yaws), np.sin(yaws)], axis=1)
        reach = float(rig.ground_min.max()) + self.cs.near_field + self.vehicle.config.length
        step = g.res * 0.5
        s = np.arange(0.0, reach, step)
        pts = origins[:, None, :] + dirs[:, None, :] * s[None, :, None]
        rows, cols = g.to_cells(pts)
        ok = g.in_bounds(rows, cols)
        occ = np.ones(rows.shape, dtype=bool)
        occmap = g.occupied()
        occ[ok] = occmap[rows[ok], cols[ok]]
        blocked = np.cumsum(occ, axis=1) > 0
        ranges = rig._base_ranges
        vis = (
            ~blocked
            & ok
            & (s[None, :] >= rig.ground_min[:, None])
            & (s[None, :] <= np.minimum(ranges, self.cfg.grid.free_trust_range)[:, None])
        )
        out = np.zeros(g.logodds.shape, dtype=bool)
        out[rows[vis], cols[vis]] = True
        return out

    def _best_reveal(
        self, pose: Pose, need: NDArray[np.bool_], guard: CollisionChecker
    ) -> Reveal | None:
        best: Reveal | None = None
        for path, desc in self._primitives(pose):
            if not guard.path_free(path.poses[1:]):
                continue
            end = path.end
            gain = int(np.sum(need & self.predicted_visible(end)))
            if gain < 1:
                continue
            score = gain - self.cs.reveal_length_cost * path.cost
            if best is None or score > best.score:
                best = Reveal(path, gain, score, desc)
        return best
