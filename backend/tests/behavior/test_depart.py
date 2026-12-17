"""Depart mission (cold start) end to end, and its building blocks."""

import numpy as np

from parkpilot.behavior.depart import DepartAutonomy, describe_region
from parkpilot.behavior.types import DriveState
from parkpilot.core.config import VehicleConfig
from parkpilot.core.geometry import Pose
from parkpilot.metrics.bench import run_one
from parkpilot.scenarios.loader import load_scenario
from parkpilot.sim.engine import Simulation
from parkpilot.sim.systems import SYSTEMS, system_config
from parkpilot.vehicle.model import VehicleModel


def test_describe_region_names_the_side_of_the_car() -> None:
    veh = VehicleModel(VehicleConfig())
    ego = Pose(0, 0, 0)
    assert describe_region(np.array([[4.3, 0.0]]), ego, veh) == "ahead of the front bumper"
    assert describe_region(np.array([[-1.3, 0.1]]), ego, veh) == "behind the rear bumper"
    assert describe_region(np.array([[3.3, 1.2]]), ego, veh) == "beside the left front wheel"
    assert describe_region(np.array([[0.2, -1.2]]), ego, veh) == "beside the right rear wheel"


def test_pillar_front_parkpilot_departs_without_contact_and_baseline_hits() -> None:
    pp = run_one("wake_pillar_front", "parkpilot", 0)
    assert pp.departed and pp.departure_contacts == 0 and pp.wake_hazards_missed == 0
    base = run_one("wake_pillar_front", "baseline", 0)
    assert base.departure_contacts and base.departure_contacts > 0


def test_memory_lost_without_bumper_camera_reveals_before_driving() -> None:
    m = run_one("wake_memory_lost", "parkpilot", 0)
    assert m.departure_contacts == 0
    assert m.departed or (m.handback and m.handback_reason)
    if m.departed:
        assert m.reveals and m.reveals > 0 and m.verify_distance and m.verify_distance > 0


def test_reveal_prediction_sees_the_front_band_after_reversing() -> None:
    sc = load_scenario("wake_memory_lost")
    sim = Simulation(sc, SYSTEMS["parkpilot"], system_config("parkpilot"), 0)
    for _ in range(4):
        sim.step()
    stack = sim.autonomy
    assert isinstance(stack, DepartAutonomy)
    pose = sim.state.pose
    band = pose.to_world(np.array([[4.2, 0.0], [4.6, 0.3]]))
    rows, cols = sim.perception.grid.to_cells(band)
    assert not stack.predicted_visible(pose)[rows, cols].any()
    back = pose.compose(Pose(-1.5, 0.0, 0.0))
    assert stack.predicted_visible(back)[rows, cols].all()
    assert stack.state in (DriveState.WAKE, DriveState.VERIFY, DriveState.REVEAL)
