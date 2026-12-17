"""Benchmark runner: every scenario x seeds x systems, in parallel processes."""

from __future__ import annotations

import math
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

from parkpilot.core.config import ParkPilotConfig, RigPreset
from parkpilot.metrics.run_metrics import RunMetrics, compute_metrics
from parkpilot.scenarios.loader import list_scenario_ids, load_scenario
from parkpilot.sim.engine import Simulation
from parkpilot.sim.systems import SYSTEMS, system_config

SYSTEM_NAMES = ("parkpilot", "baseline")
RIGS = (RigPreset.HW4_NO_BUMPER.value, RigPreset.HW4_BUMPER.value)


def variant_config(
    system: str, rig: str = RigPreset.HW4_NO_BUMPER.value, sentry: bool = False
) -> ParkPilotConfig:
    """A system's configuration on a camera-rig variant, optionally with sentry mode."""
    cfg = system_config(system)
    cfg = cfg.model_copy(update={"sensor": cfg.sensor.model_copy(update={"rig": RigPreset(rig)})})
    if sentry:
        cfg = cfg.model_copy(
            update={"cold_start": cfg.cold_start.model_copy(update={"sentry": True})}
        )
    return cfg


def run_one(
    scenario_id: str,
    system: str,
    seed: int,
    rig: str = RigPreset.HW4_NO_BUMPER.value,
    sentry: bool = False,
) -> RunMetrics:
    """Run one (scenario, system, seed, rig). Memory-protocol scenarios run two visits."""
    sc = load_scenario(scenario_id)
    cfg = variant_config(system, rig, sentry)
    if not sc.memory_protocol:
        sim = Simulation(sc, SYSTEMS[system], cfg, seed)
        sim.run()
        m = compute_metrics(sim, system)
        m.rig, m.sentry = rig, sentry
        return m
    # Visit 1: the driver overrides; the override is stored as a favorite for this location.
    first = Simulation(sc, SYSTEMS[system], cfg, seed)
    favorites: list[tuple[float, float]] = []
    first.override_listeners.append(lambda x, y: favorites.append((x, y)))
    first.run()
    target = None
    if sc.scripted:
        px, py = sc.scripted[0].position
        target = min(first.world.spots, key=lambda s: math.hypot(s.pose.x - px, s.pose.y - py)).id
    # Visit 2: same lot, no scripted override; only ParkPilot has preference memory.
    second_sc = sc.model_copy(update={"scripted": []})
    remembered = favorites if system == "parkpilot" else []
    second = Simulation(second_sc, SYSTEMS[system], cfg, seed + 1000, remembered=remembered)
    second.run()
    m = compute_metrics(second, system, remembered)
    m.repeat_match = m.parked_spot is not None and m.parked_spot == target
    m.rig, m.sentry = rig, sentry
    return m


def _run_tuple(args: tuple[str, str, int, str, bool]) -> RunMetrics:
    return run_one(*args)


def run_benchmark(
    scenarios: Iterable[str] | None = None,
    seeds: int = 5,
    systems: Iterable[str] = SYSTEM_NAMES,
    workers: int = 4,
    rigs: Iterable[str] = RIGS,
) -> list[RunMetrics]:
    """Every scenario x system x seed on every rig; cold-start scenarios also run once more
    on the first rig with sentry mode on (ParkPilot only: the baseline keeps no map)."""
    ids = list(scenarios) if scenarios else list_scenario_ids()
    rig_list = list(rigs)
    jobs: list[tuple[str, str, int, str, bool]] = [
        (sid, system, seed, rig, False)
        for rig in rig_list
        for sid in ids
        for system in systems
        for seed in range(seeds)
    ]
    if "parkpilot" in systems:
        jobs += [
            (sid, "parkpilot", seed, rig_list[0], True)
            for sid in ids
            if load_scenario(sid).wake is not None
            for seed in range(seeds)
        ]
    if workers <= 1:
        return [run_one(*j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_tuple, jobs, chunksize=1))
