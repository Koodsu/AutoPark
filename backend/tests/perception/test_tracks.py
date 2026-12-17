import numpy as np

from parkpilot.core.config import TrackerConfig
from parkpilot.perception.camera import CueObservation
from parkpilot.perception.tracks import Tracker, cluster_points

CFG = TrackerConfig()


def _blob(x: float, y: float, n: int = 6) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + 0.2 * np.cos(ang), y + 0.2 * np.sin(ang)], axis=1)


def test_clustering_separates_far_blobs() -> None:
    pts = np.vstack([_blob(0, 0), _blob(5, 0), _blob(5.3, 0.1)])
    groups = cluster_points(pts, 0.6)
    assert sorted(len(g) for g in groups) == [6, 12]
    assert cluster_points(np.zeros((0, 2)), 0.6) == []


def test_persistence_filter_confirms_only_after_n_frames() -> None:
    tr = Tracker(CFG)
    for k in range(CFG.confirm_frames - 1):
        tr.update(0.1 * k, _blob(5, 0), [])
        assert tr.confirmed() == []
    tr.update(0.1 * CFG.confirm_frames, _blob(5, 0), [])
    assert len(tr.confirmed()) == 1


def test_flicker_never_confirms() -> None:
    tr = Tracker(CFG)
    for k in range(20):
        pts = _blob(5, 0) if k % 2 == 0 else np.zeros((0, 2))
        tr.update(0.1 * k, pts, [])
        assert tr.confirmed() == []


def test_moving_track_velocity_and_mask() -> None:
    tr = Tracker(CFG)
    mask = np.zeros(0, dtype=bool)
    for k in range(15):
        pts = _blob(0.15 * k, 0)
        mask = tr.update(0.1 * k, pts, [], np.ones(len(pts), dtype=bool))
    track = tr.confirmed()[0]
    assert abs(track.velocity[0] - 1.5) < 0.3
    assert track.is_dynamic(CFG)
    assert mask.all()


def test_reverse_light_cue_attaches_and_big_clusters_ignored() -> None:
    tr = Tracker(CFG)
    wall = np.stack([np.linspace(0, 20, 100), np.full(100, 5.0)], axis=1)
    cue = CueObservation((3.0, 0.0), True)
    for k in range(4):
        tr.update(0.1 * k, np.vstack([_blob(3, 0), wall]), [cue])
    assert len(tr.tracks) == 1
    assert tr.tracks[0].reverse_lights
    assert tr.tracks[0].is_dynamic(CFG)


def test_tracks_deleted_after_misses() -> None:
    tr = Tracker(CFG)
    tr.update(0.0, _blob(1, 1), [])
    for k in range(CFG.max_misses + 1):
        tr.update(0.1 * (k + 1), np.zeros((0, 2)), [])
    assert tr.tracks == []


def test_confirmed_track_survives_a_cluster_merge() -> None:
    # A backing car seen obliquely merges with a parked neighbor for a frame: its centroid
    # jumps ~2 m. The track must keep its identity and confirmation (no new, unconfirmed
    # track that would end a yield) and the jump must not become velocity.
    tr = Tracker(CFG)
    for k in range(4):
        tr.update(0.1 * k, _blob(5, 0), [])
    (track,) = tr.confirmed()
    merged = np.vstack([_blob(5, 0), _blob(5.5, 0), _blob(6.0, 0), _blob(6.5, 0), _blob(7, 0)])
    tr.update(0.4, merged, [])
    tr.update(0.5, merged, [])
    assert [t.id for t in tr.confirmed()] == [track.id]
    assert track.speed <= CFG.max_speed
    assert track.speed < 1.0


def test_reverse_light_cue_alone_does_not_latch_a_static_track() -> None:
    tr = Tracker(CFG)
    cue = CueObservation((3.0, 0.0), True)
    for k in range(4):
        tr.update(0.1 * k, _blob(3, 0), [cue])
    assert tr.tracks[0].is_dynamic(CFG)
    for k in range(4, 8):
        tr.update(0.1 * k, _blob(3, 0), [])
    assert not tr.tracks[0].is_dynamic(CFG)


def test_pedestrian_translating_without_free_space_evidence_may_be_moving() -> None:
    # Stepping out between parked cars: no confidently free cells under its hits, but the
    # whole cluster (both edges) moves 1.3 m/s; a static outline revealed by parallax
    # would keep its first-seen edge.
    tr = Tracker(CFG)
    for k in range(10):
        tr.update(0.1 * k, _blob(5.0, 2.0 - 0.13 * k, n=4), [])
    t = tr.tracks[0]
    assert t.free_space_frames == 0
    assert t.may_be_moving(CFG)
    grow = Tracker(CFG)
    for k in range(10):  # a parked car's outline revealing itself: one edge stays put
        pts = np.stack([np.full(5, 5.0), np.linspace(2.0, 2.0 - 0.1 * k, 5)], axis=1)
        grow.update(0.1 * k, pts, [])
    assert not grow.tracks[0].may_be_moving(CFG)


def test_a_mover_that_stands_still_long_enough_becomes_static_again() -> None:
    tr = Tracker(CFG)
    k = 0
    for k in range(12):  # walks 1.2 m into view: proven mover
        tr.update(0.1 * k, _blob(5.0 + 0.1 * k, 0.0), [], np.ones(6, dtype=bool))
    t = tr.tracks[0]
    assert t.is_dynamic(CFG)
    for j in range(1, CFG.unlatch_frames // 2):  # a short pause: still a mover
        tr.update(0.1 * (k + j), _blob(6.1, 0.0), [])
    assert t.is_dynamic(CFG)
    for j in range(CFG.unlatch_frames // 2, CFG.unlatch_frames + 10):
        tr.update(0.1 * (k + j), _blob(6.1, 0.0), [])
    assert not t.is_dynamic(CFG)
