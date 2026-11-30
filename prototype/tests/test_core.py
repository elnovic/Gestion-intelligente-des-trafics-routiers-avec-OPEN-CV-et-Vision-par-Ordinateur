import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.analytics import CountingLine, LaneZone, SpeedEstimator, segments_intersect  # noqa
from traffic.signal_control import Phase, SignalController  # noqa
from traffic.tracking import IoUTracker, iou_matrix  # noqa
from traffic.types import Detection  # noqa


def box(cx, cy, w=40, h=20):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


# ------------------------------------------------------------------ géométrie
def test_iou():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def test_crossing_point_exactly_on_line_counts_once():
    q1, q2 = (100, 0), (100, 50)
    for path in ([(103, 25), (100, 25), (97, 25)],        # s'arrête pile sur la ligne
                 [(97, 25), (100, 25), (103, 25)],        # sens inverse
                 [(103, 25), (100, 25), (100, 25), (97, 25)]):
        hits = sum(segments_intersect(a, b, q1, q2) for a, b in zip(path, path[1:]))
        assert hits == 1, path
    assert segments_intersect((103, 25), (97, 25), q1, q2) is True
    assert segments_intersect((103, 80), (97, 80), q1, q2) is False    # hors du segment


# ------------------------------------------------------------------ suivi + comptage
def simulate_cars(n_frames=80, fps=25):
    """Deux voitures en sens opposés sur deux voies, 1 px = 0,1 m."""
    tr = IoUTracker(min_hits=2)
    line = CountingLine("L", (300, 0), (300, 200), anchor="center")
    sp = SpeedEstimator(px_per_meter=10, anchor="center", window_s=0.5)
    for k in range(n_frames):
        t = k / fps
        dets = [Detection(box(100 + 5 * k, 50)), Detection(box(500 - 6 * k, 150))]
        tracks = tr.update(dets, t)
        sp.update(tracks)
        line.update(tracks)
    return tr, line


def test_tracker_keeps_ids_and_line_counts_both_directions():
    tr, line = simulate_cars()
    assert {t.id for t in tr.tracks} == {1, 2}
    assert line.total == 2
    assert line.by_dir["positive"] == 1 and line.by_dir["negative"] == 1


def test_speed_estimate():
    tr, _ = simulate_cars()
    speeds = sorted(round(t.speed_kmh) for t in tr.tracks)
    # 5 px/frame * 25 fps / 10 px/m = 12.5 m/s = 45 km/h ; 6 px -> 54 km/h
    assert speeds == [45, 54]


def test_tracker_survives_short_occlusion():
    tr = IoUTracker(min_hits=1, max_misses=5)
    for k in range(30):
        dets = [] if 10 <= k < 13 else [Detection(box(100 + 4 * k, 50))]
        tr.update(dets, k / 25)
    assert len(tr.tracks) == 1 and tr.tracks[0].id == 1


# ------------------------------------------------------------------ zones
def test_zone_count_and_occupancy():
    z = LaneZone("Z", [[0, 0], [200, 0], [200, 50], [0, 50]], anchor="center", ema=1.0)
    tr = IoUTracker(min_hits=1)
    tracks = tr.update([Detection(np.array([10, 10, 60, 40], float)),
                        Detection(np.array([300, 10, 350, 40], float))], 0.0)
    z.update(tracks, (100, 400, 3))
    assert z.count == 1
    assert z.occupancy == pytest.approx(50 * 30 / (200 * 50), rel=0.05)


# ------------------------------------------------------------------ feux
def ctrl(mode="adaptive"):
    return SignalController([Phase("A", ["a"], min_green=5, max_green=30, fixed_green=10),
                             Phase("B", ["b"], min_green=5, max_green=30, fixed_green=10)],
                            mode=mode, yellow=2, all_red=1)


def run(c, demand_fn, seconds, dt=0.5):
    t, seq = 0.0, []
    while t < seconds:
        st = c.update(t, demand_fn(t))
        if not seq or seq[-1] != (st["phase"], st["state"]):
            seq.append((st["phase"], st["state"]))
        t += dt
    return seq


def test_rest_in_green_when_no_other_demand():
    c = ctrl()
    run(c, lambda t: {"a": 3, "b": 0}, 120)
    assert c.phases[c.current].name == "A" and c.state == "green" and not c.log


def test_gap_out_switches_early():
    c = ctrl()
    run(c, lambda t: {"a": 0, "b": 4}, 20)
    assert c.log and c.log[0]["reason"].startswith("gap-out")
    assert c.log[0]["green_s"] == pytest.approx(5, abs=0.6)   # dès le vert minimum


def test_max_green_respected_and_sequence_safe():
    c = ctrl()
    seq = run(c, lambda t: {"a": 10, "b": 10}, 200)
    assert all(e["green_s"] <= 30.5 for e in c.log)
    # vert -> jaune -> rouge intégral -> vert (jamais vert -> vert directement)
    for (p1, s1), (p2, s2) in zip(seq, seq[1:]):
        assert (s1, s2) in {("green", "yellow"), ("yellow", "all_red"), ("all_red", "green")}


def test_fixed_mode_cycles():
    c = ctrl("fixed")
    run(c, lambda t: {"a": 0, "b": 0}, 60)
    assert len(c.log) >= 3 and all(abs(e["green_s"] - 10) < 0.6 for e in c.log)
