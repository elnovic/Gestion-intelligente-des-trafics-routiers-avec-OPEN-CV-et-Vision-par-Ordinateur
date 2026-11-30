import numpy as np
from vision.geometry.calibration import GroundCalibration
from vision.tracking.track_store import TrackStore
from vision.types import Detection


def _cal():
    img = [[0, 0], [100, 0], [100, 100], [0, 100]]
    world = [[0, 0], [10, 0], [10, 10], [0, 10]]          # 10 px = 1 m
    return GroundCalibration.compute(img, world)


def test_speed_estimate_known_motion():
    st = TrackStore()
    st.set_calibration(_cal())
    v_ms = 50 / 3.6
    for i in range(30):
        t = i / 7.5
        y = 900 - v_ms * t * 10 + np.random.default_rng(i).normal(0, 0.8)
        st.update([Detection((45, y - 40, 55, y), "car", 0.9, 1)], t)
    assert abs(st.tracks[1].speed_kmh - 50) < 1.5


def test_jump_resets_track_and_majority_class():
    st = TrackStore()
    st.set_calibration(_cal())
    for i in range(10):
        st.update([Detection((0, 0, 10, 100 + i), "truck" if i % 3 else "car", 0.9, 7)], i / 10)
    assert st.tracks[7].cls == "truck"
    st.update([Detection((0, 0, 10, 5000), "car", 0.9, 7)], 1.0)   # 490 m en 0,1 s : discontinuité
    assert len(st.tracks[7].points) == 1 and st.tracks[7].speed_kmh is None


def test_stale_tracks_forgotten_before_association():
    st = TrackStore(forget_after_s=2.0)
    st.update([Detection((0, 0, 10, 10), "car", 0.9, 3)], 0.0)
    st.update([Detection((0, 0, 10, 10), "car", 0.9, 3)], 10.0)
    assert len(st.tracks[3].points) == 1 and len(st.finished) == 1
