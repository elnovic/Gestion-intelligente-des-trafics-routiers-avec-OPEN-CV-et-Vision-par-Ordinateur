import cv2
import numpy as np
from vision.config import CameraMovedRule, DegradedRule
from vision.scene.scene_monitor import SceneMonitor
from vision.scene.traffic_light import classify_light
from vision.sources.quality import QualityChecker


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 90, np.uint8)
    for _ in range(120):
        x, y = rng.integers(0, 600), rng.integers(0, 330)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(5, 40)), int(y + rng.integers(5, 40))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def test_camera_shift_confirmed_twice():
    ref = _texture()
    sm = SceneMonitor(CameraMovedRule(check_every_s=0.0))
    sm.set_reference(ref)
    assert not sm.check(ref, 1.0)
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 30], [0, 1, 10]]), (640, 360))
    assert not sm.check(shifted, 2.0)            # 1re confirmation
    assert sm.check(shifted, 3.0) and sm.moved   # 2e confirmation


def test_quality_black_and_frozen():
    q = QualityChecker(DegradedRule(frozen_s=10))
    assert not q.check(np.zeros((90, 160, 3), np.uint8), 0).usable
    rng = np.random.default_rng(1)
    q = QualityChecker(DegradedRule(frozen_s=10))
    base = _texture()
    for i in range(20):                          # bruit vivant : jamais figé
        noisy = cv2.add(base, rng.integers(0, 6, base.shape, dtype=np.uint8))
        assert q.check(noisy, i * 0.5).usable
    events = [q.check(base, 10 + i * 0.5) for i in range(40)]
    assert not events[-1].usable and "figée" in events[-1].reasons
    assert sum(1 for r in events if r.degraded_event) == 1


def test_light_colors():
    for color, bgr in (("red", (0, 0, 255)), ("green", (0, 220, 0)), ("yellow", (0, 200, 255))):
        img = np.full((60, 30, 3), 30, np.uint8)
        cv2.circle(img, (15, 30), 9, bgr, -1)
        assert classify_light(img) == color
    assert classify_light(np.full((60, 30, 3), 30, np.uint8)) == "unknown"


def test_fast_mode_frames_identical_with_grab(tmp_path):
    """Sauter les images avec grab() ne change pas les images analysées (reproductibilité)."""
    from vision.config import SourceCfg
    from vision.sources.video_source import VideoSource
    p = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 6, np.uint8))
    w.release()
    src = VideoSource("t", SourceCfg(uri=p, kind="file", mode="fast", target_fps=5), 64).start()
    means, times = [], []
    while (f := src.read()) is not None:
        means.append(round(float(f.image.mean())))
        times.append(round(f.t, 3))
    assert times[:3] == [0.15, 0.35, 0.55] and len(times) == 10
    assert all(abs(m - ((i + 1) * 4 - 1) * 6) <= 3 for i, m in enumerate(means))


def test_big_foreign_object_does_not_trigger_camera_moved():
    """Un poids lourd qui remplit l'image ne doit pas passer pour un déplacement de la caméra."""
    ref = _texture()
    sm = SceneMonitor(CameraMovedRule(check_every_s=0.0))
    sm.set_reference(ref)
    truck = ref.copy()
    truck[40:330, 80:520] = _texture(seed=7)[40:330, 80:520]          # 60 % de l'image remplacée
    for k in range(6):
        assert not sm.check(truck, 1.0 + k)
    assert not sm.moved


def test_busy_frame_is_skipped_and_inconsistent_shifts_are_not_confirmed():
    ref = _texture()
    sm = SceneMonitor(CameraMovedRule(check_every_s=0.0))
    sm.set_reference(ref)
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 30], [0, 1, 10]]), (640, 360))
    for k in range(5):
        assert not sm.check(shifted, 1.0 + k, busy=True)           # véhicule géant : on n'y regarde pas
    assert sm.strikes == 0
    sm.strikes, sm.shifts = 0, [20.0]                             # 1re mesure : 20 px
    sm.last_check = -1e9
    far = cv2.warpAffine(ref, np.float32([[1, 0, 70], [0, 1, 0]]), (640, 360))   # 2e : ~70 px, incohérente
    assert not sm.check(far, 10.0)
    assert not sm.moved


def test_camera_moved_not_applied_to_local_files_by_default():
    from vision.config import CameraMovedRule
    assert CameraMovedRule().on_files is False
