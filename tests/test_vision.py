import numpy as np
import pytest

from vision.analytics import LineCounter, ZoneMonitor
from vision.config import (CalibrationConfig, CameraConfig, LineConfig, RulesConfig,
                           TrafficLightConfig, ZoneConfig)
from vision.detection import Detection
from vision.geometry import GroundCalibration, crosses
from vision.plates import PlateVault
from vision.rules import RuleEngine
from vision.scene_monitor import SceneMonitor
from vision.sources import QualityChecker
from vision.tracks import TrackStore
from vision.traffic_light import TrafficLightReader, classify_color

FPS = 10
CAL = CalibrationConfig(image_points=[(0, 0), (1000, 0), (1000, 500), (0, 500)],
                        world_points=[(0, 0), (100, 0), (100, 50), (0, 50)])      # 10 px = 1 m


def box(cx, cy, w=40, h=20):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


def drive(store, positions, tid=1, cls="car", t0=0.0):
    """Fait rouler une piste : positions = liste de (cx, cy) par image à 10 img/s."""
    tracks = []
    for k, (x, y) in enumerate(positions):
        tracks = store.update([Detection(box(x, y), cls, 0.9, tid)], t0 + k / FPS)
    return tracks


# ------------------------------------------------------------------ géométrie
def test_homography_and_crossing():
    cal = GroundCalibration(CAL)
    assert cal.reprojection_error_m < 1e-3
    np.testing.assert_allclose(cal.to_ground([(500, 250)])[0], [50, 25], atol=1e-3)
    q1, q2 = (100, 0), (100, 50)
    path = [(103, 25), (100, 25), (100, 25), (97, 25)]          # s'arrête pile sur la ligne
    assert sum(crosses(a, b, q1, q2) for a, b in zip(path, path[1:])) == 1


def test_speed_estimate_kmh():
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    # 12 px / image à 10 img/s = 120 px/s = 12 m/s = 43,2 km/h
    tr = drive(store, [(100 + 12 * k, 250) for k in range(20)])[0]
    assert tr.speed_kmh == pytest.approx(43.2, abs=0.5)


def test_line_counter_both_directions():
    store = TrackStore(None, anchor="center")
    line = LineCounter(LineConfig(name="L", p1=(300, 0), p2=(300, 500)))
    for k in range(40):
        t = k / FPS
        tracks = store.update([Detection(box(100 + 10 * k, 100), "car", 0.9, 1),
                               Detection(box(600 - 10 * k, 300), "truck", 0.9, 2)], t)
        line.update(tracks)
    assert line.total == 2 and set(line.by_dir.values()) == {1}
    assert dict(line.by_class) == {"car": 1, "truck": 1}


def test_zone_occupancy_and_queue():
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    z = ZoneMonitor(ZoneConfig(name="Z", polygon=[(0, 0), (400, 0), (400, 100), (0, 100)]), ema=1.0)
    for k in range(15):
        tracks = store.update([Detection(box(100, 50), "car", 0.9, 1),
                               Detection(box(300, 50), "car", 0.9, 2)], k / FPS)
        z.update(tracks, (500, 1000, 3))
    assert z.count == 2 and z.queue == 2
    assert z.occupancy == pytest.approx(2 * 40 * 20 / (400 * 100), rel=0.1)


# ------------------------------------------------------------------ règles
def engine(zones, lines=(), lights=None, **rules):
    cfg = RulesConfig(**rules)
    zms = [ZoneMonitor(z, cfg.stopped_speed_kmh, ema=1.0) for z in zones]
    return RuleEngine("cam", cfg, zms, list(lines), lights or {}), zms


def run_rules(eng, zms, store, frames, lines=()):
    events = []
    for k, dets in enumerate(frames):
        t = k / FPS
        tracks = store.update(dets, t)
        cross = [(l, tr, d) for l in lines for tr, d in l.update(tracks)]
        for z in zms:
            z.update(tracks, (500, 1000, 3))
        events += eng.evaluate(tracks, cross, t)
    return events


LANE = dict(name="voie", polygon=[(0, 200), (1000, 200), (1000, 300), (0, 300)], flow=((0, 250), (1000, 250)))


def test_speeding_once_per_vehicle():
    eng, zms = engine([ZoneConfig(**LANE, speed_limit_kmh=50)])
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    # 25 px/image = 25 m/s = 90 km/h
    ev = run_rules(eng, zms, store, [[Detection(box(20 + 25 * k, 250), "car", 0.9, 1)] for k in range(35)])
    assert [e.type for e in ev] == ["exces_vitesse"]
    assert ev[0].speed_kmh == pytest.approx(90, abs=1) and ev[0].severity == "haute"


def test_normal_speed_no_event():
    eng, zms = engine([ZoneConfig(**LANE, speed_limit_kmh=50)])
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    ev = run_rules(eng, zms, store, [[Detection(box(20 + 12 * k, 250), "car", 0.9, 1)] for k in range(60)])
    assert ev == []


def test_wrong_way_detected_and_brushing_ignored():
    eng, zms = engine([ZoneConfig(**LANE)])
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    frames = [[Detection(box(900 - 12 * k, 250), "car", 0.9, 1),          # à contresens dans la voie
               Detection(box(100 + 12 * k, 250), "car", 0.9, 2),          # dans le bon sens
               Detection(box(900 - 12 * k, 320 - (k % 2) * 25), "car", 0.9, 3)]  # frôle la voie
              for k in range(40)]
    ev = run_rules(eng, zms, store, frames)
    assert [(e.type, e.track_id) for e in ev] == [("contresens", 1)]


def test_no_stopping_and_stopped_vehicle_incident():
    zones = [ZoneConfig(name="accotement", polygon=[(0, 0), (300, 0), (300, 100), (0, 100)], kind="no_stopping"),
             ZoneConfig(name="autoroute", polygon=[(400, 0), (1000, 0), (1000, 100), (400, 100)],
                        stop_is_incident=True)]
    eng, zms = engine(zones, no_stopping_s=10, stopped_incident_s=30)
    store = TrackStore(GroundCalibration(CAL), anchor="center")
    frames = [[Detection(box(150, 50), "car", 0.9, 1), Detection(box(700, 50), "truck", 0.9, 2)]
              for _ in range(int(35 * FPS))]
    ev = run_rules(eng, zms, store, frames)
    types = {(e.type, e.track_id): e for e in ev}
    assert set(types) == {("arret_interdit", 1), ("vehicule_arrete", 2)}
    assert types[("arret_interdit", 1)].t == pytest.approx(10.2, abs=0.5)
    assert types[("vehicule_arrete", 2)].t == pytest.approx(30.2, abs=0.5)


class FakeLight:
    def __init__(self, red_since):
        self.red_since = red_since

    def red_for(self, t):
        return max(0.0, t - self.red_since)


def test_red_light_only_when_red_long_enough():
    line = LineCounter(LineConfig(name="arret", p1=(500, 200), p2=(500, 300), stop_line_for_light="F"))
    eng, zms = engine([], lines=[line], lights={"F": FakeLight(red_since=2.0)})
    store = TrackStore(None, anchor="center")
    # véhicule 1 franchit la ligne à t≈1,0 s (vert) ; véhicule 2 à t≈4,0 s (rouge depuis 2 s)
    frames = [[Detection(box(400 + 10 * k, 250), "car", 0.9, 1),
               Detection(box(100 + 10 * k, 250), "car", 0.9, 2)] for k in range(45)]
    ev = run_rules(eng, zms, store, frames, lines=[line])
    assert [(e.type, e.track_id) for e in ev] == [("feu_rouge", 2)]


# ------------------------------------------------------------------ feux, scène, qualité
def light_img(bgr):
    img = np.full((40, 20, 3), 30, np.uint8)
    img[5:15, 5:15] = bgr
    return img


def test_traffic_light_colors_and_smoothing():
    assert classify_color(light_img((40, 40, 230))) == "red"
    assert classify_color(light_img((0, 210, 255))) == "yellow"
    assert classify_color(light_img((60, 200, 60))) == "green"
    assert classify_color(np.full((40, 20, 3), 30, np.uint8)) == "unknown"
    r = TrafficLightReader(TrafficLightConfig(name="F", roi=(0, 0, 20, 40)), smooth=3)
    for k in range(5):
        r.update(light_img((40, 40, 230)), [], k * 0.5)
    assert r.state == "red" and r.red_for(2.0) == pytest.approx(2.0)


def textured(seed=0, shape=(540, 960)):
    rng = np.random.default_rng(seed)
    img = (rng.random((shape[0] // 8, shape[1] // 8, 3)) * 255).astype(np.uint8)
    return np.ascontiguousarray(np.kron(img, np.ones((8, 8, 1), np.uint8)))


def test_scene_monitor_detects_camera_move():
    base = textured()
    m = SceneMonitor(check_every_s=1.0, confirm=2)
    m.set_reference(base)
    assert m.update(base, 1.0) is None and m.update(base, 2.0) is None and not m.moved
    shifted = np.roll(base, 60, axis=1)                    # la caméra a tourné
    m.update(shifted, 3.0)
    assert m.update(shifted, 4.0) is True and m.moved


def test_quality_checker():
    q = QualityChecker(freeze_s=2.0)
    assert q.check(np.zeros((100, 100, 3), np.uint8), 0) == "image_noire"
    img = textured(1, (100, 160))
    reasons = [q.check(img, t * 0.5) for t in range(8)]
    assert reasons[0] is None and reasons[-1] == "image_figee"


def test_plate_vault_roundtrip():
    v = PlateVault(PlateVault.new_key())
    tok = v.encrypt("AB-123-CD")
    assert v.decrypt(tok) == "AB-123-CD" and "AB" not in tok
    assert v.fingerprint("ab 123 cd") == v.fingerprint("AB-123-CD")


def test_config_example_loads():
    cfg = CameraConfig.load("configs/cameras/demo_scene_test.yaml")
    assert cfg.detector.backend == "opencv" and len(cfg.zones) == 5


# ------------------------------------------------------------------ bout en bout
@pytest.mark.slow
def test_end_to_end_scene(tmp_path):
    import json
    import subprocess
    import sys

    video = tmp_path / "scene.mp4"
    subprocess.run([sys.executable, "tools/make_test_scene.py", "--out", str(video), "--seconds", "100"], check=True)
    cfg = CameraConfig.load("configs/cameras/demo_scene_test.yaml").model_dump()
    cfg["source"] = str(video)
    cfg["evidence"]["out_dir"] = str(tmp_path / "evidence")
    import yaml
    cfg_path = tmp_path / "cam.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "-m", "vision", "run", str(cfg_path), "--out", str(tmp_path / "out")], check=True)
    sys.path.insert(0, "tools")
    from evaluate_scene import evaluate
    r = evaluate(json.loads((tmp_path / "scene_groundtruth.json").read_text()), tmp_path / "out" / "demo-scene-test")
    assert r["count_accuracy"] >= 0.95
    assert r["event_recall"] == 1.0 and r["false_positives"] == []
