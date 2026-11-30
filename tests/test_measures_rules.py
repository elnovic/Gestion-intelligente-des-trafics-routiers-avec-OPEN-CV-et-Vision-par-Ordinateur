import numpy as np
from conftest import camera_dict
from vision.config import CameraConfig
from vision.geometry.calibration import GroundCalibration
from vision.measures.lanes import LaneGeometry
from vision.measures.line_counter import LineCounter
from vision.measures.zone_monitor import ZoneMonitor
from vision.rules.engine import RuleEngine
from vision.scene.traffic_light import TrafficLightReader
from vision.tracking.track_store import TrackStore
from vision.types import Detection

# voie verticale de 100 x 400 px, 10 px = 1 m, circulation normale vers le haut (y décroissant)
CAL = GroundCalibration.compute([[0, 0], [100, 0], [100, 400], [0, 400]], [[0, 40], [10, 40], [10, 0], [0, 0]])


def build(**kw):
    cfg = CameraConfig.model_validate(camera_dict(**kw))
    lanes = [LaneGeometry(l) for l in cfg.lanes]
    for l in lanes:
        l.set_calibration(CAL)
    zm = {l.id: ZoneMonitor(l, cfg.levels, (400, 100)) for l in lanes}
    for z in zm.values():
        z.set_calibration(CAL)
    lights = [TrafficLightReader(x) for x in cfg.traffic_lights]
    eng = RuleEngine("test", cfg.rules, lanes, zm, cfg.no_stopping_zones, lights)
    st = TrackStore()
    st.set_calibration(CAL)
    return cfg, eng, st, zm, lights


def drive(eng, st, zm, path, fps=7.5, tid=1, extra=None):
    events = []
    for i, y in enumerate(path):
        t = i / fps
        dets = [Detection((40, y - 30, 60, y), "car", 0.9, tid)] + (extra(i) if extra else [])
        tracks = st.update(dets, t)
        for z in zm.values():
            z.update(tracks)
        events += eng.evaluate(tracks, t)
    return events


def test_line_counter_directions():
    cfg = CameraConfig.model_validate(camera_dict())
    st, lc = TrackStore(), LineCounter(cfg.lines[0])
    for i, y in enumerate(range(300, 100, -20)):
        lc.update(st.update([Detection((40, y - 30, 60, y), "car", 0.9, 1)], i * 0.1))
    for i, y in enumerate(range(100, 300, 20)):
        lc.update(st.update([Detection((40, y - 30, 60, y), "bus", 0.9, 2)], i * 0.1))
    assert lc.totals[-1]["car"] == 1 and lc.totals[1]["bus"] == 1
    assert lc.snapshot(10)["total"] == 2


def test_speeding_once_per_vehicle():
    _, eng, st, zm, _ = build()
    # 72 km/h : la voie de 40 m est vue 2 s, assez pour la confirmation d'1 s exigée par la règle
    v_px = 72 / 3.6 * 10 / 7.5
    evs = drive(eng, st, zm, [395 - v_px * i for i in range(30) if 395 - v_px * i > 1])
    sp = [e for e in evs if e.type == "speeding"]
    assert len(sp) == 1 and 67 < sp[0].speed_kmh < 77


def test_normal_speed_no_event():
    _, eng, st, zm, _ = build()
    v_px = 45 / 3.6 * 10 / 7.5
    assert not drive(eng, st, zm, [390 - v_px * i for i in range(25) if 390 - v_px * i > 5])


def test_wrong_way():
    _, eng, st, zm, _ = build()
    evs = drive(eng, st, zm, [20 + 15 * i for i in range(25)])      # descend : sens interdit
    assert [e.type for e in evs].count("wrong_way") == 1


def test_no_stopping_zone():
    zone = {"id": "Z1", "polygon": [[0, 150], [100, 150], [100, 250], [0, 250]]}
    _, eng, st, zm, _ = build(no_stopping_zones=[zone], lanes=[])
    evs = drive(eng, st, zm, [200.0] * int(12 * 7.5))
    assert [e.type for e in evs] == ["no_stopping"] and evs[0].t >= 10


def test_red_light_crossing():
    light = {"id": "F1", "roi": [0, 0, 5, 5], "stop_line": [[0, 200], [100, 200]], "lanes": ["L1"]}
    _, eng, st, zm, lights = build(traffic_lights=[light])
    lights[0].color, lights[0].since = "red", 0.0
    v_px = 40 / 3.6 * 10 / 7.5
    evs = drive(eng, st, zm, [390 - v_px * i for i in range(20)])
    assert [e.type for e in evs] == ["red_light"]


def test_stopped_vehicle_and_congestion():
    _, eng, st, zm, _ = build()
    evs = drive(eng, st, zm, [300.0] * int(35 * 7.5))
    assert "stopped_vehicle" in [e.type for e in evs]
    # bouchon : la voie entière couverte de véhicules lents pendant > 60 s
    _, eng, st, zm, _ = build()
    fps = 7.5

    def jam(i):
        return [Detection((40, y - 30, 60, y), "car", 0.9, 100 + k) for k, y in
                enumerate(range(390 - (i % 4), 40, -55))]
    evs = []
    for i in range(int(70 * fps)):
        t = i / fps
        tracks = st.update(jam(i), t)
        for z in zm.values():
            z.update(tracks)
        evs += eng.evaluate(tracks, t)
    assert zm["L1"].occupancy > 0.35
    assert [e.type for e in evs].count("congestion") == 1


def test_counter_ignores_isolated_backward_jump():
    """Un saut d'une image du bas de la boîte (occultation) ne compte ni ne retourne le sens."""
    cfg = CameraConfig.model_validate(camera_dict())
    st, lc = TrackStore(), LineCounter(cfg.lines[0])
    ys = [150, 165, 180, 230, 195, 210, 225, 240, 255]     # 230 : saut isolé sous la ligne (y=200)
    for i, y in enumerate(ys):
        lc.update(st.update([Detection((40, y - 30, 60, y), "car", 0.9, 1)], i * 0.1))
    assert lc.totals[1]["car"] == 1 and sum(lc.totals[-1].values()) == 0


def test_wrong_way_not_triggered_by_box_jumps():
    """Véhicule dans le bon sens dont le bas de boîte saute en arrière deux fois : pas de contresens."""
    _, eng, st, zm, _ = build()
    path, y = [], 390.0
    for i in range(30):
        y -= 8
        path.append(y + (70 if i in (10, 20) else 0))
    assert not [e for e in drive(eng, st, zm, path) if e.type == "wrong_way"]


def test_counter_finalize_counts_unconfirmed_crossing_at_end():
    cfg = CameraConfig.model_validate(camera_dict())
    st, lc = TrackStore(), LineCounter(cfg.lines[0])
    for i, y in enumerate([170, 185, 205]):              # franchit à la dernière image
        lc.update(st.update([Detection((40, y - 30, 60, y), "car", 0.9, 1)], i * 0.1))
    assert sum(lc.totals[1].values()) == 0
    lc.finalize(list(st.tracks.values()))
    assert lc.totals[1]["car"] == 1
