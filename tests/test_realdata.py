"""Test du CODE de la chaîne « données réelles » (formats CSV / CVAT, manifeste, rapport).

La vidéo utilisée est synthétique : ce test vérifie le câblage, pas la qualité du système.
"""
import json
import zipfile

import pytest
from vision.realdata.groundtruth import load_counts, load_cvat_mot, load_events, load_speeds
from vision.realdata.manifest import check_manifest, read_manifest, write_manifest


def _manifest(tmp_path, rows):
    p = tmp_path / "manifeste.csv"
    write_manifest(p, rows)
    return read_manifest(p)


def test_split_by_camera_enforced(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"x")
    (tmp_path / "c.yaml").write_text("x")
    base = {"video": "v.mp4", "config": "c.yaml", "condition": "jour"}
    clips = _manifest(tmp_path, [{**base, "clip_id": "a", "camera_id": "cam1", "split": "reglage"},
                                 {**base, "clip_id": "b", "camera_id": "cam1", "split": "test"},
                                 {**base, "clip_id": "c", "camera_id": "cam2", "split": "tset"}])
    errs = check_manifest(clips)
    assert any("cam1" in e and "reglage ET test" in e for e in errs)
    assert any("tset" in e for e in errs)


def test_loaders(tmp_path):
    c = tmp_path / "c.csv"
    c.write_text("# ligne=C1 t_debut=0 t_fin=60 annotateur=R\nt_s;direction;classe\n1,5;nord;voiture\n2;sud;camion\n",
                 encoding="utf-8")
    gt = load_counts(c)
    assert gt.line_id == "C1" and gt.crossings[0] == {"t": 1.5, "direction": "nord", "cls": "car"}
    s = tmp_path / "s.csv"
    s.write_text("vehicule;t_a;t_b;distance_m;vitesse_kmh;incertitude_kmh;x_a;y_a\n1;1;2;30;108;7.2;10;20\n")
    assert load_speeds(s)[0]["xy"] == (10.0, 20.0)
    e = tmp_path / "e.csv"
    e.write_text("type;t_debut;t_fin;zone;notes\nstopped_vehicle;10;50;L1;x\n")
    assert load_events(e)[0]["t_end"] == 50
    e.write_text("type;t_debut;t_fin;zone;notes\naccident;10;50;L1;x\n")
    with pytest.raises(ValueError):
        load_events(e)
    z = tmp_path / "mot.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("gt/gt.txt", "1,1,10,20,30,40,1,1,1\n2,1,12,20,30,40,1,2,1\n3,2,0,0,5,5,0,1,1\n")
        zf.writestr("gt/labels.txt", "car\ntruck\n")
    rows = load_cvat_mot(z).rows
    assert [(r["frame"], r["cls"]) for r in rows] == [(0, "car"), (1, "truck")]   # ignoré exclu


@pytest.mark.slow
def test_pipeline_real_formats(tmp_path):
    from vision.realdata.evaluate_real import evaluate_manifest
    from vision.simulation.scene import generate
    r = generate(tmp_path / "sim", duration=70.0, config_dir=tmp_path / "configs", calibration_dir=tmp_path / "cal",
                 freeze=(0, 0), shift=(1e9, 1e9, 0), data_root=str(tmp_path / "d"))
    gt = json.loads(open(r["gt"]).read())
    d = tmp_path / "gt"
    d.mkdir()
    (d / "comptage.csv").write_text("# ligne=C1 t_debut=0 t_fin=70\nt_s;direction;classe\n" + "".join(
        f"{c['t'] + 0.4:.2f};{c['direction']};{c['cls']}\n" for c in gt["crossings"]), encoding="utf-8")
    (d / "evenements.csv").write_text("type;t_debut;t_fin;zone;notes\n" + "".join(
        f"{e['type']};{e['t']};{e['t']};{e.get('zone') or ''};\n" for e in gt["events"]), encoding="utf-8")
    write_manifest(tmp_path / "manifeste.csv", [{
        "clip_id": "clip1", "camera_id": "selftest", "video": r["video"], "config": r["config"], "split": "test",
        "condition": "jour", "duree_s": "70", "gt_counts": "gt/comptage.csv", "gt_events": "gt/evenements.csv"}])
    rep = evaluate_manifest(str(tmp_path / "manifeste.csv"), "test", str(tmp_path / "res"))
    a = rep["aggregate"]
    assert a["count_day"]["value"] >= 0.9 and a["rules_recall"]["value"] >= 0.75
    assert a["speed_mae"]["value"] is None             # pas de référence : non mesuré, pas zéro
    md = next((tmp_path / "res").glob("test_*/rapport.md")).read_text(encoding="utf-8")
    assert "vitesses de référence" in md and "clip1" in md


def test_speed_eval_matches_track_near_click():
    from collections import deque
    from types import SimpleNamespace as NS
    from vision.realdata.evaluate_real import speed_eval
    pts = deque(NS(t=i / 10, img=(100.0, 500 - 20 * i), ground=(0.0, 2.5 * i)) for i in range(30))  # 25 m/s
    other = deque(NS(t=i / 10, img=(600.0, 500.0), ground=(30.0, 0.0)) for i in range(30))
    refs = [{"vehicle": "1", "t_a": 0.5, "t_b": 1.9, "distance_m": 35, "speed_kmh": 88.0, "uncertainty_kmh": 3,
             "xy": (105.0, 410.0)},
            {"vehicle": "2", "t_a": 0.5, "t_b": 1.9, "distance_m": 35, "speed_kmh": 50.0, "uncertainty_kmh": 3,
             "xy": (900.0, 50.0)}]
    r = speed_eval(refs, [NS(id=1, points=pts), NS(id=2, points=other)])
    assert r["n_matched"] == 1 and abs(r["mae_kmh"] - 2.0) < 0.01
    assert [x["matched"] for x in r["rows"]] == [True, False]


def test_manifest_extra_semicolon_gives_clear_error(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("clip_id;camera_id;video;config;split;notes\na;cam;v.mp4;c.yaml;test;stabilisé ; Pexels\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="ligne 2"):
        read_manifest(p)


def test_optimal_matching_beats_greedy():
    from vision.evaluation.metrics import match_crossings
    gt = [{"t": 10.0, "direction": "e"}, {"t": 10.6, "direction": "e"}]
    sys_ = [{"t": 10.5, "direction_label": "e"}, {"t": 11.4, "direction_label": "e"}]
    # au plus proche, 10.0 prendrait 10.5 puis 10.6 n'aurait plus que 11.4 (> 0,85 s) : 1 seul appariement
    assert len(match_crossings(gt, sys_, 0.85)) == 2


def test_tfl_parse_and_stub(tmp_path):
    from vision.realdata.tfl import parse_jamcams, write_config_stub
    from vision.config import load_camera_config
    payload = [{"id": "JamCams_00001.07450", "commonName": "Piccadilly Circus", "lat": 51.5096, "lon": -0.13484,
                "additionalProperties": [
                    {"key": "available", "value": "true"},
                    {"key": "videoUrl", "value": "https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk/00001.07450.mp4"},
                    {"key": "view", "value": "Piccadilly Circus"}]}]
    cam = parse_jamcams(payload)[0]
    assert cam.camera_id == "tfl_00001_07450" and cam.available and cam.video_url.endswith(".mp4")
    cfg = load_camera_config(write_config_stub(cam, tmp_path))
    assert cfg.camera_id == "tfl_00001_07450"
