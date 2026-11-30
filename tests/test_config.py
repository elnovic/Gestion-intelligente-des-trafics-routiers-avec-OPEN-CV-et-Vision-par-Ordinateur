import pytest
from conftest import camera_dict, lane_cfg
from vision.config import CameraConfig


def test_valid_config():
    cfg = CameraConfig.model_validate(camera_dict())
    assert cfg.lanes[0].id == "L1" and cfg.rules.speeding.tolerance_kmh == 5


@pytest.mark.parametrize("bad", [
    {"lanes": [lane_cfg(), lane_cfg()]},                                     # identifiants en double
    {"lanes": [lane_cfg(polygon=[[0, 0], [1, 1]])]},                         # polygone à 2 points
    {"lines": [{"id": "C1", "points": [[0, 0], [0, 0]]}]},                   # segment nul
    {"traffic_lights": [{"id": "F1", "roi": [0, 0, 5, 5], "stop_line": [[0, 0], [9, 0]], "lanes": ["LX"]}]},
    {"traffic_lights": [{"id": "F1", "stop_line": [[0, 0], [9, 0]]}]},       # ni roi ni anchor
    {"camera_id": "nom avec espaces"},
    {"levels": {"dense": 0.5, "congested": 0.3}},
    {"inconnu": 1},                                                          # champ inconnu refusé
])
def test_invalid_configs(bad):
    with pytest.raises(Exception):
        CameraConfig.model_validate(camera_dict(**bad))


def test_overrides_for_variants(tmp_path):
    import yaml
    from conftest import camera_dict
    from vision.config import load_camera_config
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(camera_dict()))
    cfg = load_camera_config(p, ["source.target_fps=15", "lines.0.points=[[0,150],[100,150]]"])
    assert cfg.source.target_fps == 15 and cfg.lines[0].points[0] == (0.0, 150.0)
    with pytest.raises(ValueError):
        load_camera_config(p, ["source.target_fps=99"])     # valeur hors bornes : refusée
