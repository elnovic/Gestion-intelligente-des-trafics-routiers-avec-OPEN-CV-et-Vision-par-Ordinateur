"""Scène simulée courte, analysée de bout en bout avec le backend OpenCV (reproductible)."""
import json

import pytest
from vision.evaluation.evaluate import evaluate
from vision.simulation.scene import generate


@pytest.mark.slow
def test_short_scene(tmp_path):
    r = generate(tmp_path / "sim", duration=80.0, config_dir=tmp_path / "cfg", calibration_dir=tmp_path / "cal",
                 freeze=(0, 0), shift=(1e9, 1e9, 0), data_root=str(tmp_path / "data"))
    rep = evaluate(r["config"], r["gt"], r["gt_mot"], out_dir=str(tmp_path / "eval"))
    assert rep["counting"]["accuracy"] >= 0.9
    assert rep["counting"]["speed_mae_kmh"] <= 5
    types = {e["type"] for e in json.loads((tmp_path / "eval/report.json").read_text())["rules"]["matches"]}
    assert {"speeding", "no_stopping", "wrong_way"} <= types
    rep2 = evaluate(r["config"], r["gt"], None, out_dir=str(tmp_path / "eval2"))
    assert rep2["counting"] == rep["counting"]           # BNF7 : résultats identiques
