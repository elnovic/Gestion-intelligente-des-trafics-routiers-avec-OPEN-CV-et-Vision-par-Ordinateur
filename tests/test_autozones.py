"""Proposition automatique des zones (trajectoires construites pour tester le code, pas des mesures)."""
import sys
import time

import numpy as np
import pytest

from vision.realdata.autozones import propose
from vision.web.jobs import JobManager


def _road(seed=0):
    """Route vue de face, 960x540 : 2 voies descendantes (cadres qui grandissent), 2 montantes."""
    rng = np.random.default_rng(seed)
    tracks, k = {}, 0
    for x0, down in ((300, True), (400, True), (560, False), (660, False)):
        for _ in range(5):
            k += 1
            t = np.arange(0, 4, 0.2)
            y = 150 + 80 * t if down else 470 - 80 * t
            h = 20 + 0.12 * (y - 150)
            x = x0 + (y - 300) * (0.15 if x0 < 480 else -0.15) + rng.normal(0, 2, len(t))
            tracks[k] = np.c_[t, x, y, 1.4 * h, h]
    return tracks


def test_propose_line_directions_and_lanes():
    p = propose(_road(), 960, 540)
    (a, b), = [ln["points"] for ln in p["lines"]]
    assert a[1] == b[1] and 150 < a[1] < 470                     # ligne horizontale, dans l'image
    assert a[0] < 300 and b[0] > 660                              # traverse les 4 voies
    assert {p["lines"][0]["positive_label"], p["lines"][0]["negative_label"]} == {"approche", "eloignement"}
    assert p["lines"][0]["positive_label"] == "approche"          # vers le bas = côté « + »
    assert len(p["lanes"]) == 4
    flows = sorted((ln["flow"][1][1] - ln["flow"][0][1]) > 0 for ln in p["lanes"])
    assert flows == [False, False, True, True]


def test_propose_needs_enough_vehicles():
    with pytest.raises(ValueError, match="au moins"):
        propose({1: np.array([[0, 1, 1, 5, 5], [1, 50, 50, 5, 5]])}, 100, 100)


def test_job_then_chains_on_success(tmp_path, monkeypatch):
    jm = JobManager(tmp_path, tmp_path / "jobs")
    cmds = {"stabilize": [sys.executable, "-c", "print('stab')"],
            "autozones": [sys.executable, "-c", "print('auto')"]}
    monkeypatch.setattr(jm, "_command", lambda kind, *a: cmds[kind])
    j = jm.start("stabilize", "cam", "cfg.yaml", "v.mp4", then="autozones")
    j.proc.wait(10)
    for _ in range(50):
        kinds = [x.kind for x in jm.list()]
        if "autozones" in kinds:
            break
        time.sleep(0.1)
    assert "autozones" in kinds
