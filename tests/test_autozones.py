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
    assert len(p["lines"]) == 2                                   # une ligne par sens
    by = {}
    for ln in p["lines"]:
        (a, b) = ln["points"]
        assert a[1] == b[1] and 150 < a[1] < 470                  # horizontale, dans l'image
        name = ln["positive_label"] if ln["negative_label"] == "contresens" else ln["negative_label"]
        by[name] = (a, b, ln)
    assert set(by) == {"approche", "eloignement"}
    a, b, ln = by["approche"]
    assert ln["positive_label"] == "approche" and b[0] < 520      # vers le bas = côté « + », moitié gauche
    a, b, ln = by["eloignement"]
    assert ln["negative_label"] == "eloignement" and a[0] > 440   # vers le haut = côté « − », moitié droite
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
