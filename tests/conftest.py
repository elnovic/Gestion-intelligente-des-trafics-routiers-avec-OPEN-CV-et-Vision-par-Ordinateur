import base64
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def master_key(monkeypatch):
    monkeypatch.setenv("TRAFIC_PLATE_KEY", base64.b64encode(b"k" * 32).decode())


def lane_cfg(**kw):
    base = {"id": "L1", "polygon": [[0, 0], [100, 0], [100, 400], [0, 400]],
            "flow": [[50, 400], [50, 0]], "speed_limit_kmh": 50}
    base.update(kw)
    return base


def camera_dict(**kw):
    d = {"camera_id": "test", "source": {"uri": "x.mp4"}, "lanes": [lane_cfg()],
         "lines": [{"id": "C1", "points": [[0, 200], [100, 200]]}]}
    d.update(kw)
    return d
