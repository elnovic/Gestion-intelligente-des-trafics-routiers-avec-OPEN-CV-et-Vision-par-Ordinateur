"""Journal des passages : sens, type, vitesse, plaque chiffrée, vignette pixellisée (données construites)."""
import base64
import json
import time

import numpy as np

from vision.measures.line_counter import Crossing
from vision.measures.passages import PassageRecorder
from vision.privacy.vault import PlateVault
from vision.tracking.track_store import TrackStore
from vision.types import Detection


class FakePub:
    def __init__(self):
        self.rows = []

    def passage(self, d):
        self.rows.append(json.loads(json.dumps(d)))


class FakePlates:
    def __init__(self, vault):
        self.vault = vault

    def read_crop(self, crop, assoc):
        return {"status": "read", "confidence": 0.9, **self.vault.protect("AB123CD", assoc)}, [(10, 10, 40, 20)]


class F:
    def __init__(self, img, scale=2.0):
        self.original, self.scale = img, scale


def test_passage_record(tmp_path, monkeypatch):
    vault = PlateVault(base64.b64encode(b"k" * 32).decode())
    pub = FakePub()
    rec = PassageRecorder("cam", pub, FakePlates(vault), tmp_path, {"C1": ("approche", "eloignement")})
    st = TrackStore()
    img = np.full((400, 600, 3), 200, np.uint8)
    for i, h in enumerate((20, 40, 30)):                       # la plus grande vue est la 2e
        trs = st.update([Detection((50, 50, 50 + 2 * h, 50 + h), "truck", 0.8, 7)], i * 0.2)
        rec.observe(trs, F(img))
    assert rec.best[7][1].shape[1] > 150                       # recadrage pleine résolution (x2)
    rec.on_crossing(Crossing("C1", 1.0, 7, -1, "truck", 62.4))
    rec.close()
    (row,) = pub.rows
    assert row["direction"] == "eloignement" and row["cls"] == "truck" and row["speed_kmh"] == 62.4
    assert row["plate"]["status"] == "read" and "AB123CD" not in json.dumps(row)
    assert vault.decrypt(row["plate"]["ciphertext"], row["id"]) == "AB123CD"
    assert (tmp_path / "cam/passages" / row["thumb"]).exists()
    assert rec.direction_label[7] == "eloignement"


def test_web_passages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_PLATE_KEY", base64.b64encode(b"k" * 32).decode())
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    from vision.web.app import create_app
    app = create_app(str(tmp_path / "instance"), start_ingester=False)
    store = app.extensions["trafic"]["store"]
    vault = app.extensions["trafic"]["vault"]
    store.create_user("op", "operator-pass-1", "operator", False)
    pl = vault.protect("AB123CD", "p1") if vault else {}
    store.add_passage({"id": "p1", "camera_id": "cam", "ts": time.time(), "t": 1.0, "line": "C1",
                       "direction": "approche", "direction_sign": 1, "cls": "car", "track_id": 3,
                       "speed_kmh": 51.2, "plate": {"status": "read", "confidence": 0.9, **pl}})
    c = app.test_client()
    c.post("/login", data={"username": "op", "password": "operator-pass-1"})
    with c.session_transaction() as s:
        tok = s["csrf"]
    (p,) = c.get("/api/passages").json
    assert p["direction"] == "approche" and p["speed_kmh"] == 51.2 and "AB123CD" not in json.dumps(p)
    assert c.post("/api/passages/p1/plate", headers={"X-CSRF": tok}).status_code == 403
    assert "approche" in c.get("/export/passages.csv").get_data(as_text=True)
    if vault:
        a = app.test_client()
        a.post("/login", data={"username": "admin", "password": "admin-password-1"})
        with a.session_transaction() as s:
            tok = s["csrf"]
        assert a.post("/api/passages/p1/plate", headers={"X-CSRF": tok}).json["plate"] == "AB123CD"
        assert any(r["action"] == "plate_view" for r in store.audit_log())
