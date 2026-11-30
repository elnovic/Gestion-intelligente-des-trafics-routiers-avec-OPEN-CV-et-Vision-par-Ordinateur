import json
import time

import pytest
from vision.privacy.vault import PlateVault
from vision.types import Event
from vision.web.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    app = create_app(str(tmp_path / "instance"), start_ingester=False)
    app.config["TESTING"] = True
    store = app.extensions["trafic"]["store"]
    store.create_user("op", "operator-pass-1", "operator", False)
    ev = Event("cam1", "speeding", "infraction", "high", 12.0, track_id=4, vehicle_class="car", speed_kmh=82.0)
    ev.plate = {"status": "read", **PlateVault().protect("AB-123-CD", ev.id)}
    d = tmp_path / "data/out/cam1"
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text(json.dumps({"kind": "event", "data": ev.to_dict()}) + "\n")
    (d / "measures.jsonl").write_text(json.dumps({"kind": "measures", "data": {"camera_id": "cam1", "t": 1,
                                       "timestamp": time.time(), "valid": True, "lanes": {}, "lines": {}}}) + "\n")
    app.extensions["trafic"]["ingester"].poll_files()
    return app.test_client(), store, ev.id


def login(c, u, p):
    c.post("/login", data={"username": u, "password": p})
    with c.session_transaction() as s:
        return s["csrf"]


def test_requires_login(client):
    c, _, _ = client
    assert c.get("/").status_code == 302 and c.get("/api/state").status_code == 401


def test_alert_lifecycle_and_csrf(client):
    c, store, eid = client
    tok = login(c, "op", "operator-pass-1")
    assert c.get(f"/alerts/{eid}").status_code == 200
    assert store.event(eid)["status"] == "EN_COURS" and store.event(eid)["reserved_by"] == "op"
    hdr = {"X-CSRF": tok}
    assert c.post(f"/api/alerts/{eid}/decision", json={"decision": "reject"}).status_code == 400  # sans CSRF
    r = c.post(f"/api/alerts/{eid}/decision", json={"decision": "reject", "comment": ""}, headers=hdr)
    assert r.status_code == 400                                                    # commentaire requis
    r = c.post(f"/api/alerts/{eid}/decision", json={"decision": "confirm", "comment": "ok"}, headers=hdr)
    assert r.get_json()["ok"] and store.event(eid)["status"] == "CONFIRME"
    actions = [a["action"] for a in store.audit_log()]
    assert "decision:CONFIRME" in actions and "reserve" in actions


def test_reservation_timeout(client):
    c, store, eid = client
    login(c, "op", "operator-pass-1")
    c.get(f"/alerts/{eid}")
    assert store.release_stale(time.time() + 16 * 60) == 1
    assert store.event(eid)["status"] == "NOUVEAU"


def test_plate_access_control_and_audit(client):
    c, store, eid = client
    tok = login(c, "op", "operator-pass-1")
    assert c.post(f"/api/alerts/{eid}/plate", json={"reason": "x"}, headers={"X-CSRF": tok}).status_code == 403
    c.get("/logout")
    tok = login(c, "admin", "admin-password-1")
    hdr = {"X-CSRF": tok}
    assert c.post(f"/api/alerts/{eid}/plate", json={"reason": ""}, headers=hdr).status_code == 400
    r = c.post(f"/api/alerts/{eid}/plate", json={"reason": "contrôle"}, headers=hdr).get_json()
    assert r["plate"] == "AB123CD"
    log = store.audit_log()
    assert any(a["action"] == "plate_reveal" and a["details"] == "contrôle" for a in log)
    assert any(a["action"] == "plate_denied" for a in log)
    # recherche par empreinte, et l'export ne contient jamais la plaque
    assert eid[:8] in c.get("/alerts?plate=ab 123 cd").get_data(as_text=True)
    exp = c.get("/export/events.csv").get_data(as_text=True)
    assert "AB123CD" not in exp and "speeding" in exp


def test_admin_pages_forbidden_for_operator(client):
    c, _, _ = client
    login(c, "op", "operator-pass-1")
    assert c.get("/admin/users").status_code == 403
    assert c.get("/api/state").get_json()["counts"]["NOUVEAU"] == 1
