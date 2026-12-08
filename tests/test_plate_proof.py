"""Page de preuve de lecture de plaques.

Le lecteur est remplacé par un faux lecteur : ces tests vérifient le code de la page (envoi,
comparaison, droits, échecs affichés tels quels). Ils ne disent rien de la qualité de la lecture
réelle, qui ne se vérifie qu'avec FastALPR sur de vraies photos.
"""
import io

import cv2
import numpy as np
import pytest

from vision.privacy.vault import PlateVault, generate_master_key
from vision.web.app import create_app


class FakeReader:
    """Reproduit le contrat de PlateReader.read_crop sans modèle."""
    available = True
    ocr_model = "faux-modele-de-test"

    def __init__(self, vault, text="AB123CD", status="read"):
        self.vault, self.text, self.status = vault, text, status

    def read_crop(self, crop, assoc_id):
        box = [(20, 30, 120, 60)]
        if self.status == "read":
            return {"status": "read", "confidence": 0.93, **self.vault.protect(self.text, assoc_id)}, box
        if self.status == "no_plate":
            return {"status": "no_plate"}, []
        return {"status": self.status, "reason": "test"}, []


def photo_bytes():
    ok, buf = cv2.imencode(".jpg", np.full((200, 300, 3), 120, np.uint8))
    return buf.tobytes()


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    monkeypatch.setenv("TRAFIC_PLATE_KEY", generate_master_key())
    app = create_app(str(tmp_path / "instance"), start_ingester=False)
    app.config["TESTING"] = True
    ext = app.extensions["trafic"]
    ext["store"].create_user("op", "operator-pass-1", "operator", False)
    yield app, ext["plate_proof"], ext["vault"]
    ext["jobs"].stop_all()


def login(c, u, p):
    c.post("/login", data={"username": u, "password": p})
    with c.session_transaction() as s:
        return s["csrf"]


def upload(c, csrf, slot="1", expected="AB-123-CD"):
    return c.post(f"/api/plates/proof/{slot}", headers={"X-CSRF": csrf}, content_type="multipart/form-data",
                  data={"photo": (io.BytesIO(photo_bytes()), "p.jpg"), "expected": expected, "note": "photo de test"})


def test_empty_page_shows_invitation_not_blank(web):
    app, proof, vault = web
    c = app.test_client()
    login(c, "admin", "admin-password-1")
    html = c.get("/plaques").get_data(as_text=True)
    assert "Aucune photo pour l'instant" in html and "Lecture de plaques" in html


def test_match_and_mismatch(web):
    app, proof, vault = web
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")
    proof._factory = lambda: FakeReader(vault, "AB123CD")
    assert upload(c, csrf, "1", "AB-123-CD").get_json()["status"] == "read"
    assert "identique à la plaque saisie" in c.get("/plaques").get_data(as_text=True)
    proof._reader = None
    proof._factory = lambda: FakeReader(vault, "AB123CX")
    assert upload(c, csrf, "2", "AB-123-CD").get_json()["ok"]
    html = c.get("/plaques").get_data(as_text=True)
    assert "différente de la plaque saisie" in html


def test_failure_is_shown_as_failure(web):
    app, proof, vault = web
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")
    proof._factory = lambda: FakeReader(vault, status="no_plate")
    upload(c, csrf, "1")
    html = c.get("/plaques").get_data(as_text=True)
    assert "Aucune plaque détectée" in html and "identique" not in html


def test_text_requires_right_and_is_audited(web):
    app, proof, vault = web
    store = app.extensions["trafic"]["store"]
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")
    proof._factory = lambda: FakeReader(vault, "AB123CD")
    upload(c, csrf)
    r = c.post("/api/plates/proof/1/text", headers={"X-CSRF": csrf}).get_json()
    assert r["ok"] and r["read"] == "AB123CD" and r["expected"] == "AB123CD"
    assert any(a["action"] == "plate_view" for a in store.audit_log())
    op = app.test_client()
    ocsrf = login(op, "op", "operator-pass-1")
    d = op.post("/api/plates/proof/1/text", headers={"X-CSRF": ocsrf})
    assert d.status_code == 403
    assert any(a["action"] == "plate_denied" for a in store.audit_log())


def test_operator_gets_blurred_photo_and_cannot_upload(web):
    app, proof, vault = web
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")
    proof._factory = lambda: FakeReader(vault)
    upload(c, csrf)
    op = app.test_client()
    ocsrf = login(op, "op", "operator-pass-1")
    assert op.get("/plaques/photo/1").status_code == 200
    assert upload(op, ocsrf).status_code == 403
    # sans droit « plaques », seule la version pixellisée est servie
    blur = proof.path("1", "blur").read_bytes()
    assert op.get("/plaques/photo/1").data == blur


def test_rejects_non_image_and_unavailable_reader(web):
    app, proof, vault = web
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")
    r = c.post("/api/plates/proof/1", headers={"X-CSRF": csrf}, content_type="multipart/form-data",
               data={"photo": (io.BytesIO(b"pas une image"), "x.jpg")})
    assert r.status_code == 400 and "image" in r.get_json()["error"]
    # FastALPR absent : le résultat est « lecture indisponible », jamais un faux succès
    class Off:
        available = False
        def read_crop(self, crop, assoc_id):
            return {"status": "disabled", "reason": "FastALPR indisponible"}, []
    proof._factory = lambda: Off()
    upload(c, csrf)
    html = c.get("/plaques").get_data(as_text=True)
    assert "Lecture indisponible" in html and "FastALPR indisponible" in html


def test_uncertain_reading_gives_advice_and_expected_can_be_added_later(web):
    app, proof, vault = web
    c = app.test_client()
    csrf = login(c, "admin", "admin-password-1")

    class Unsure:
        available = True
        def read_crop(self, crop, assoc_id):
            return {"status": "unreadable", "confidence": 0.72}, [(20, 30, 120, 60)]
    proof._factory = lambda: Unsure()
    upload(c, csrf, expected="")
    html = c.get("/plaques").get_data(as_text=True)
    assert "Lecture trop incertaine" in html and "kanji" in html and "72 %" in html
    # lecture réussie, puis saisie de la plaque attendue après coup
    proof._reader = None
    proof._factory = lambda: FakeReader(vault, "PL123AK")
    upload(c, csrf, expected="")
    assert "aucune plaque saisie" in c.get("/plaques").get_data(as_text=True).lower()
    r = c.post("/api/plates/proof/1/expected", headers={"X-CSRF": csrf}, json={"expected": "PL-123-AK"}).get_json()
    assert r["ok"] and r["match"] is True
    r = c.post("/api/plates/proof/1/expected", headers={"X-CSRF": csrf}, json={"expected": "XX-000-XX"}).get_json()
    assert r["match"] is False


def test_default_plate_threshold_is_cautious():
    from vision.config import PlatesCfg
    assert PlatesCfg().min_confidence >= 0.8
