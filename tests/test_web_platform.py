"""Tests de la plateforme web (envoi de vidéo, zones, traitements, direct, rapports).

Les vidéos utilisées ici sont générées pour tester le code : aucun chiffre n'en est tiré.
"""
import sys
import time

import cv2
import numpy as np
import pytest
import yaml

from vision.realdata.addvideo import slug
from vision.web.app import create_app
from vision.web.jobs import JobManager
from vision.web.platform import md_to_html


def _video(path, n=30, fps=15):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        im = np.full((240, 320, 3), 60, np.uint8)
        cv2.rectangle(im, (10 + 5 * i, 100), (50 + 5 * i, 130), (200, 200, 200), -1)
        w.write(im)
    w.release()


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    app = create_app(str(tmp_path / "instance"), start_ingester=False)
    app.config["TESTING"] = True
    store = app.extensions["trafic"]["store"]
    store.create_user("op", "operator-pass-1", "operator", False)
    yield app, tmp_path
    app.extensions["trafic"]["jobs"].stop_all()


def login(c, u, p):
    c.post("/login", data={"username": u, "password": p})
    with c.session_transaction() as s:
        return s["csrf"]


def test_slug_accents():
    assert slug("Carrefour Ganhi – matin") == "carrefour_ganhi_matin"
    assert slug("Essai synthétique") == "essai_synthetique"


def test_upload_zones_and_frame(web):
    app, tmp = web
    c = app.test_client()
    tok = login(c, "admin", "admin-password-1")
    _video(tmp / "clip.mp4")
    rv = c.post("/videos/upload", data={"csrf": tok, "name": "Carrefour Été", "source": "test",
                                        "video": (open(tmp / "clip.mp4", "rb"), "clip.mp4")},
                content_type="multipart/form-data")
    assert rv.status_code == 302 and rv.headers["Location"].endswith("/cameras/carrefour_ete/zones")
    cfgp = tmp / "configs/cameras/carrefour_ete.yaml"
    assert cfgp.exists() and not any((tmp / "instance/uploads").iterdir())   # déplacée dans data/clips
    assert list((tmp / "data/clips/carrefour_ete").glob("*.mp4"))
    assert c.get("/cameras/carrefour_ete/zones").status_code == 200
    fr = c.get("/cameras/carrefour_ete/frame.jpg")
    assert fr.status_code == 200 and fr.data[:2] == b"\xff\xd8"
    # zones invalides refusées, fiche inchangée
    bad = {"lanes": [], "lines": [{"id": "C1", "points": [[5, 5], [5, 5]]}], "no_stopping_zones": [],
           "traffic_lights": []}
    rv = c.post("/api/cameras/carrefour_ete/zones", json=bad, headers={"X-CSRF": tok})
    assert rv.status_code == 400 and yaml.safe_load(cfgp.read_text())["lines"] == []
    good = {"lanes": [{"id": "L1", "polygon": [[0, 0], [100, 0], [100, 100]], "flow": [[10, 10], [10, 90]],
                       "speed_limit_kmh": 50, "stop_anomalous": True}],
            "lines": [{"id": "C1", "points": [[0, 120], [300, 120]], "positive_label": "approche",
                       "negative_label": "eloignement"}],
            "no_stopping_zones": [{"id": "Z1", "polygon": [[0, 0], [10, 0], [10, 10]]}],
            "traffic_lights": [{"id": "F1", "roi": [1, 1, 5, 10], "stop_line": [[0, 50], [50, 50]], "lanes": ["L1"]}]}
    rv = c.post("/api/cameras/carrefour_ete/zones", json=good, headers={"X-CSRF": tok})
    assert rv.json["ok"]
    d = yaml.safe_load(cfgp.read_text())
    assert d["lines"][0]["positive_label"] == "approche" and d["detector"]["device"] == "xpu"
    assert (tmp / "configs/cameras/carrefour_ete.yaml.bak").exists()
    page = c.get("/videos").get_data(as_text=True)
    assert "Carrefour Été" in page and "1 voies" in page
    # opérateur : lecture seule
    c2 = app.test_client()
    tok2 = login(c2, "op", "operator-pass-1")
    assert c2.get("/cameras/carrefour_ete/zones").status_code == 403
    assert c2.post("/api/jobs/start", json={"kind": "live", "camera_id": "carrefour_ete"},
                   headers={"X-CSRF": tok2}).status_code == 403
    assert c2.get("/camera/carrefour_ete").status_code == 200
    # la page du direct embarque les lignes de la fiche (dessinées par la page, indépendamment du moteur)
    live = c.get("/camera/carrefour_ete").get_data(as_text=True)
    assert "const GEO=" in live and '"C1"' in live and "120" in live
    # la page de calibration garde un brouillon des points non validés
    assert "calib_draft_" in c.get("/admin/calibrate/carrefour_ete").get_data(as_text=True)


def test_upload_rejects_other_files(web):
    app, tmp = web
    c = app.test_client()
    tok = login(c, "admin", "admin-password-1")
    (tmp / "x.exe").write_bytes(b"MZ")
    c.post("/videos/upload", data={"csrf": tok, "name": "x", "video": (open(tmp / "x.exe", "rb"), "x.exe")},
           content_type="multipart/form-data")
    assert not (tmp / "configs/cameras/x.yaml").exists()


def test_job_requires_zones(web):
    app, tmp = web
    c = app.test_client()
    tok = login(c, "admin", "admin-password-1")
    _video(tmp / "clip.mp4")
    c.post("/videos/upload", data={"csrf": tok, "name": "cam", "video": (open(tmp / "clip.mp4", "rb"), "c.mp4")},
           content_type="multipart/form-data")
    rv = c.post("/api/jobs/start", json={"kind": "analyse", "camera_id": "cam"}, headers={"X-CSRF": tok})
    assert rv.status_code == 400 and "voie" in rv.json["error"]


def test_job_manager_lifecycle(tmp_path, monkeypatch):
    jm = JobManager(tmp_path, tmp_path / "jobs")
    monkeypatch.setattr(jm, "_command", lambda *a: [sys.executable, "-c",
                                                    "import time; print('bonjour', flush=True); time.sleep(30)"])
    j = jm.start("live", "cam", "cfg.yaml")
    with pytest.raises(RuntimeError):
        jm.start("analyse", "cam", "cfg.yaml")          # une seule tâche par caméra
    for _ in range(50):
        if "bonjour" in j.tail():
            break
        time.sleep(0.1)
    assert "bonjour" in j.tail() and j.status == "en cours"
    assert jm.stop(j.id) and j.status == "arrêté"
    monkeypatch.setattr(jm, "_command", lambda *a: [sys.executable, "-c", "raise SystemExit(3)"])
    j2 = jm.start("analyse", "cam", "cfg.yaml")
    j2.proc.wait(10)
    jm.poll()
    assert j2.status == "échec" and j2.returncode == 3


def test_live_image_and_reports(web):
    app, tmp = web
    c = app.test_client()
    login(c, "op", "operator-pass-1")
    assert c.get("/live/cam1.jpg").status_code == 404
    d = tmp / "data/out/cam1"
    d.mkdir(parents=True)
    ok, buf = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))
    (d / "live.jpg").write_bytes(buf.tobytes())
    assert c.get("/live/cam1.jpg").status_code == 200
    assert c.get("/camera/inconnue").status_code == 404
    r = tmp / "resultats/essai_a"
    r.mkdir(parents=True)
    (r / "rapport.md").write_text("# Rapport\n\n| a | b |\n|---|---|\n| 1 | **2** |\n\n- point\n",
                                  encoding="utf-8-sig")
    assert "essai_a" in c.get("/rapports").get_data(as_text=True)
    body = c.get("/rapports/essai_a").get_data(as_text=True)
    assert "<table>" in body and "<b>2</b>" in body


def test_md_to_html_escapes():
    h = md_to_html("# T\n<script>x</script>\n| <i> |\n|---|\n| y |")
    assert "<script>" not in h and "&lt;i&gt;" in h


def test_public_mode_cookie(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    app = create_app(str(tmp_path / "instance"), start_ingester=False, public=True)
    c = app.test_client()
    rv = c.post("/login", data={"username": "admin", "password": "admin-password-1"},
                headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in rv.headers["Set-Cookie"]
    rv = app.test_client().post("/login", data={"username": "admin", "password": "admin-password-1"})
    assert "Secure" not in rv.headers["Set-Cookie"]              # http://localhost reste utilisable
    for _ in range(5):
        c.post("/login", data={"username": "admin", "password": "faux"})
    assert c.post("/login", data={"username": "admin", "password": "admin-password-1"}).status_code == 429
    app.extensions["trafic"]["jobs"].stop_all()


def test_stream_frame_from_source(tmp_path):
    """L'éditeur de zones obtient une image d'un flux (ici un fichier lu comme un flux, via ffmpeg)."""
    from vision.realdata.player import stream_frame
    v = tmp_path / "v.mp4"
    _video(v)
    img = stream_frame(str(v), 160)
    assert img.shape[1] == 160
    with pytest.raises(RuntimeError):
        stream_frame(str(tmp_path / "absent.mp4"), 160)
