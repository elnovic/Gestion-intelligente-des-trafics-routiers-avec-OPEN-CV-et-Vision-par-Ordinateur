"""Portails 511 : lecture du format de l'API, clé jamais écrite, page d'ajout (réponses construites)."""
import json

import pytest
import yaml

from vision.sources import discovery_511 as d5

PAYLOAD = [
    {"Id": 101, "Name": "I-75 at Northside Dr", "Roadway": "I-75", "Direction": "Northbound",
     "Latitude": 33.8, "Longitude": -84.4,
     "Views": [{"Id": 1, "Url": "https://ex/img1.jpg", "Status": "Enabled", "Description": "I-75 N",
                "VideoUrl": "https://ex/live/101/playlist.m3u8"}]},
    {"Id": 102, "Name": "SR154 image only", "Roadway": "SR154", "Direction": "None",
     "Views": [{"Id": 2, "Url": "https://ex/img2.jpg", "Status": "Enabled", "Description": "SR154"}]},
    {"Id": 103, "Name": "désactivée", "Views": [{"Id": 3, "Url": "x", "Status": "Disabled"}]},
    {"Id": 104, "Name": "champ non documenté", "Views": [{"Id": 4, "Url": "y", "Status": "Enabled",
                                                         "Stream": "https://ex/104/index.M3U8?t=1"}]},
]


def test_parse_video_and_image_only():
    cams = {c.id: c for c in d5.parse_cameras("ga", PAYLOAD)}
    assert set(cams) == {"101", "102", "104"}
    assert cams["101"].video_url.endswith(".m3u8") and cams["101"].direction == "Northbound"
    assert cams["102"].video_url is None                       # image fixe : inutilisable
    assert "M3U8" in cams["104"].video_url
    assert d5.field_names(PAYLOAD)["vue"][:2] == ["Description", "Id"]


def test_key_from_env_and_redacted(monkeypatch, tmp_path):
    monkeypatch.delenv("TRAFIC_511_GA_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TRAFIC_511_GA_KEY"):
        d5.get_key("ga")
    monkeypatch.setenv("TRAFIC_511_GA_KEY", "SECRET123")

    def boom(url, timeout=20):
        assert "key=SECRET123" in url
        raise OSError(f"HTTP 401 for {url}")
    monkeypatch.setattr(d5, "_get_json", boom)
    with pytest.raises(RuntimeError) as e:
        d5.fetch("ga")
    assert "SECRET123" not in str(e.value)
    monkeypatch.setattr(d5, "_get_json", lambda url, timeout=20: PAYLOAD)
    data = d5.refresh_cache("ga", cache_dir=tmp_path)
    assert "SECRET123" not in (tmp_path / "ga_cameras.json").read_text()
    p = d5.write_camera_stub(data["cameras"][0], tmp_path / "cfg", fps=15)
    txt = p.read_text()
    assert "SECRET123" not in txt and "33.8" in txt
    d = yaml.safe_load(txt)
    assert d["source"]["kind"] == "hls" and d["source"]["target_fps"] == 7.5 and d["camera_id"] == "ga101"


def test_search():
    cams = [vars(c) for c in d5.parse_cameras("ga", PAYLOAD)]
    assert [c["id"] for c in d5.search(cams, "i-75 north")] == ["101"]
    assert len(d5.search(cams, "", only_video=False)) == 3


def test_web_add_511(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAFIC_ADMIN_PASSWORD", "admin-password-1")
    monkeypatch.setenv("TRAFIC_511_GA_KEY", "SECRET123")
    monkeypatch.setattr(d5, "_get_json", lambda url, timeout=20: PAYLOAD)
    monkeypatch.setattr(d5, "probe", lambda url, timeout=25: {"ok": True, "width": 480, "height": 270, "fps": 15.0})
    from vision.web.app import create_app
    app = create_app(str(tmp_path / "instance"), start_ingester=False)
    jm = app.extensions["trafic"]["jobs"]
    started = []
    monkeypatch.setattr(jm, "start", lambda kind, cid, cfg, video=None, then=None: started.append((kind, cid)))
    c = app.test_client()
    c.post("/login", data={"username": "admin", "password": "admin-password-1"})
    with c.session_transaction() as s:
        tok = s["csrf"]
    assert "Pas encore de liste" in c.get("/cameras511").get_data(as_text=True)
    c.post("/cameras511/refresh", data={"csrf": tok, "portal": "ga"})
    page = c.get("/cameras511?q=I-75").get_data(as_text=True)
    assert "I-75 N" in page and "SR154" not in page and "SECRET123" not in page
    assert c.post("/api/cameras511/probe", json={"portal": "ga", "id": "101"}, headers={"X-CSRF": tok}).json["ok"]
    rv = c.post("/cameras511/add", data={"csrf": tok, "portal": "ga", "id": "101"})
    assert rv.status_code == 302 and rv.headers["Location"].endswith("/cameras/ga101/zones")
    assert started == [("autozones", "ga101")]
    assert (tmp_path / "configs/cameras/ga101.yaml").exists()
    assert "Déjà ajoutée" in c.get("/cameras511?q=I-75").get_data(as_text=True)


CALTRANS = {"data": [
    {"cctv": {"index": "1", "inService": "true",
              "location": {"district": "7", "locationName": "I-405 : Sepulveda", "nearbyPlace": "Los Angeles",
                           "latitude": "34.05", "longitude": "-118.44", "direction": "North", "route": "I-405"},
              "imageData": {"imageDescription": "", "streamingVideoURL": "https://wzmedia.dot.ca.gov/D7/x.stream/playlist.m3u8",
                            "static": {"currentImageURL": "https://cwwp2.dot.ca.gov/data/d7/cctv/image/x.jpg"}}}},
    {"cctv": {"index": "2", "inService": "true", "location": {"district": "7", "locationName": "image seule"},
              "imageData": {"streamingVideoURL": "Not Reported", "static": {}}}},
    {"cctv": {"index": "3", "inService": "false", "location": {"district": "7"}, "imageData": {}}},
]}


def test_caltrans_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("TRAFIC_511_CA_KEY", raising=False)
    calls = []

    def fake(url, timeout=20):
        calls.append(url)
        return CALTRANS if "d7/" in url else {"data": []}
    monkeypatch.setattr(d5, "_get_json", fake)
    data = d5.refresh_cache("ca", cache_dir=tmp_path)
    assert any(u.endswith("/data/d7/cctv/cctvStatusD07.json") for u in calls) and len(calls) == 12
    cams = {c["id"]: c for c in data["cameras"]}
    assert set(cams) == {"d7-1", "d7-2"}
    assert cams["d7-1"]["video_url"].endswith(".m3u8") and cams["d7-1"]["lat"] == 34.05
    assert cams["d7-2"]["video_url"] is None
    assert d5.stub_id(cams["d7-1"]) == "cad7-1"
