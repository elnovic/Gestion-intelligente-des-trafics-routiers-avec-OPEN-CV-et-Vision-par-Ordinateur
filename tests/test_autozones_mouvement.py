"""Proposition de secours par mouvement.

ATTENTION : ces tests utilisent des scènes SYNTHÉTIQUES (rectangles qui roulent). Ils vérifient le
code, pas la qualité sur de vraies vidéos de drone ou de nuit, qui reste à essayer sur le PC.
"""
import cv2
import numpy as np
import pytest

from vision.realdata.autozones import default_proposal, propose_with_fallbacks
from vision.realdata.motion_tracks import motion_tracks


def _car(im, x, y, body):
    """Un véhicule vu du dessus avec un toit, un pare-brise et un coffre : il a de la texture, comme
    en vrai (un rectangle uniforme ne laisse voir que ses bords en mouvement)."""
    cv2.rectangle(im, (x, y), (x + 36, y + 18), body, -1)
    cv2.rectangle(im, (x + 9, y + 3), (x + 27, y + 15), tuple(int(c * 0.55) for c in body), -1)
    cv2.line(im, (x + 12, y + 3), (x + 12, y + 15), (255, 255, 255), 1)
    cv2.line(im, (x + 3, y + 9), (x + 33, y + 9), (30, 30, 30), 1)


def _scene(path, shaky=False, moving=True, seconds=40, fps=25, W=640, H=360):
    rng = np.random.default_rng(1)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    base = np.full((H, W, 3), 70, np.uint8)
    base[140:230] = 90                                  # la chaussée
    tex = cv2.GaussianBlur(rng.integers(0, 60, (H, W, 3), dtype=np.uint8), (0, 0), 3)   # décor texturé et fixe
    base = cv2.add(base, tex)
    for i in range(int(seconds * fps)):
        t = i / fps
        im = base.copy()
        if moving:
            for k in range(5):                           # sens 1 : de gauche à droite
                x = int(-60 + ((t * 70 + k * 180) % 900))
                _car(im, x, 150, (210, 210, 210))
            for k in range(5):                           # sens 2 : de droite à gauche
                x = int(W + 60 - ((t * 60 + k * 170) % 900))
                _car(im, x, 200, (40, 40, 200))
        im = cv2.add(im, rng.integers(0, 3, im.shape, dtype=np.uint8))
        if shaky:
            M = np.float32([[1, 0, rng.integers(-25, 25)], [0, 1, rng.integers(-25, 25)]])
            im = cv2.warpAffine(im, M, (W, H))
        w.write(im)
    w.release()


def test_motion_tracks_find_both_directions(tmp_path):
    v = tmp_path / "s.mp4"
    _scene(v)
    tr = motion_tracks(str(v), 640, seconds=30)
    assert len(tr) >= 6
    dx = [a[-1, 1] - a[0, 1] for a in tr.values()]
    assert any(d > 50 for d in dx) and any(d < -50 for d in dx)


def test_chain_uses_motion_when_yolo_has_nothing(tmp_path):
    v = tmp_path / "s.mp4"
    _scene(v)
    prop = propose_with_fallbacks({}, str(v), 640, 360, 640, seconds=30)
    assert prop["stats"]["methode"] == "mouvement"
    assert prop["stats"]["raisons"] and prop["stats"]["raisons"][0].startswith("YOLO")
    assert prop["lines"] and len(prop["stats"]["pistes_par_sens"]) == 2
    ys = [p[1] for l in prop["lines"] for p in l["points"]]
    assert all(100 < y < 260 for y in ys)               # la ligne est bien sur la chaussée


def test_chain_ends_with_default_line_flagged(tmp_path):
    v = tmp_path / "vide.mp4"
    _scene(v, moving=False, seconds=15)
    prop = propose_with_fallbacks({}, str(v), 640, 360, 640, seconds=10)
    assert prop["stats"]["methode"] == "defaut" and len(prop["stats"]["raisons"]) == 2
    assert prop["lines"][0]["points"] == default_proposal(640, 360)["lines"][0]["points"]


def test_shaky_camera_is_reported(tmp_path):
    v = tmp_path / "s.mp4"
    _scene(v, shaky=True, seconds=15)
    with pytest.raises(ValueError, match="caméra bouge"):
        motion_tracks(str(v), 640, seconds=10)


def test_record_probe_clip_from_a_source_then_failure_is_explicit(tmp_path):
    """Un flux est d'abord enregistré en clip (ici une vidéo locale jouée comme un flux), puis analysé à pleine vitesse."""
    from vision.realdata.autozones import record_probe_clip
    v = tmp_path / "s.mp4"
    _scene(v, seconds=14)
    path, got, spent = record_probe_clip(str(v), 12, str(tmp_path))
    assert path.exists() and got >= 8 and spent < 30
    with pytest.raises(SystemExit, match="ne répond pas"):
        record_probe_clip(str(tmp_path / "absent.mp4"), 12, str(tmp_path))
