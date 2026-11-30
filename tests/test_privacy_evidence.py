import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from vision.config import EvidenceCfg
from vision.evidence.recorder import EvidenceRecorder, anonymize, plate_zone
from vision.privacy.vault import PlateVault
from vision.types import Event


def test_vault_roundtrip_and_fingerprint():
    v = PlateVault()
    tok = v.encrypt("ab-123-cd", "evt1")
    assert "AB123CD" not in tok and v.decrypt(tok, "evt1") == "AB123CD"
    assert v.fingerprint("AB 123 CD") == v.fingerprint("ab-123-cd") != v.fingerprint("AB-123-CE")
    with pytest.raises(InvalidTag):
        v.decrypt(tok, "autre-evenement")       # chiffré lié à l'événement


def test_anonymize_blurs_plate_zone():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    box = (50, 40, 250, 180)
    out = anonymize(img, [box], [])
    x1, y1, x2, y2 = (int(v) for v in plate_zone(box))
    assert out[y1:y2, x1:x2].std() < img[y1:y2, x1:x2].std() * 0.5
    assert np.array_equal(out[:30], img[:30])           # hors zone : inchangé


def test_recorder_writes_clip_and_thumbnail(tmp_path):
    ready = {}
    rec = EvidenceRecorder("cam", EvidenceCfg(dir=str(tmp_path), pre_s=1, post_s=1), fps=10,
                           on_ready=lambda i, e: ready.update({i: e}))
    ev = Event("cam", "speeding", "infraction", "high", 2.0, box=(10, 10, 60, 60))
    for i in range(40):
        t = i / 10
        rec.push(t, np.full((120, 160, 3), i * 5 % 255, np.uint8), [(10, 10, 60, 60)])
        if i == 20:
            rec.trigger(ev, [])
    rec.flush()
    assert ready[ev.id]["status"] == "ready" and 15 <= ready[ev.id]["frames"] <= 25
    assert (tmp_path / ev.evidence["clip"]).stat().st_size > 0 and (tmp_path / ev.evidence["thumbnail"]).exists()
