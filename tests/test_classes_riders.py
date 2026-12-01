"""Vote de catégorie pondéré par la surface et option « motards » (données construites pour tester le code)."""
import numpy as np

from vision.detection.yolo_tracker import rider_keep
from vision.tracking.track_store import TrackStore
from vision.types import Detection


def _feed(store, seq):
    for t, (box, cls, conf) in enumerate(seq):
        store.update([Detection(box, cls, conf, 1)], t * 0.2)
    return store.tracks[1]


def test_area_vote_keeps_truck_when_far_views_say_car():
    near = [((100, 300, 400, 700), "truck", 0.6)] * 3                       # vue proche, grand cadre
    far = [((200, 100 - i, 240, 140 - i), "car", 0.8) for i in range(10)]  # arrière lointain, petit
    assert _feed(TrackStore(class_vote="area"), near + far).cls == "truck"
    assert _feed(TrackStore(class_vote="conf"), near + far).cls == "car"     # ancien comportement


def test_rider_fast_person_counts_as_motorcycle_walker_does_not():
    fast = [((300, 500 - 25 * i, 330, 560 - 25 * i), "person", 0.5) for i in range(8)]   # 125 px/s, h 60
    slow = [((300, 500 - 5 * i, 330, 560 - 5 * i), "person", 0.5) for i in range(8)]     # 25 px/s
    assert _feed(TrackStore(rider_min_speed_h=1.2), fast).cls == "motorcycle"
    assert _feed(TrackStore(rider_min_speed_h=1.2), slow).cls == "person"


def test_rider_keep_drops_person_on_vehicle():
    xyxy = np.array([[100, 100, 200, 200], [120, 90, 160, 180], [400, 400, 420, 460]], float)
    cls = np.array([2, 0, 0])
    assert rider_keep(xyxy, cls).tolist() == [0, 2]


def test_zone_errors_in_french():
    from pydantic import ValidationError
    from vision.config import CameraConfig
    from vision.web.platform import explain_errors
    data = {"camera_id": "c", "name": "c", "source": {"uri": "x.mp4"},
            "lanes": [{"id": "L1", "polygon": [[0, 0], [10, 0], [10, 10]], "flow": [[5, 5], [5, 5]]}]}
    try:
        CameraConfig.model_validate(data)
    except ValidationError as exc:
        msg = explain_errors(exc, data)
    assert msg.startswith("Voie L1 (flèche du sens)") and "retracer" in msg


def test_rider_keep_excludes_cyclists():
    xyxy = np.array([[100, 100, 140, 200], [95, 140, 150, 210]], float)   # personne sur un vélo
    assert rider_keep(xyxy, np.array([0, 1])).tolist() == []
