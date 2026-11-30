"""État des feux : boîte COCO « traffic light » (ou zone fixe) puis lecture de la couleur en HSV."""
from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

from .config import TrafficLightConfig
from .detection import Detection

# plages de teinte OpenCV (0-179)
HUES = {"red": [(0, 10), (165, 179)], "yellow": [(15, 35)], "green": [(40, 95)]}


def classify_color(crop: np.ndarray, min_frac: float = 0.02) -> str:
    """Couleur dominante des pixels lumineux et saturés : red | yellow | green | unknown."""
    if crop is None or crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lit = (hsv[..., 1] > 90) & (hsv[..., 2] > 140)
    h = hsv[..., 0]
    n = h.size
    scores = {}
    for name, ranges in HUES.items():
        m = np.zeros_like(lit)
        for lo, hi in ranges:
            m |= (h >= lo) & (h <= hi)
        scores[name] = float((m & lit).sum()) / n
    best = max(scores, key=scores.get)
    return best if scores[best] >= min_frac else "unknown"


class TrafficLightReader:
    def __init__(self, cfg: TrafficLightConfig, smooth: int = 5):
        self.cfg, self.name = cfg, cfg.name
        self.hist: deque = deque(maxlen=smooth)
        self.state = "unknown"
        self.state_since = 0.0

    def update(self, image: np.ndarray, dets: list[Detection], t: float) -> str:
        x1, y1, x2, y2 = self.cfg.roi
        # on préfère la boîte détectée par YOLO dans la zone, sinon la zone entière
        best = None
        for d in dets:
            if d.cls != "traffic_light":
                continue
            cx, cy = (d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2 and (best is None or d.conf > best.conf):
                best = d
        box = best.bbox.astype(int) if best is not None else (x1, y1, x2, y2)
        crop = image[max(box[1], 0):box[3], max(box[0], 0):box[2]]
        self.hist.append(classify_color(crop))
        state = Counter(self.hist).most_common(1)[0][0]
        if state != self.state:
            self.state, self.state_since = state, t
        return self.state

    def red_for(self, t: float) -> float:
        """Depuis combien de secondes le feu est rouge (0 sinon)."""
        return t - self.state_since if self.state == "red" else 0.0
