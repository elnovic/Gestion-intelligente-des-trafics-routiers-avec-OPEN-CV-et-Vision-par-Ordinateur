from __future__ import annotations

import cv2
import numpy as np

from .analytics import CountingLine, LaneZone
from .types import Track

LIGHT = {"green": (60, 200, 60), "yellow": (0, 210, 255), "red": (40, 40, 230)}
LEVEL = {"fluide": (60, 200, 60), "dense": (0, 190, 255), "congestionne": (40, 40, 230)}


def _color(i: int):
    rng = np.random.default_rng(i * 7919)
    return tuple(int(c) for c in rng.integers(80, 255, 3))


def draw(frame: np.ndarray, tracks: list[Track], lines: list[CountingLine],
         zones: list[LaneZone], signal: dict | None, t: float, fps: float | None = None):
    img = frame.copy()
    over = img.copy()
    for z in zones:
        cv2.fillPoly(over, [z.poly], LEVEL[z.level])
    cv2.addWeighted(over, 0.22, img, 0.78, 0, img)

    lights = (signal or {}).get("lights", {})
    for z in zones:
        cv2.polylines(img, [z.poly], True, LEVEL[z.level], 2)
        x, y = z.poly[:, 0].min(), z.poly[:, 1].min()
        txt = f"{z.name}: {z.count} veh  occ {z.occupancy_smooth:.0%}  file {z.queue}"
        cv2.putText(img, txt, (int(x) + 4, int(y) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if z.name in lights:
            cv2.circle(img, (int(x) + 10, int(y) + 30), 8, LIGHT[lights[z.name]], -1)

    for ln in lines:
        p1, p2 = tuple(map(int, ln.p1)), tuple(map(int, ln.p2))
        cv2.line(img, p1, p2, (255, 0, 255), 2)
        cv2.putText(img, f"{ln.name}: {ln.total}", (p1[0] + 4, p1[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

    for tr in tracks:
        c = _color(tr.id)
        x1, y1, x2, y2 = tr.bbox.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        lab = f"#{tr.id} {tr.cls}"
        if tr.speed_kmh is not None:
            lab += f" {tr.speed_kmh:.0f}km/h"
        cv2.putText(img, lab, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
        pts = np.array([(e[1], e[2]) for e in tr.history], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, c, 1)

    hud = f"t={t:6.1f}s"
    if signal:
        hud += f" | phase {signal['phase']} [{signal['state']}] {signal['elapsed']:.0f}s" \
               f"/{signal['planned_green']:.0f}s"
    if fps:
        hud += f" | {fps:.0f} fps"
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, hud, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
