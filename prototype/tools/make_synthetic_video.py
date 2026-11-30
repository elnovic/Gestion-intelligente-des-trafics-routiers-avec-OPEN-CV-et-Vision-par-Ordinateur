"""Génère une vidéo de carrefour simulé (vue zénithale) + vérité terrain JSON.

Permet de tester tout le pipeline hors-ligne et de mesurer la précision du
comptage et de la vitesse. Les véhicules respectent un feu à cycle fixe, ce qui
crée de vraies files d'attente.

  python tools/make_synthetic_video.py --out data/synthetic.mp4 --seconds 120
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np

W, H, FPS, PPM = 960, 540, 25, 10.0          # 10 px = 1 m

# voie : (nom, axe, sens, coordonnée transverse, ligne d'arrêt, phase, débit veh/s)
LANES = [
    ("EB", "x", +1, 295, 420, "EW", 0.24),
    ("WB", "x", -1, 245, 540, "EW", 0.20),
    ("SB", "y", +1, 455, 210, "NS", 0.12),
    ("NB", "y", -1, 505, 330, "NS", 0.10),
]
COUNT_AT = {"EB": 400, "WB": 560, "SB": 190, "NB": 350}   # position des lignes de comptage
CYCLE = [("EW", 22), ("EW_Y", 3), ("R1", 2), ("NS", 14), ("NS_Y", 3), ("R2", 2)]


def light_state(t: float) -> dict:
    total = sum(d for _, d in CYCLE)
    x = t % total
    for name, d in CYCLE:
        if x < d:
            break
        x -= d
    return {"EW": "green" if name == "EW" else "yellow" if name == "EW_Y" else "red",
            "NS": "green" if name == "NS" else "yellow" if name == "NS_Y" else "red"}


def background(rng) -> np.ndarray:
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (70, 120, 60)
    bg = cv2.add(bg, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
    road = (90, 90, 92)
    cv2.rectangle(bg, (0, 220), (W, 320), road, -1)
    cv2.rectangle(bg, (430, 0), (530, H), road, -1)
    tex = rng.integers(0, 12, (H, W, 1), dtype=np.uint8).repeat(3, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (0, 220), (W, 320), 1, -1)
    cv2.rectangle(mask, (430, 0), (530, H), 1, -1)
    bg[mask == 1] = cv2.add(bg, tex)[mask == 1]
    for x in range(0, W, 40):                                   # marquage axial
        if not 425 < x < 535:
            cv2.line(bg, (x, 270), (x + 20, 270), (220, 220, 220), 2)
    for y in range(0, H, 40):
        if not 215 < y < 325:
            cv2.line(bg, (480, y), (480, y + 20), (220, 220, 220), 2)
    for p1, p2 in [((420, 270), (420, 320)), ((540, 220), (540, 270)),
                   ((430, 210), (480, 210)), ((480, 330), (530, 330))]:
        cv2.line(bg, p1, p2, (240, 240, 240), 3)                # lignes d'arrêt
    return bg


class Car:
    _id = 0

    def __init__(self, lane, rng):
        Car._id += 1
        self.id = Car._id
        self.lane = lane
        name, axis, sgn, cross, stop, phase, _ = lane
        truck = rng.random() < 0.15
        self.cls = "truck" if truck else "car"
        self.L = float(rng.uniform(85, 100) if truck else rng.uniform(42, 58))
        self.Wd = 28.0 if truck else 24.0
        self.vmax = float(rng.uniform(9, 14) * PPM)           # px/s
        self.v = self.vmax
        start = -self.L if sgn > 0 else (W if axis == "x" else H) + self.L
        self.front = start + sgn * self.L                       # position de l'avant
        self.color = tuple(int(c) for c in rng.integers(30, 255, 3))
        if abs(int(np.mean(self.color)) - 90) < 25:
            self.color = (30, 60, 200)
        self.counted = False

    @property
    def center(self):
        name, axis, sgn, cross, *_ = self.lane
        c = self.front - self.lane[2] * self.L / 2
        return (c, cross) if axis == "x" else (cross, c)

    def rect(self):
        cx, cy = self.center
        if self.lane[1] == "x":
            return cx - self.L / 2, cy - self.Wd / 2, cx + self.L / 2, cy + self.Wd / 2
        return cx - self.Wd / 2, cy - self.L / 2, cx + self.Wd / 2, cy + self.L / 2


def simulate(out: str, seconds: float, seed: int):
    rng = np.random.default_rng(seed)
    bg = background(rng)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    dt = 1 / FPS
    cars: dict[str, list[Car]] = {l[0]: [] for l in LANES}
    gt = {"counts": {l[0]: 0 for l in LANES}, "classes": {l[0]: {} for l in LANES},
          "speeds_kmh": [], "spawned": {}, "fps": FPS, "px_per_meter": PPM, "seconds": seconds}
    A, B, GAP = 3.0 * PPM, 6.0 * PPM, 12.0
    for k in range(int(seconds * FPS)):
        t = k * dt
        lights = light_state(t)
        for lane in LANES:
            name, axis, sgn, cross, stop, phase, rate = lane
            q = cars[name]
            if rng.random() < rate * dt:
                c = Car(lane, rng)
                gt["spawned"][name] = gt["spawned"].get(name, 0) + 1
                if not q or sgn * (q[-1].front - sgn * q[-1].L - c.front) > c.L + GAP:
                    q.append(c)
            for i, c in enumerate(q):
                limit = math.inf
                if i > 0:                                        # véhicule devant
                    lead = q[i - 1]
                    limit = sgn * ((lead.front - sgn * lead.L) - c.front) - GAP
                d_stop = sgn * (stop - c.front) - 2
                if lights[phase] != "green" and d_stop > -1:
                    # au jaune, on passe si on ne peut plus s'arrêter confortablement
                    if not (lights[phase] == "yellow" and d_stop < c.v ** 2 / (2 * B)):
                        limit = min(limit, d_stop)
                v_allow = math.sqrt(max(0.0, 2 * B * max(limit, 0))) if limit < math.inf else c.vmax
                c.v = max(0.0, min(c.v + A * dt, c.vmax, v_allow))
                step = c.v * dt
                if limit < math.inf:
                    step = min(step, max(limit, 0))
                prev_center = c.center
                c.front += sgn * step
                pos = c.center[0] if axis == "x" else c.center[1]
                ppos = prev_center[0] if axis == "x" else prev_center[1]
                line = COUNT_AT[name]
                if not c.counted and (ppos - line) * (pos - line) <= 0 and ppos != pos:
                    c.counted = True
                    gt["counts"][name] += 1
                    gt["classes"][name][c.cls] = gt["classes"][name].get(c.cls, 0) + 1
                    gt["speeds_kmh"].append({"lane": name, "t": round(t, 2),
                                             "kmh": round(c.v / PPM * 3.6, 1)})
            size = W if axis == "x" else H
            cars[name] = [c for c in q if -200 < c.front < size + 200]

        frame = bg.copy()
        for q in cars.values():
            for c in q:
                x1, y1, x2, y2 = map(int, c.rect())
                cv2.rectangle(frame, (x1, y1), (x2, y2), c.color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), 1)
        # feux de la scène
        for (x, y), ph in [((405, 335), "EW"), ((555, 205), "EW"),
                           ((415, 195), "NS"), ((545, 345), "NS")]:
            col = {"green": (60, 200, 60), "yellow": (0, 210, 255), "red": (40, 40, 230)}
            cv2.circle(frame, (x, y), 7, col[lights[ph]], -1)
        noise = np.empty(frame.shape, np.int16)
        cv2.randn(noise, 0, 3)
        frame = cv2.add(frame, noise, dtype=cv2.CV_8U)
        vw.write(frame)
    vw.release()
    return gt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic.mp4")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    gt = simulate(a.out, a.seconds, a.seed)
    with open(a.out.rsplit(".", 1)[0] + "_groundtruth.json", "w") as f:
        json.dump(gt, f, indent=2)
    print("Vérité terrain :", gt["counts"])
