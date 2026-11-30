"""Scène de test simulée (section 4.1) : route à 4 voies + accotement, vue en perspective.

Le générateur produit, de façon déterministe (graine fixe) :
  * une vidéo (1280x720, 15 images/s) ;
  * la vérité terrain exacte : boîtes par image (format MOT), franchissements de la
    ligne de comptage avec vitesses réelles, événements attendus avec leur instant ;
  * la fiche caméra YAML et une calibration (points saisis à 0,5 px près).

Scénario (≈ 280 s) : trafic normal, excès de vitesse, contresens, arrêt interdit sur
l'accotement, feu rouge grillé, véhicule arrêté, congestion, source figée, caméra déplacée.
Les véhicules suivent le modèle de conduite IDM (distances de sécurité, arrêt au feu).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from ..geometry.calibration import CalibrationStore, GroundCalibration

W, H = 1280, 720            # image originale
ANALYSIS_W = 960
FPS = 15.0
ROAD_X, ROAD_Y = 17.0, 60.0  # emprise au sol (m)
PPM = 24.0                   # pixels par mètre du plan de dessus
STOP_Y = 38.0
COUNT_Y = 15.0
LIMIT_KMH = 50.0

# Coins du sol (m) -> image originale (px)
WORLD_CORNERS = np.float32([[0, 0], [ROAD_X, 0], [ROAD_X, ROAD_Y], [0, ROAD_Y]])
IMAGE_CORNERS = np.float32([[300, 715], [1070, 715], [790, 185], [520, 185]])

LANES = {  # x_min, x_max, sens (+1 vers le nord / s'éloigne, -1 vers le sud / s'approche)
    "L1": (0.0, 3.5, -1), "L2": (3.5, 7.0, -1), "L3": (7.0, 10.5, 1), "L4": (10.5, 14.0, 1),
    "S": (14.0, 17.0, 1),
}
SIZES = {"car": (1.8, 4.5), "motorcycle": (0.8, 2.1), "truck": (2.5, 8.0), "bus": (2.55, 12.0)}
LIGHT_ROI = (1150, 70, 34, 86)  # x, y, w, h dans l'image originale
CYCLE = (20.0, 3.0, 17.0)       # vert, orange, rouge


def light_color(t: float) -> str:
    g, y, r = CYCLE
    m = t % (g + y + r)
    return "green" if m < g else ("yellow" if m < g + y else "red")


@dataclass
class Vehicle:
    id: int
    lane: str
    cls: str
    y: float                       # position du centre le long de la route (m)
    v: float                       # vitesse (m/s), >= 0, dans le sens de circulation
    v0: float                      # vitesse désirée
    direction: int                 # +1 vers y croissant
    color: Tuple[int, int, int]
    ignore_red: bool = False
    stop_at: Optional[float] = None
    stop_duration: float = 0.0
    stop_started: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    light_decision: Optional[str] = None
    counted: bool = False
    T: float = 1.2          # temps inter-véhiculaire désiré (IDM)
    s0: float = 2.0         # distance minimale à l'arrêt

    @property
    def size(self):
        return SIZES[self.cls]

    @property
    def x(self) -> float:
        a, b, _ = LANES[self.lane]
        return (a + b) / 2

    def front(self) -> float:
        return self.y + self.direction * self.size[1] / 2

    def rear(self) -> float:
        return self.y - self.direction * self.size[1] / 2

    def near_edge(self) -> float:
        return self.y - self.size[1] / 2


class Scenario:
    """Trafic IDM + événements scriptés. ``step(t, dt)`` fait avancer la simulation."""

    def __init__(self, seed: int = 7, duration: float = 280.0):
        self.rng = np.random.default_rng(seed)
        self.duration = duration
        self.vehicles: List[Vehicle] = []
        self.next_id = 1
        self.gt_events: List[dict] = []
        self.crossings: List[dict] = []
        self.next_spawn = {k: float(self.rng.uniform(0, 3)) for k in ("L1", "L2", "L3", "L4")}
        self.blocked: Dict[str, List[Tuple[float, float]]] = {
            "L3": [(50.0, 75.0)],          # contresens dans L3
            "L4": [(12.0, 21.0), (94.0, 106.0)],  # voie libre devant l'excès de vitesse / le feu grillé
            "L2": [(62.0, 71.0)],          # voie libre devant l'excès de vitesse
            "L1": [(103.0, 158.0)],        # véhicule arrêté dans L1 (les autres l'évitent)
        }
        self.scripted = [
            (20.0, dict(lane="L4", cls="car", v0=78 / 3.6, tags=["speeding"])),
            (30.0, dict(lane="S", cls="car", v0=30 / 3.6, stop_at=30.0, stop_duration=15.0,
                        tags=["no_stopping"])),
            (60.0, dict(lane="L3", cls="car", v0=35 / 3.6, direction=-1, tags=["wrong_way"])),
            (70.0, dict(lane="L2", cls="car", v0=70 / 3.6, tags=["speeding"])),
            (105.5, dict(lane="L4", cls="car", v0=46 / 3.6, ignore_red=True, tags=["red_light"])),
            (108.0, dict(lane="L1", cls="truck", v0=40 / 3.6, stop_at=24.0, stop_duration=40.0,
                         tags=["stopped_vehicle"])),
        ]
        self.congestion = (140.0, 240.0, "L2")

    # ------------------------------------------------------------------ apparition
    def _blocked(self, lane: str, t: float) -> bool:
        return any(a <= t < b for a, b in self.blocked.get(lane, []))

    def _spawn(self, t: float, lane: str, cls: str, v0: float, direction: Optional[int] = None,
               **kw) -> Vehicle:
        d = LANES[lane][2] if direction is None else direction
        L = SIZES[cls][1]
        y = -L / 2 - 0.5 if d > 0 else ROAD_Y + L / 2 + 0.5
        col = tuple(int(c) for c in self.rng.choice([[40, 40, 200], [200, 60, 40], [30, 160, 230],
                                                     [230, 230, 230], [20, 20, 20], [60, 150, 60],
                                                     [150, 80, 160], [0, 200, 255]]))
        v = Vehicle(self.next_id, lane, cls, y, v0, v0, d, col, **kw)
        self.next_id += 1
        self.vehicles.append(v)
        return v

    def _entry_free(self, lane: str, direction: int, need: float) -> Tuple[bool, Optional[Vehicle]]:
        same = [v for v in self.vehicles if v.lane == lane and v.direction == direction]
        if not same:
            return True, None
        last = min(same, key=lambda v: v.y) if direction > 0 else max(same, key=lambda v: v.y)
        gap = last.rear() - 0.0 if direction > 0 else ROAD_Y - last.rear()
        return gap > need, last

    def _maybe_spawn(self, t: float) -> None:
        for when, spec in list(self.scripted):
            if t >= when:
                self.scripted.remove((when, spec))
                self._spawn(t, **spec)
        c0, c1, clane = self.congestion
        for lane in ("L1", "L2", "L3", "L4"):
            if t < self.next_spawn[lane] or self._blocked(lane, t):
                continue
            jam = lane == clane and c0 <= t < c1
            cls = "car" if jam else str(self.rng.choice(["car"] * 14 + ["truck", "motorcycle", "bus"]))
            ok, last = self._entry_free(lane, LANES[lane][2], 9.0 if not jam else 2.0)
            if not ok:
                continue
            v0 = (9 if jam else self.rng.uniform(38, 48)) / 3.6
            v = self._spawn(t, lane, cls, v0)
            if jam:                          # bouchon : conducteurs collés (forte densité)
                v.T, v.s0 = 0.6, 1.5
            if last is not None:
                v.v = min(v.v, last.v)
            self.next_spawn[lane] = t + (self.rng.uniform(0.6, 1.0) if jam else self.rng.uniform(4.0, 9.0))

    # ------------------------------------------------------------------ dynamique
    def _leader_gap(self, veh: Vehicle) -> Tuple[float, float]:
        """Distance libre et vitesse de l'obstacle devant (véhicule, feu, point d'arrêt)."""
        best = (1e9, veh.v)
        for o in self.vehicles:
            if o is veh or o.lane != veh.lane:
                continue
            if o.direction != veh.direction:
                continue
            ahead = (o.y - veh.y) * veh.direction
            if ahead > 0:
                gap = ahead - (o.size[1] + veh.size[1]) / 2
                if gap < best[0]:
                    best = (gap, o.v)
        return best

    def step(self, t: float, dt: float) -> None:
        self._maybe_spawn(t)
        color = light_color(t)
        for veh in self.vehicles:
            gap, lv = self._leader_gap(veh)
            # feu (voies nord L3/L4 uniquement)
            if veh.lane in ("L3", "L4") and veh.direction > 0 and veh.front() < STOP_Y:
                d_line = STOP_Y - veh.front()
                if color == "green":
                    veh.light_decision = None
                elif veh.light_decision is None:
                    can_stop = d_line > veh.v ** 2 / (2 * 4.5)
                    veh.light_decision = "stop" if (can_stop and not veh.ignore_red) else "go"
                if veh.light_decision == "stop" and color != "green" and d_line - 0.5 < gap:
                    gap, lv = d_line - 0.5, 0.0
            # arrêt scripté
            if veh.stop_at is not None:
                d_stop = (veh.stop_at - veh.y) * veh.direction
                if veh.stop_started is None and d_stop <= 0.6 and veh.v < 0.3:
                    veh.stop_started = t
                if veh.stop_started is not None:
                    if t - veh.stop_started < veh.stop_duration:
                        gap, lv = 0.0, 0.0
                        veh.v = 0.0
                    else:
                        veh.stop_at = None
                elif d_stop > -1 and d_stop + 2.0 < gap:
                    gap, lv = max(0.0, d_stop) + veh.s0, 0.0   # IDM s'arrête à s0 de l'obstacle
            # IDM
            a, b, s0, T = 1.8, 3.0, veh.s0, veh.T
            dv = veh.v - lv
            s_star = s0 + max(0.0, veh.v * T + veh.v * dv / (2 * math.sqrt(a * b)))
            s = max(gap, 0.1)
            acc = a * (1 - (veh.v / max(veh.v0, 0.1)) ** 4 - (s_star / s) ** 2)
            acc = max(acc, -9.0)
            veh.v = max(0.0, veh.v + acc * dt)
            if gap <= 0.05 and lv == 0.0:
                veh.v = 0.0
            prev_y = veh.y
            prev_ref = veh.near_edge()
            veh.y += veh.direction * veh.v * dt
            self._record(veh, t, prev_y, prev_ref)
        self.vehicles = [v for v in self.vehicles if -15 < v.y < ROAD_Y + 15]
        self._congestion_truth(t)

    def _congestion_truth(self, t: float) -> None:
        """Vérité terrain : occupation longitudinale > 35 % et vitesse < 15 km/h pendant 60 s."""
        lane = self.congestion[2]
        vs = [v for v in self.vehicles if v.lane == lane]
        iv = sorted((max(0.0, v.y - v.size[1] / 2), min(ROAD_Y, v.y + v.size[1] / 2)) for v in vs)
        cov, end = 0.0, -1.0
        for a, b in iv:
            if b <= a:
                continue
            cov += (b - max(a, end)) if b > end else 0.0
            end = max(end, b)
        occ = cov / ROAD_Y
        slow = bool(vs) and np.mean([v.v for v in vs]) * 3.6 < 15
        st = self.__dict__.setdefault("_cong", {"since": None, "done": False})
        if occ > 0.35 and slow:
            st["since"] = t if st["since"] is None else st["since"]
            if not st["done"] and t - st["since"] >= 60.0:
                st["done"] = True
                self.gt_events.append({"type": "congestion", "t": round(t, 2), "zone": lane,
                                       "gt_id": None, "tolerance_s": 20.0})
        else:
            st["since"] = None

    def _record(self, veh: Vehicle, t: float, prev_y: float, prev_ref: float) -> None:
        ref = veh.near_edge()
        if veh.lane != "S" and not veh.counted and (prev_ref - COUNT_Y) * (ref - COUNT_Y) <= 0 \
                and prev_ref != ref:
            veh.counted = True
            self.crossings.append({"t": round(t, 3), "gt_id": veh.id, "lane": veh.lane, "cls": veh.cls,
                                   "direction": "nord" if ref > prev_ref else "sud",
                                   "speed_kmh": round(veh.v * 3.6, 2)})
        tags = veh.tags
        if "red_light" in tags and (prev_y - STOP_Y + veh.size[1] / 2) < 0 <= (veh.front() - STOP_Y):
            self._gt("red_light", t, veh, zone="F1")
        if "speeding" in tags and "speeding_done" not in tags and 5.0 < veh.near_edge() < 45.0:
            tags.append("speeding_done")
            self._gt("speeding", t + 1.5, veh, zone=veh.lane, speed_kmh=round(veh.v0 * 3.6, 1))
        if "wrong_way" in tags and "ww_done" not in tags and veh.y < ROAD_Y - 10:
            tags.append("ww_done")
            self._gt("wrong_way", t + 1.0, veh, zone=veh.lane)
        if veh.stop_started is not None and "stop_done" not in tags:
            tags.append("stop_done")
            if "no_stopping" in tags:
                self._gt("no_stopping", veh.stop_started + 10.0, veh, zone="Z1")
            if "stopped_vehicle" in tags:
                self._gt("stopped_vehicle", veh.stop_started + 30.0, veh, zone=veh.lane)

    def _gt(self, typ: str, t: float, veh: Optional[Vehicle], **kw) -> None:
        self.gt_events.append({"type": typ, "t": round(t, 2), "gt_id": veh.id if veh else None, **kw})


class Renderer:
    def __init__(self, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.Hwi = cv2.getPerspectiveTransform(WORLD_CORNERS, IMAGE_CORNERS)   # sol -> image
        cw, ch = int(ROAD_X * PPM), int(ROAD_Y * PPM)
        # plan de dessus : origine en bas à gauche (y du sol vers le haut)
        S = np.float32([[1 / PPM, 0, 0], [0, -1 / PPM, ROAD_Y], [0, 0, 1]])
        self.Hci = (self.Hwi @ S).astype(np.float64)                             # canevas -> image
        road = np.full((ch, cw, 3), 92, np.uint8)
        road = cv2.add(road, rng.integers(0, 18, road.shape, dtype=np.uint8))
        self.canvas_bg = self._markings(road)
        # décor fixe riche en points d'intérêt (immeubles, végétation) pour le contrôle de scène
        bg = np.zeros((H, W, 3), np.uint8)
        bg[:] = (70, 110, 80)
        bg = cv2.add(bg, rng.integers(0, 40, bg.shape, dtype=np.uint8))
        for _ in range(140):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            w, h = int(rng.integers(20, 120)), int(rng.integers(20, 160))
            c = tuple(int(v) for v in rng.integers(40, 230, 3))
            cv2.rectangle(bg, (x, y), (x + w, y + h), c, -1)
            for _ in range(4):
                wx, wy = x + int(rng.integers(0, max(1, w))), y + int(rng.integers(0, max(1, h)))
                cv2.rectangle(bg, (wx, wy), (wx + 6, wy + 8), (220, 230, 240), -1)
        cv2.rectangle(bg, (0, 0), (W, 150), (200, 170, 140), -1)     # ciel
        for _ in range(25):
            x = int(rng.integers(0, W))
            cv2.rectangle(bg, (x, 60 + int(rng.integers(0, 60))), (x + int(rng.integers(30, 90)), 185),
                          tuple(int(v) for v in rng.integers(60, 200, 3)), -1)
        self.background = bg
        mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), self.Hci, (W, H),
                                   flags=cv2.INTER_NEAREST)
        self.road_mask = mask > 0

    def _markings(self, road: np.ndarray) -> np.ndarray:
        def X(x):
            return int(x * PPM)

        def Y(y):
            return int((ROAD_Y - y) * PPM)
        white, yellow = (235, 235, 235), (40, 200, 230)
        for y in np.arange(0, ROAD_Y, 6.0):
            for x in (3.5, 10.5):
                cv2.line(road, (X(x), Y(y)), (X(x), Y(y + 3)), white, 3)
        cv2.line(road, (X(6.9), 0), (X(6.9), Y(0)), yellow, 3)
        cv2.line(road, (X(7.1), 0), (X(7.1), Y(0)), yellow, 3)
        cv2.line(road, (X(14.0), 0), (X(14.0), Y(0)), white, 4)
        cv2.line(road, (X(7.1), Y(STOP_Y)), (X(14.0), Y(STOP_Y)), white, 8)
        for y in np.arange(22, 48, 2.0):  # hachures de l'accotement (arrêt interdit)
            cv2.line(road, (X(14.3), Y(y)), (X(16.7), Y(y + 1.5)), (60, 60, 220), 3)
        return road

    def world_to_image(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hwi.astype(np.float64)).reshape(-1, 2)

    def render(self, vehicles: List[Vehicle], t: float) -> Tuple[np.ndarray, List[dict]]:
        canvas = self.canvas_bg.copy()
        gt = []
        for v in sorted(vehicles, key=lambda v: -v.y):
            w, L = v.size
            x0, x1 = v.x - w / 2, v.x + w / 2
            y0, y1 = v.y - L / 2, v.y + L / 2
            pts = np.int32([[x0 * PPM, (ROAD_Y - y0) * PPM], [x1 * PPM, (ROAD_Y - y0) * PPM],
                            [x1 * PPM, (ROAD_Y - y1) * PPM], [x0 * PPM, (ROAD_Y - y1) * PPM]])
            cv2.fillPoly(canvas, [pts], v.color)
            # pare-brise / toit pour un aspect de véhicule
            fy = v.y + v.direction * L * 0.18
            wy0, wy1 = sorted((fy - L * 0.12, fy + L * 0.12))
            cv2.rectangle(canvas, (int((x0 + 0.2) * PPM), int((ROAD_Y - wy1) * PPM)),
                          (int((x1 - 0.2) * PPM), int((ROAD_Y - wy0) * PPM)), (50, 40, 30), -1)
            cy0, cy1 = max(y0, 0.0), min(y1, ROAD_Y)
            if cy1 - cy0 < 0.4:
                continue
            img_pts = self.world_to_image([[x0, cy0], [x1, cy0], [x1, cy1], [x0, cy1]])
            bx1, by1 = img_pts.min(axis=0)
            bx2, by2 = img_pts.max(axis=0)
            gt.append({"gt_id": v.id, "cls": v.cls, "box": [round(float(bx1), 1), round(float(by1), 1),
                                                            round(float(bx2), 1), round(float(by2), 1)]})
        warped = cv2.warpPerspective(canvas, self.Hci, (W, H), flags=cv2.INTER_LINEAR)
        img = self.background.copy()
        img[self.road_mask] = warped[self.road_mask]
        self._draw_light(img, light_color(t))
        return img, gt

    @staticmethod
    def _draw_light(img: np.ndarray, color: str) -> None:
        x, y, w, h = LIGHT_ROI
        cv2.rectangle(img, (x - 4, y - 4), (x + w + 4, y + h + 4), (25, 25, 25), -1)
        cv2.line(img, (x + w // 2, y + h + 4), (x + w // 2, y + h + 140), (60, 60, 60), 5)
        centers = {"red": y + h // 6, "yellow": y + h // 2, "green": y + 5 * h // 6}
        on = {"red": (0, 0, 255), "yellow": (0, 200, 255), "green": (0, 220, 0)}
        for c, cy in centers.items():
            col = on[c] if c == color else (45, 45, 45)
            cv2.circle(img, (x + w // 2, cy), h // 7, col, -1)


def _to_analysis(pts, k: float) -> List[List[float]]:
    return [[round(float(x) * k, 1), round(float(y) * k, 1)] for x, y in np.asarray(pts).reshape(-1, 2)]


def generate(out_dir: str | Path, duration: float = 280.0, seed: int = 7, camera_id: str = "sim_carrefour",
             config_dir: str | Path = "configs/cameras", calibration_dir: str | Path = "calibrations",
             freeze: Tuple[float, float] = (245.0, 258.0), shift: Tuple[float, float, int] = (262.0, 1e9, 34),
             target_fps: float = 7.5, data_root: str = "data") -> dict:
    """Génère vidéo + vérité terrain + fiche caméra + calibration ; renvoie les chemins."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sc, rd = Scenario(seed, duration), Renderer(seed)
    video = out / f"{camera_id}.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    noise_rng = np.random.default_rng(seed + 1)
    dt = 1.0 / FPS
    n = int(duration * FPS)
    gt_mot = []
    last_img = None
    for i in range(n):
        t = i * dt
        sc.step(t, dt)
        img, boxes = rd.render(sc.vehicles, t)
        img = cv2.add(img, noise_rng.integers(0, 6, img.shape, dtype=np.uint8))
        if freeze[0] <= t < freeze[1] and last_img is not None:
            img = last_img                         # source figée
        elif shift[0] <= t < shift[1]:
            M = np.float32([[1, 0, shift[2]], [0, 1, shift[2] // 2]])
            img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        else:
            for b in boxes:
                gt_mot.append({"frame_raw": i, "t": round(t, 4), **b})
        last_img = img
        vw.write(img)
    vw.release()
    if freeze[1] > freeze[0]:
        sc._gt("source_degraded", freeze[0] + 10.0, None)
    if shift[0] < duration:
        sc._gt("camera_moved", shift[0] + 4.0, None)

    k = ANALYSIS_W / W
    w2i = rd.world_to_image
    lanes_cfg = []
    for lid in ("L1", "L2", "L3", "L4"):
        x0, x1, d = LANES[lid]
        poly = w2i([[x0, 0.5], [x1, 0.5], [x1, ROAD_Y - 0.5], [x0, ROAD_Y - 0.5]])
        xc = (x0 + x1) / 2
        flow = w2i([[xc, 10], [xc, 50]]) if d > 0 else w2i([[xc, 50], [xc, 10]])
        lane = {"id": lid, "polygon": _to_analysis(poly, k), "flow": _to_analysis(flow, k),
                "speed_limit_kmh": LIMIT_KMH, "stop_anomalous": True}
        if d > 0:
            lane["stop_line"] = _to_analysis(w2i([[x0, STOP_Y], [x1, STOP_Y]]), k)
        lanes_cfg.append(lane)
    count_line = _to_analysis(w2i([[0, COUNT_Y], [14, COUNT_Y]]), k)
    lx, ly, lw, lh = LIGHT_ROI
    cfg = {
        "camera_id": camera_id,
        "name": "Scène simulée : route 2x2 voies avec feu et accotement",
        "source": {"uri": str(video), "kind": "file", "mode": "fast", "target_fps": target_fps},
        "analysis": {"width": ANALYSIS_W},
        "detector": {"backend": "opencv", "min_area_px": 150},
        "calibration_dir": str(calibration_dir),
        "lanes": lanes_cfg,
        "lines": [{"id": "C1", "points": count_line, "positive_label": "sud", "negative_label": "nord"}],
        "no_stopping_zones": [{"id": "Z1", "polygon": _to_analysis(
            w2i([[14.2, 20], [16.9, 20], [16.9, 50], [14.2, 50]]), k)}],
        "traffic_lights": [{"id": "F1", "roi": [int(lx * k), int(ly * k), int(lw * k), int(lh * k)],
                            "stop_line": _to_analysis(w2i([[7.0, STOP_Y], [14.0, STOP_Y]]), k),
                            "lanes": ["L3", "L4"]}],
        "evidence": {"dir": f"{data_root}/evidence", "pre_s": 4.0, "post_s": 4.0},
        "publish": {"jsonl_dir": f"{data_root}/out"},
        "plates": {"enabled": True},
    }
    Path(config_dir).mkdir(parents=True, exist_ok=True)
    cfg_path = Path(config_dir) / f"{camera_id}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # calibration : 6 points sur le marquage, saisis à 0,5 px près (comme un humain)
    world = [[0, 0.5], [14, 0.5], [14, 50], [0, 50], [7, 25], [17, 40]]
    img_pts = np.round(w2i(world) * k * 2) / 2
    cal = GroundCalibration.compute(img_pts, world, author="simulation")
    store = CalibrationStore(Path(calibration_dir) / camera_id)
    for f in store.dir.glob("*") if store.dir.exists() else []:
        f.unlink()
    ref_full = rd.render([], 0.0)[0]
    ref = cv2.resize(ref_full, (ANALYSIS_W, int(H * k)), interpolation=cv2.INTER_AREA)
    store.save(cal, reference_image=ref)

    gt = {"fps": FPS, "duration": duration, "analysis_scale": k, "speed_limit_kmh": LIMIT_KMH,
          "crossings": sc.crossings, "events": sorted(sc.gt_events, key=lambda e: e["t"]),
          "count_line": "C1", "invalid_periods": [list(freeze), [shift[0], min(shift[1], duration)]]}
    (out / f"{camera_id}_gt.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    with (out / f"{camera_id}_gt_mot.jsonl").open("w") as fh:
        for row in gt_mot:
            fh.write(json.dumps(row) + "\n")
    return {"video": str(video), "config": str(cfg_path), "gt": str(out / f"{camera_id}_gt.json"),
            "gt_mot": str(out / f"{camera_id}_gt_mot.jsonl"), "calibration": str(store.dir),
            "cal_error_m": cal.mean_error_m}
