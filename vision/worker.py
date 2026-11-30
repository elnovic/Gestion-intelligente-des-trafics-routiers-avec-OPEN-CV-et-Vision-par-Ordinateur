"""Traitement complet d'une caméra : source -> détection/suivi -> mesures -> règles -> événements."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .analytics import LineCounter, ZoneMonitor
from .config import CameraConfig
from .detection import VEHICLES, build_tracker
from .events import Event, Publisher
from .evidence import EvidenceRecorder
from .geometry import GroundCalibration
from .plates import PlateReader, PlateVault
from .rules import RuleEngine
from .scene_monitor import SceneMonitor
from .sources import QualityChecker, SourceState, VideoSource
from .tracks import TrackStore
from .traffic_light import TrafficLightReader

log = logging.getLogger(__name__)

LEVEL_BGR = {"fluide": (60, 200, 60), "dense": (0, 190, 255), "congestionne": (40, 40, 230)}
LIGHT_BGR = {"red": (40, 40, 230), "yellow": (0, 210, 255), "green": (60, 200, 60), "unknown": (150, 150, 150)}


class CameraWorker:
    def __init__(self, cfg: CameraConfig, publisher: Publisher, out_dir: str = "outputs"):
        self.cfg, self.pub = cfg, publisher
        self.out_dir = Path(out_dir)
        self.tracker = build_tracker(cfg.detector)
        self.calib = GroundCalibration(cfg.calibration) if cfg.calibration else None
        if self.calib:
            log.info("[%s] calibration : erreur de reprojection %.2f m", cfg.id, self.calib.reprojection_error_m)
        self.store = TrackStore(self.calib, cfg.anchor)
        self.lines = [LineCounter(l) for l in cfg.lines]
        self.zones = [ZoneMonitor(z, cfg.rules.stopped_speed_kmh) for z in cfg.zones]
        self.lights = {l.name: TrafficLightReader(l) for l in cfg.traffic_lights}
        self.rules = RuleEngine(cfg.id, cfg.rules, self.zones, self.lines, self.lights)
        self.quality = QualityChecker()
        self.scene = SceneMonitor() if cfg.scene_monitor else None
        self.vault = PlateVault()
        self.plates = PlateReader(cfg.plates, self.vault) if cfg.plates.enabled else None
        self.evidence = None
        self.events: list[Event] = []
        self.valid = True
        self.stats = {"frames": 0, "degraded": 0, "infer_ms": 0.0}

    # ----------------------------------------------------------------------------- boucle
    def run(self, max_seconds: float | None = None, show: bool = False, save_video: bool = False) -> dict:
        c = self.cfg
        src = VideoSource(c.id, c.source, c.target_fps, c.analysis_width,
                          realtime=(c.playback == "realtime"))
        eff_fps = min(c.target_fps, src.native_fps)
        if c.evidence.enabled:
            det = self.plates.plate_boxes if self.plates and self.plates.alpr else None
            self.evidence = EvidenceRecorder(c.id, c.evidence.out_dir, eff_fps,
                                             c.evidence.pre_s, c.evidence.post_s, det)
        writer, next_metrics, last_state = None, 0.0, None
        t_wall0 = time.perf_counter()
        try:
            while True:
                frame = src.read()
                if frame is None:
                    if src.state == SourceState.ENDED or not src.live:
                        break
                    continue
                if max_seconds is not None and frame.t > max_seconds:
                    break
                self.process(frame)
                state = SourceState.DEGRADED.value if not self.valid else src.state.value
                if state != last_state:
                    self.pub.publish("health", {"camera_id": c.id, "t": frame.t, "state": state,
                                                "wall_time": frame.wall_time})
                    last_state = state
                if frame.t >= next_metrics:
                    self.pub.publish("metrics", self.metrics(frame.t, frame.wall_time))
                    next_metrics = frame.t + 1.0
                if save_video or show:
                    vis = self.draw(frame.image, frame.t)
                    if save_video:
                        if writer is None:
                            self.out_dir.mkdir(parents=True, exist_ok=True)
                            h, w = vis.shape[:2]
                            writer = cv2.VideoWriter(str(self.out_dir / f"{c.id}_annotated.mp4"),
                                                     cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (w, h))
                        writer.write(vis)
                    if show:
                        cv2.imshow(c.id, vis)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                            break
        finally:
            src.close()
            if self.evidence:
                self.evidence.flush()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        elapsed = time.perf_counter() - t_wall0
        n = max(self.stats["frames"], 1)
        summary = {"camera_id": c.id, "frames": self.stats["frames"],
                   "processing_fps": round(n / max(elapsed, 1e-6), 1),
                   "mean_inference_ms": round(self.stats["infer_ms"] / n, 1),
                   "degraded_frames": self.stats["degraded"],
                   "lines": {l.name: {"total": l.total, **l.by_dir, "classes": dict(l.by_class)} for l in self.lines},
                   "events": [e.type for e in self.events]}
        return summary

    # ----------------------------------------------------------------------------- une image
    def process(self, frame) -> None:
        self.stats["frames"] += 1
        reason = self.quality.check(frame.image, frame.t)
        if reason:
            self.stats["degraded"] += 1
            if self.valid:
                self._publish_event(Event("source_degradee", self.cfg.id, frame.t, severity="faible",
                                          details={"raison": reason}), frame)
            self.valid = False
            return
        self.valid = True

        if self.scene is not None and self.scene.update(frame.image, frame.t):
            self._publish_event(Event("camera_deplacee", self.cfg.id, frame.t, severity="haute",
                                      details={"decalage_px": round(self.scene.last_shift, 1),
                                               "recalibration_necessaire": True}), frame)
        moved = self.scene is not None and self.scene.moved

        t0 = time.perf_counter()
        dets = self.tracker(frame.image)
        self.stats["infer_ms"] += (time.perf_counter() - t0) * 1000

        vdets = [d for d in dets if d.cls in VEHICLES]
        tracks = self.store.update(vdets, frame.t)
        for lt in self.lights.values():
            lt.update(frame.image, dets, frame.t)
        crossings = [(l, tr, d) for l in self.lines for tr, d in l.update(tracks)]
        for z in self.zones:
            z.update(tracks, frame.image.shape)
        if self.evidence:
            self.evidence.push(frame.t, frame.full, [tr.bbox * frame.scale for tr in tracks])
        if moved:
            return                       # mesures conservées, règles suspendues jusqu'à recalibration
        for ev in self.rules.evaluate(tracks, crossings, frame.t):
            tr = self.store.tracks.get(ev.track_id) if ev.track_id is not None else None
            if ev.category == "infraction" and tr is not None and self.plates is not None:
                for k, v in self.plates.read(frame.full, tr.bbox * frame.scale).items():
                    if hasattr(ev, k):
                        setattr(ev, k, v)
                    else:
                        ev.details[k] = v
            self._publish_event(ev, frame, None if tr is None else tr.bbox * frame.scale)

    def _publish_event(self, ev: Event, frame, box_full=None) -> None:
        if self.evidence and ev.type not in ("source_degradee",):
            ev.evidence_clip, ev.evidence_image = self.evidence.request(ev.id, frame.t, box_full)
        ev.wall_time = frame.wall_time
        self.events.append(ev)
        self.pub.publish("event", ev.to_dict())
        log.info("[%s] %s %s (piste %s) %s", self.cfg.id, ev.category, ev.type, ev.track_id,
                 "" if ev.speed_kmh is None else f"{ev.speed_kmh} km/h")

    def metrics(self, t: float, wall_time: float) -> dict:
        return {"camera_id": self.cfg.id, "t": round(t, 2), "wall_time": wall_time, "valid": self.valid,
                "camera_moved": bool(self.scene and self.scene.moved),
                "zones": {z.name: z.snapshot() for z in self.zones},
                "lines": {l.name: {"total": l.total, **l.by_dir, "flow_veh_h": round(l.flow_veh_h(t))}
                          for l in self.lines},
                "lights": {n: l.state for n, l in self.lights.items()}}

    # ----------------------------------------------------------------------------- affichage
    def draw(self, image: np.ndarray, t: float) -> np.ndarray:
        img = image.copy()
        over = img.copy()
        for z in self.zones:
            cv2.fillPoly(over, [z.poly.pts.astype(np.int32)], LEVEL_BGR[z.level])
        cv2.addWeighted(over, 0.2, img, 0.8, 0, img)
        for z in self.zones:
            x, y = z.poly.pts[:, 0].min(), z.poly.pts[:, 1].min()
            sp = "-" if z.mean_speed is None else f"{z.mean_speed:.0f}"
            cv2.putText(img, f"{z.name} {z.count} veh {sp} km/h occ {z.occupancy:.0%}",
                        (int(x) + 3, int(y) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        for l in self.lines:
            cv2.line(img, tuple(map(int, l.p1)), tuple(map(int, l.p2)), (255, 0, 255), 2)
            cv2.putText(img, f"{l.name}: {l.total}", (int(l.p1[0]), int(l.p1[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
        for name, lt in self.lights.items():
            x1, y1, x2, y2 = lt.cfg.roi
            cv2.rectangle(img, (x1, y1), (x2, y2), LIGHT_BGR[lt.state], 2)
        flagged = {e.track_id for e in self.events[-20:] if e.category == "infraction"}
        for tr in self.store.tracks.values():
            if t - tr.last_t > 0.01:
                continue
            col = (0, 0, 255) if tr.id in flagged else (255, 200, 0)
            x1, y1, x2, y2 = tr.bbox.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            lab = f"#{tr.id} {tr.cls}" + ("" if tr.speed_kmh is None else f" {tr.speed_kmh:.0f}km/h")
            cv2.putText(img, lab, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        status = "SOURCE DEGRADEE" if not self.valid else ("CAMERA DEPLACEE" if self.scene and self.scene.moved else "")
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, f"{self.cfg.id}  t={t:6.1f}s  evenements={len(self.events)}  {status}",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img
