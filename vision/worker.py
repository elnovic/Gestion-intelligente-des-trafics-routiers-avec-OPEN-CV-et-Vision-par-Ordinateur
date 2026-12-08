"""CameraWorker : orchestre le traitement d'une caméra (figure 9, séquence « Analyser un flux vidéo »).

Pour chaque image : qualité -> (déplacement caméra) -> détection + suivi -> projection au
sol, vitesses, mesures -> règles -> preuves, plaque, publication. Les mesures agrégées
sont publiées chaque seconde ; l'état de la source à chaque changement et toutes les 5 s.
La calibration est rechargée à chaud dès qu'une nouvelle version est activée.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import CameraConfig
from .detection.base import DetectorTracker, build_detector
from .evidence.recorder import EvidenceRecorder, anonymize
from .geometry.calibration import CalibrationStore, GroundCalibration
from .measures.lanes import LaneGeometry
from .measures.line_counter import LineCounter
from .measures.passages import PassageRecorder
from .measures.zone_monitor import ZoneMonitor
from .plates.reader import PlateReader
from .publish.publisher import Publisher
from .rules.engine import RuleEngine
from .scene.scene_monitor import SceneMonitor, static_mask_from_lanes
from .scene.traffic_light import TrafficLightReader
from .sources.quality import QualityChecker
from .sources.video_source import VideoSource
from .tracking.track_store import TrackStore
from .types import Event, EventType, Frame, Health, INFRACTIONS, SourceState

log = logging.getLogger(__name__)

CLASS_COLORS = {"car": (235, 160, 60), "motorcycle": (0, 140, 255), "bus": (210, 90, 200),
                "truck": (0, 220, 255)}          # BGR : voiture bleu, moto orange, bus violet, camion jaune
CLASS_SHORT = {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion"}
LIGHT_COLORS = {"red": (0, 0, 255), "yellow": (0, 215, 255), "green": (0, 200, 0), "unknown": (160, 160, 160)}


class CameraWorker:
    def __init__(self, cfg: CameraConfig, detector: Optional[DetectorTracker] = None,
                 plate_reader: Optional[PlateReader] = None, eval_dir: Optional[str] = None,
                 annotate_path: Optional[str] = None, show: bool = False):
        self.cfg = cfg
        self.cid = cfg.camera_id
        self.publisher = Publisher(self.cid, cfg.publish)
        self.source = VideoSource(self.cid, cfg.source, cfg.analysis.width, on_state=self._on_state)
        self.quality = QualityChecker(cfg.rules.degraded)
        self.detector = detector or build_detector(cfg.detector)
        self.store = TrackStore(class_vote=cfg.detector.class_vote,
                                rider_min_speed_h=cfg.detector.rider_min_speed_h)
        self.cal_store = CalibrationStore(cfg.calibration_path)
        self.calibration: Optional[GroundCalibration] = None
        self._cal_sig = None
        self.lanes = [LaneGeometry(l) for l in cfg.lanes]
        self.counters = [LineCounter(l) for l in cfg.lines]
        self.passages = None                   # créé avec le publieur (voir plus bas)
        self.lights = [TrafficLightReader(l) for l in cfg.traffic_lights]
        self.zones: Dict[str, ZoneMonitor] = {}
        self.rules: Optional[RuleEngine] = None
        self.scene: Optional[SceneMonitor] = None
        self.plates = plate_reader if plate_reader is not None else PlateReader(cfg.plates)
        self.evidence: Optional[EvidenceRecorder] = None
        self.events: List[Event] = []
        self.valid = True
        self.reasons: List[str] = []
        self.camera_moved = False
        self._last_measures_t = -1e9
        self._last_health_wall = 0.0
        self._last_snapshot_t = -1e9
        self._last_cal_check = -1e9
        self._proc_times: deque = deque(maxlen=50)
        self._latency_ms = 0.0
        self._last_tracks = []
        self._last_dets = []
        self.eval_dir = Path(eval_dir) if eval_dir else None
        self._mot = None
        self.processed_t: List[float] = []
        self._unusable_since: Optional[float] = None
        self._last_live = 0.0
        self.roi_mask: Optional[np.ndarray] = None
        if self.eval_dir:
            self.eval_dir.mkdir(parents=True, exist_ok=True)
            self._mot = (self.eval_dir / "tracks_mot.txt").open("w")
        self.annotate_path = annotate_path
        self._annot_writer = None
        self.show = show

    # ---------------------------------------------------------- initialisation
    def _lazy_init(self, frame: Frame) -> None:
        shape = frame.image.shape
        self._shape = shape
        self.zones = {l.id: ZoneMonitor(l, self.cfg.levels, shape) for l in self.lanes}
        self.rules = RuleEngine(self.cid, self.cfg.rules, self.lanes, self.zones,
                                self.cfg.no_stopping_zones, self.lights)
        # zone d'intérêt : voies + zones d'arrêt interdit (élargies de 25 px) ; les objets hors de
        # la chaussée (feux, enseignes, piétons au loin) sont ignorés
        roi = np.zeros(shape[:2], np.uint8)
        for z in self.zones.values():
            roi |= z.mask
        for zc in self.cfg.no_stopping_zones:
            cv2.fillPoly(roi, [np.int32(zc.polygon)], 255)
        self.roi_mask = cv2.dilate(roi, np.ones((51, 51), np.uint8)) if roi.any() else None
        static = static_mask_from_lanes(shape, [z.mask for z in self.zones.values()])
        self.scene = SceneMonitor(self.cfg.rules.camera_moved, static)
        self.evidence = EvidenceRecorder(self.cid, self.cfg.evidence, self.source.effective_fps,
                                         on_ready=self.publisher.evidence_ready)
        self._reload_calibration(frame, force=True)

    def _reload_calibration(self, frame: Frame, force: bool = False) -> None:
        sig = self.cal_store.signature()
        if not force and sig == self._cal_sig:
            return
        first = self._cal_sig is None
        self._cal_sig = sig
        cal = self.cal_store.load()
        self.calibration = cal
        self.detector.set_calibration(cal)
        self.store.set_calibration(cal)
        for l in self.lanes:
            l.set_calibration(cal)
        for z in self.zones.values():
            z.set_calibration(cal)
        self.rules.calibrated = cal is not None
        ref = self.cal_store.reference_image()
        if ref is not None and ref.shape == frame.image.shape:
            self.scene.set_reference(ref)
        else:
            self.scene.set_reference(frame.image)
        if not first:
            log.info("[%s] calibration v%s appliquée à chaud", self.cid, cal.version if cal else "-")
            if self.camera_moved:          # recalibration après déplacement : reprise des règles
                self.camera_moved = False
                self.rules.resume()
                self.detector.reset()
                self.store.reset()
        if cal is None:
            log.warning("[%s] aucune calibration : vitesses et règles de vitesse indisponibles", self.cid)

    # ------------------------------------------------------------------ santé
    def _on_state(self, state: SourceState, detail: str) -> None:
        self._publish_health(state=state, detail=detail)

    def _publish_health(self, state: Optional[SourceState] = None, detail: str = "",
                        t: Optional[float] = None) -> None:
        fps = 0.0
        if len(self._proc_times) >= 2:
            span = self._proc_times[-1] - self._proc_times[0]
            fps = (len(self._proc_times) - 1) / span if span > 0 else 0.0
        h = Health(self.cid, (state or self.source.state).value, t or 0.0, round(fps, 2),
                   self.valid, list(self.reasons), detail or self.source.detail, self.detector.name)
        d = h.to_dict()
        d["latency_ms"] = round(self._latency_ms, 1)
        d["calibration_version"] = self.calibration.version if self.calibration else None
        d["device"] = getattr(self.detector, "device", "cpu")
        self.publisher.health(d)
        self._last_health_wall = time.time()

    # --------------------------------------------------------------- traitement
    def step(self, frame: Frame) -> List[Event]:
        if self.rules is None:
            self._lazy_init(frame)
        t = frame.t
        if t - self._last_cal_check >= 2.0:
            self._last_cal_check = t
            self._reload_calibration(frame)

        events: List[Event] = []
        q = self.quality.check(frame.image, t)
        self.source.mark_degraded(not q.usable, ", ".join(q.reasons))
        reasons = [f"image {r}" for r in q.reasons if r != "floue"]
        if q.degraded_event and self.cfg.rules.degraded.enabled:
            events.append(self.rules.incident(EventType.SOURCE_DEGRADED, t, "medium",
                                              reasons=q.degraded_event))

        tracks = []
        vehicle_boxes_orig = []
        if not q.usable:
            self._unusable_since = self._unusable_since if self._unusable_since is not None else t
        elif self._unusable_since is not None:
            if t - self._unusable_since > 1.0:     # coupure : on repart d'un suivi vierge
                self.detector.reset_tracks()
                self.store.reset()
            self._unusable_since = None
        loops = getattr(self.source, "loops", 0)
        if loops != getattr(self, "_loops_seen", 0):
            # fichier relu depuis le début (diffusion en boucle) : saut d'image attendu, pas un
            # déplacement de caméra ; suivi repris à zéro (les comptages restent cumulés)
            self._loops_seen = loops
            self.detector.reset_tracks()
            self.store.reset()
            self.scene.set_reference(frame.image)
            log.info("[%s] vidéo relue depuis le début (boucle %d)", self.cfg.camera_id, loops)
        if q.usable:
            cmr = self.cfg.rules.camera_moved
            is_stream = self.cfg.source.uri.startswith(("http", "rtsp")) or self.cfg.source.uri.isdigit()
            if not self.camera_moved and cmr.enabled and (is_stream or cmr.on_files) and \
                    self.scene.check(frame.image, t, busy=self._big_vehicle(frame.image)):
                self.camera_moved = True
                self.rules.suspend("caméra déplacée")
                events.append(self.rules.incident(EventType.CAMERA_MOVED, t, "medium",
                                                  shift_px=round(self.scene.last_shift, 1)))
            dets, light_dets = self.detector.update(frame)
            if self.roi_mask is not None:
                h, w = self.roi_mask.shape
                dets = [d for d in dets if self.roi_mask[min(h - 1, max(0, int(d.bottom_center[1]))),
                                                         min(w - 1, max(0, int(d.bottom_center[0])))]]
            self._last_dets = dets
            tracks = self.store.update(dets, t)
            people = {tr.id for tr in tracks if tr.cls == "person"}     # piétons (option motards)
            if people:
                tracks = [tr for tr in tracks if tr.id not in people]
                dets = [d for d in dets if d.track_id not in people]
            self._last_tracks = tracks
            vehicle_boxes_orig = [tuple(v * frame.scale for v in d.box) for d in dets]
            for r in self.lights:
                r.update(frame.image, light_dets, t)
            if self.passages is None:
                self.passages = PassageRecorder(self.cid, self.publisher, self.plates, self.cfg.publish.jsonl_dir,
                                                {l.id: (l.positive_label, l.negative_label) for l in self.cfg.lines})
            self.passages.observe(tracks, frame)
            for c in self.counters:
                for x in c.update(tracks):
                    self.passages.on_crossing(x)
            if frame.index % 50 == 0:
                self.passages.forget(self.store.tracks.keys())
            for z in self.zones.values():
                z.update(tracks)
            if self.scene.strikes == 0:     # déplacement suspecté : règles en attente de confirmation
                events.extend(self.rules.evaluate(tracks, t))
            if self._mot:
                self.processed_t.append(t)
                for d in dets:
                    x1, y1, x2, y2 = d.box
                    self._mot.write(f"{frame.index},{t:.4f},{d.track_id},{x1:.1f},{y1:.1f},{x2 - x1:.1f},"
                                    f"{y2 - y1:.1f},{d.conf:.3f},{d.cls}\n")
        if self.camera_moved:
            reasons.append("caméra déplacée : recalibration requise")
        self.valid = not reasons
        self.reasons = reasons

        self.evidence.push(t, frame.original, vehicle_boxes_orig, frame.scale)
        for ev in events:
            self._handle_event(ev, frame)

        if t - self._last_measures_t >= self.cfg.publish.measures_every_s:
            self._last_measures_t = t
            self.publisher.measures(self.measures(t))
        if t - self._last_snapshot_t >= self.cfg.publish.snapshot_every_s:
            self._last_snapshot_t = t
            self.publisher.snapshot(anonymize(frame.image, [d.box for d in self._last_dets], []))
        self._proc_times.append(time.monotonic())
        self._latency_ms = (time.time() - frame.wall_time) * 1000.0
        if time.time() - self._last_health_wall >= 5.0:
            self._publish_health(t=t)
        live_due = (self.cfg.publish.live_preview
                    and time.time() - self._last_live >= 1.0 / self.cfg.publish.live_fps)
        if self.annotate_path or self.show or live_due:
            self._render(frame, live_due)
        return events

    def _handle_event(self, ev: Event, frame: Frame) -> None:
        plate_boxes = []
        if ev.type in {e.value for e in INFRACTIONS}:
            plate_boxes = self.plates.read_for_event(ev, frame.original, frame.scale)
        ev.details.setdefault("calibration_version", self.calibration.version if self.calibration else None)
        ev.details["latency_ms"] = round((time.time() - frame.wall_time) * 1000.0, 1)
        self.evidence.trigger(ev, plate_boxes)
        self.publisher.event(ev.to_dict())
        self.events.append(ev)
        log.info("[%s] t=%.1fs événement %s piste=%s %s", self.cid, ev.t, ev.type, ev.track_id,
                 f"{ev.speed_kmh:.0f} km/h" if ev.speed_kmh else "")

    def measures(self, t: float) -> dict:
        return {
            "camera_id": self.cid, "t": round(t, 2), "timestamp": time.time(),
            "valid": self.valid, "reasons": self.reasons,
            "lanes": {lid: z.snapshot() for lid, z in self.zones.items()} if self.valid else {},
            "lines": {c.id: c.snapshot(t) for c in self.counters},
            "lights": {r.cfg.id: r.color for r in self.lights},
            "active_tracks": len(self.store.tracks),
            "calibration_version": self.calibration.version if self.calibration else None,
        }

    # ------------------------------------------------------------------- rendu
    def _render(self, frame: Frame, live_due: bool = False) -> None:
        self._t_last = frame.t
        img = anonymize(frame.image, [d.box for d in self._last_dets], [])
        for l in self.lanes:
            cv2.polylines(img, [l.poly.pts.astype(np.int32)], True, (255, 200, 0), 1)
        for c in self.counters:
            a, b = (tuple(map(int, p)) for p in c.cfg.points)
            cv2.line(img, a, b, (0, 255, 255), 2)
            snap = c.snapshot(frame.t)
            cv2.putText(img, f"{c.id}: {snap['total']}", (a[0], a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
        for z in self.cfg.no_stopping_zones:
            cv2.polylines(img, [np.int32(z.polygon)], True, (0, 0, 255), 1)
        for r in self.lights:
            a, b = (tuple(map(int, p)) for p in r.cfg.stop_line)
            cv2.line(img, a, b, LIGHT_COLORS[r.color], 2)
        for tr in self._last_tracks:
            x1, y1, x2, y2 = (int(v) for v in tr.last.box)
            col = (40, 40, 235) if tr.fired else CLASS_COLORS.get(tr.cls, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if tr.fired else 2)
            sp = f" {tr.speed_kmh:.0f} km/h" if tr.speed_kmh is not None else ""
            d = self.passages.direction_label.get(tr.id) if self.passages else None
            txt = f"#{tr.id} {CLASS_SHORT.get(tr.cls, tr.cls)}{sp}" + (f" > {d}" if d else "")
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty), col, -1)
            cv2.putText(img, txt, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        y = 22
        for c in self.counters:                       # récapitulatif des comptages en haut à gauche
            snap = c.snapshot(frame.t)
            parts = " | ".join(f"{d}: {sum(v.values())}" for d, v in snap["totals"].items())
            txt = f"{c.id}  total {snap['total']}  ({parts})"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (4, y - th - 6), (12 + tw, y + 5), (0, 0, 0), -1)
            cv2.putText(img, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            y += th + 12
        state = "VALIDE" if self.valid else "NON VALIDE: " + ", ".join(self.reasons)
        cv2.putText(img, f"t={frame.t:6.1f}s  {state}", (8, img.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if live_due:
            self._last_live = time.time()
            self.publisher.live(img)
        if self.annotate_path:
            if self._annot_writer is None:
                h, w = img.shape[:2]
                Path(self.annotate_path).parent.mkdir(parents=True, exist_ok=True)
                fourcc = "VP80" if str(self.annotate_path).endswith(".webm") else "mp4v"   # .webm : lisible par le navigateur
                self._annot_writer = cv2.VideoWriter(self.annotate_path, cv2.VideoWriter_fourcc(*fourcc),
                                                     self.source.effective_fps, (w, h))
            self._annot_writer.write(img)
        if self.show:
            from .realdata.player import show
            show(self.cid, img)
            cv2.waitKey(1)

    # -------------------------------------------------------------- boucle
    def run(self, max_frames: Optional[int] = None, stop_flag=None) -> List[Event]:
        self.source.start()
        period = 1.0 / self.cfg.source.target_fps
        n = 0
        last = 0.0
        try:
            while not (stop_flag is not None and stop_flag.is_set()):
                if self.cfg.source.mode == "live":
                    wait = period - (time.monotonic() - last)
                    if wait > 0:
                        time.sleep(wait)
                frame = self.source.read()
                if frame is None:
                    if self.source.finished:
                        break
                    time.sleep(0.01)
                    continue
                last = time.monotonic()
                self.step(frame)
                n += 1
                if max_frames and n >= max_frames:
                    break
        finally:
            self.close()
        return self.events

    def _big_vehicle(self, image) -> bool:
        """Un véhicule couvre plus de 15 % de l'image (poids lourd tout proche) : le décor est caché."""
        h, w = image.shape[:2]
        for d in getattr(self, "_last_dets", None) or []:
            x1, y1, x2, y2 = d.box
            if (x2 - x1) * (y2 - y1) > 0.15 * w * h:
                return True
        return False

    def _write_summary(self) -> None:
        """Bilan de l'analyse complète, à côté de la vidéo annotée (lu par la page Résultats)."""
        t = getattr(self, "_t_last", 0.0)
        by_type: dict = {}
        for ev in self.events:
            k = ev.to_dict().get("type")
            by_type[k] = by_type.get(k, 0) + 1
        summary = {"camera_id": self.cfg.camera_id, "video": self.cfg.source.uri, "duree_analysee_s": round(t, 2),
                   "termine": bool(self.source.finished), "ecrit_le": time.time(),
                   "lignes": {c.id: c.snapshot(t) for c in self.counters}, "evenements": by_type,
                   "calibration": self.calibration.version if self.calibration else None}
        try:
            Path(self.annotate_path).with_suffix(".json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except OSError as exc:
            log.warning("bilan non écrit : %s", exc)

    def close(self) -> None:
        if self.source.finished:        # fin de vidéo : passages franchis mais non encore confirmés
            for c in self.counters:
                c.finalize([tr for tr in self.store.tracks.values() if tr.cls != "person"])
        if self.evidence:
            self.evidence.flush()
        if self.passages is not None:
            self.passages.close()
        self.source.stop()
        self._publish_health(state=SourceState.STOPPED)
        if self.eval_dir:
            self._mot.close()
            with (self.eval_dir / "crossings.jsonl").open("w") as fh:
                for c in self.counters:
                    for x in c.crossings:
                        fh.write(json.dumps(x.__dict__) + "\n")
            with (self.eval_dir / "events.jsonl").open("w") as fh:
                for ev in self.events:
                    fh.write(json.dumps(ev.to_dict(), default=str) + "\n")
        if self._annot_writer is not None:
            self._annot_writer.release()
            self._write_summary()
        if self.show:
            cv2.destroyAllWindows()
