"""Assemble source -> détection -> suivi -> mesures -> feux -> sorties."""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import cv2

from .analytics import CountingLine, LaneZone, SpeedEstimator, summarize
from .detection import build_detector
from .signal_control import build_controller
from .sources import VideoSource
from .tracking import IoUTracker
from .visualize import draw

log = logging.getLogger(__name__)


class TrafficPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        anchor = cfg.get("anchor", "bottom")
        self.detector = build_detector(cfg.get("detector", {"type": "yolo"}))
        self.tracker = IoUTracker(**cfg.get("tracker", {}))
        sp = cfg.get("speed")
        self.speed = SpeedEstimator(anchor=anchor, **sp) if sp else None
        self.lines = [CountingLine(l["name"], l["p1"], l["p2"], anchor)
                      for l in cfg.get("lines", [])]
        self.zones = [LaneZone(z["name"], z["polygon"], anchor,
                               **{k: v for k, v in z.items() if k not in ("name", "polygon")})
                      for z in cfg.get("zones", [])]
        sig = cfg.get("signal")
        self.controller = build_controller(sig) if sig else None

    def step(self, t: float, frame):
        dets = self.detector(frame)
        tracks = self.tracker.update(dets, t)
        if self.speed:
            self.speed.update(tracks)
        for ln in self.lines:
            ln.update(tracks)
        for z in self.zones:
            z.update(tracks, frame.shape)
        signal = None
        if self.controller:
            signal = self.controller.update(t, {z.name: z.demand for z in self.zones})
        return tracks, signal

    def run(self, source: str | int, out_dir: str = "outputs", show: bool = False,
            save_video: bool = True, max_seconds: float | None = None,
            metrics_every: float = 1.0) -> dict:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        src = VideoSource(source)
        writer = None
        f_csv = open(out / "metrics.csv", "w", newline="")
        w_csv = csv.writer(f_csv)
        header = ["t", "phase", "state"] + [f"{z.name}_{k}" for z in self.zones
                                            for k in ("count", "queue", "occ", "level")] \
                 + [f"{l.name}_total" for l in self.lines]
        w_csv.writerow(header)
        next_log, n, t_wall = 0.0, 0, time.perf_counter()
        fps_proc = None
        t = 0.0
        try:
            while True:
                item = src.read()
                if item is None:
                    break
                t, frame = item
                if max_seconds is not None and t > max_seconds:
                    break
                tracks, signal = self.step(t, frame)
                n += 1
                if n % 30 == 0:
                    now = time.perf_counter()
                    fps_proc = 30 / (now - t_wall); t_wall = now
                if t >= next_log:
                    row = [round(t, 2), signal["phase"] if signal else "",
                           signal["state"] if signal else ""]
                    for z in self.zones:
                        row += [z.count, z.queue, round(z.occupancy_smooth, 3), z.level]
                    row += [l.total for l in self.lines]
                    w_csv.writerow(row)
                    next_log += metrics_every
                if save_video or show:
                    vis = draw(frame, tracks, self.lines, self.zones, signal, t, fps_proc)
                    if save_video:
                        if writer is None:
                            h, w = vis.shape[:2]
                            writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                                     src.fps, (w, h))
                        writer.write(vis)
                    if show:
                        cv2.imshow("Smart Traffic", vis)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                            break
        finally:
            src.release()
            f_csv.close()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        with open(out / "events.csv", "w", newline="") as f:
            ev = csv.writer(f)
            ev.writerow(["line", "t", "track_id", "direction", "class", "speed_kmh"])
            for ln in self.lines:
                for t_e, tid, d, c, v in ln.events:
                    ev.writerow([ln.name, round(t_e, 2), tid, d, c,
                                 "" if v is None else round(v, 1)])
        result = summarize(self.lines, self.zones)
        result["frames"] = n
        result["duration_s"] = round(t, 2)
        if self.controller:
            result["signal_switches"] = self.controller.log
        (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        log.info("Terminé : %d images, résultats dans %s", n, out)
        return result
