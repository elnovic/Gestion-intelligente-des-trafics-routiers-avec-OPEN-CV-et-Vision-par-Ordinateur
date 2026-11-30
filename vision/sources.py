"""Sources vidéo : fichier, webcam, HLS/RTSP, avec reconnexion et contrôle qualité."""
from __future__ import annotations

import enum
import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


class SourceState(str, enum.Enum):
    CONNECTING = "CONNECTING"
    STREAMING = "STREAMING"
    DEGRADED = "DEGRADED"
    RECONNECTING = "RECONNECTING"
    OFFLINE = "OFFLINE"
    ENDED = "ENDED"


@dataclass
class Frame:
    camera_id: str
    seq: int
    t: float                 # secondes : position dans le fichier, ou temps écoulé en direct
    wall_time: float         # horloge du PC (time.time())
    image: np.ndarray        # image réduite pour l'analyse
    full: np.ndarray         # image originale (preuves, plaques)
    scale: float             # full = image * scale


def is_live(src: str) -> bool:
    return src.isdigit() or src.lower().startswith(("http://", "https://", "rtsp://", "rtmp://"))


class QualityChecker:
    """Repère les images inutilisables : figées, noires, saturées."""

    def __init__(self, freeze_s: float = 10.0, dark: float = 15.0, bright: float = 245.0):
        self.freeze_s, self.dark, self.bright = freeze_s, dark, bright
        self._prev: np.ndarray | None = None
        self._same_since: float | None = None

    def check(self, image: np.ndarray, t: float) -> str | None:
        """Renvoie None si l'image est exploitable, sinon la raison."""
        small = cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = float(small.mean())
        if mean < self.dark:
            return "image_noire"
        if mean > self.bright:
            return "image_saturee"
        if self._prev is not None and float(np.abs(small - self._prev).mean()) < 0.3:
            self._same_since = self._same_since if self._same_since is not None else t
            if t - self._same_since >= self.freeze_s:
                return "image_figee"
        else:
            self._same_since = None
        self._prev = small
        return None


class VideoSource:
    """Lecture uniforme des sources.

    Fichier : lecture séquentielle, sous-échantillonnée à `target_fps`, reproductible.
    Direct  : un thread lit en continu et ne garde que la dernière image ; reconnexion
              avec attente doublée (1 s -> 60 s) ; OFFLINE après `max_failures` échecs.
    """

    def __init__(self, camera_id: str, src: str, target_fps: float = 6.0,
                 analysis_width: int = 960, realtime: bool = False, max_failures: int = 8):
        self.camera_id, self.src = camera_id, str(src)
        self.live = is_live(self.src)
        self.target_fps = target_fps
        self.analysis_width = analysis_width
        self.realtime = realtime
        self.max_failures = max_failures
        self.state = SourceState.CONNECTING
        self._seq = 0
        self._lock = threading.Lock()
        self._latest: tuple[float, np.ndarray] | None = None
        self._latest_id = 0
        self._consumed_id = 0
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self.cap = self._open()
        native = self.cap.get(cv2.CAP_PROP_FPS)
        self.native_fps = native if 1 <= native <= 120 else 25.0
        self._stride = max(1, round(self.native_fps / target_fps))
        self._idx = 0
        if self.live:
            threading.Thread(target=self._reader, daemon=True).start()
        else:
            self.state = SourceState.STREAMING

    # ---------------------------------------------------------------- ouverture
    def _open(self) -> cv2.VideoCapture:
        src = int(self.src) if self.src.isdigit() else self.src
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG if isinstance(src, str) else cv2.CAP_ANY)
        if not cap.isOpened():
            raise IOError(f"[{self.camera_id}] impossible d'ouvrir {self.src}")
        if self.live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader(self) -> None:
        failures, backoff = 0, 1.0
        self.state = SourceState.STREAMING
        while not self._stop.is_set():
            ok, img = self.cap.read()
            if ok:
                failures, backoff = 0, 1.0
                with self._lock:
                    self._latest = (time.monotonic() - self._t0, img)
                    self._latest_id += 1
                if self.state != SourceState.DEGRADED:
                    self.state = SourceState.STREAMING
                continue
            failures += 1
            self.state = SourceState.OFFLINE if failures > self.max_failures else SourceState.RECONNECTING
            log.warning("[%s] flux perdu (%s), nouvel essai dans %.0f s", self.camera_id, self.state.value, backoff)
            self.cap.release()
            if self._stop.wait(backoff if failures <= self.max_failures else 300):
                break
            backoff = min(backoff * 2, 60.0)
            try:
                self.cap = self._open()
            except IOError:
                pass

    # ---------------------------------------------------------------- lecture
    def _make(self, t: float, full: np.ndarray) -> Frame:
        h, w = full.shape[:2]
        scale = w / self.analysis_width if w > self.analysis_width else 1.0
        image = cv2.resize(full, (round(w / scale), round(h / scale)),
                           interpolation=cv2.INTER_AREA) if scale > 1 else full
        self._seq += 1
        return Frame(self.camera_id, self._seq, t, time.time(), image, full, scale)

    def read(self, timeout: float = 15.0) -> Frame | None:
        if not self.live:
            while True:
                ok, img = self.cap.read()
                if not ok:
                    self.state = SourceState.ENDED
                    return None
                i = self._idx
                self._idx += 1
                if i % self._stride == 0:
                    t = i / self.native_fps
                    if self.realtime:
                        delay = t - (time.monotonic() - self._t0)
                        if delay > 0:
                            time.sleep(delay)
                    return self._make(t, img)
        # direct : cadence cible, toujours la dernière image
        wait = getattr(self, "_next_read", 0.0) - time.monotonic()
        if wait > 0:
            time.sleep(wait)                      # respecte la cadence cible
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop.is_set():
            with self._lock:
                fresh = self._latest is not None and self._latest_id != self._consumed_id
                if fresh:
                    self._consumed_id = self._latest_id
                    t, img = self._latest
            if fresh:
                self._next_read = time.monotonic() + 1.0 / self.target_fps
                return self._make(t, img)
            time.sleep(0.01)
        return None

    def close(self) -> None:
        self._stop.set()
        self.cap.release()
