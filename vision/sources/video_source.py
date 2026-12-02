"""Couche sources : lecture de fichiers, webcams, flux HLS (portails 511) et RTSP.

* Mode ``live`` (décision D3) : un fil de lecture vide le flux en continu et ne garde
  que la dernière image ; le moteur prend toujours l'image la plus récente, à la cadence
  cible. Aucun retard ne s'accumule en cas de surcharge.
* Mode ``fast`` (BNF7) : lecture séquentielle de toutes les images utiles, horodatées
  avec le temps de la vidéo ; deux exécutions donnent exactement les mêmes résultats.
* Reconnexion automatique (BNF4) : attente doublée de 1 s à 60 s, puis état OFFLINE
  (les tentatives continuent toutes les 60 s).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from ..config import SourceCfg
from ..types import Frame, SourceState

log = logging.getLogger(__name__)


def resize_for_analysis(img: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if w <= width:
        return img, 1.0
    scale = w / float(width)
    small = cv2.resize(img, (width, int(round(h / scale))), interpolation=cv2.INTER_AREA)
    return small, scale


def detect_kind(uri: str) -> str:
    u = uri.lower()
    if u.isdigit():
        return "webcam"
    if u.startswith("rtsp://"):
        return "rtsp"
    if u.startswith(("http://", "https://")):
        return "hls"
    return "file"


class VideoSource:
    """Source vidéo avec machine à états (figure 7 du dossier de conception)."""

    def __init__(self, camera_id: str, cfg: SourceCfg, analysis_width: int = 960,
                 on_state: Optional[Callable[[SourceState, str], None]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.camera_id = camera_id
        self.cfg = cfg
        self.loops = 0                     # retours au début d'un fichier lu en boucle
        self.kind = cfg.kind if cfg.kind != "auto" else detect_kind(cfg.uri)
        self.width = analysis_width
        self.on_state = on_state
        self.clock = clock
        self.state = SourceState.CONNECTING
        self.detail = ""
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest: Optional[tuple[int, float, np.ndarray]] = None
        self._consumed_idx = -1
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._raw_index = 0
        self._out_index = 0
        self._src_fps = 0.0
        self._step = 1
        self._attempts = 0
        self._t0 = self.clock()
        self._last_retrieve = -1e9

    # ------------------------------------------------------------------ états
    def _set_state(self, st: SourceState, detail: str = "") -> None:
        if st != self.state or detail != self.detail:
            self.state, self.detail = st, detail
            log.info("[%s] source -> %s %s", self.camera_id, st.value, detail)
            if self.on_state:
                self.on_state(st, detail)

    def mark_degraded(self, degraded: bool, reason: str = "") -> None:
        """Appelé par le contrôle qualité : STREAMING <-> DEGRADED."""
        if degraded and self.state == SourceState.STREAMING:
            self._set_state(SourceState.DEGRADED, reason)
        elif not degraded and self.state == SourceState.DEGRADED:
            self._set_state(SourceState.STREAMING)

    # ------------------------------------------------------------- ouverture
    def _open(self) -> bool:
        uri = self.cfg.uri
        if self.kind == "webcam":
            cap = cv2.VideoCapture(int(uri))
        elif self.kind in ("hls", "rtsp"):
            cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(uri)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self._src_fps = fps if 1.0 <= fps <= 120.0 else 25.0
        self._step = max(1, int(round(self._src_fps / self.cfg.target_fps)))
        self._attempts = 0
        self._set_state(SourceState.STREAMING)
        return True

    def _backoff_delay(self) -> float:
        return min(self.cfg.reconnect_max_s, self.cfg.reconnect_min_s * (2 ** max(0, self._attempts - 1)))

    def _reconnect(self) -> bool:
        """Une tentative de reconnexion ; renvoie True si la source est rouverte."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._attempts += 1
        delay = self._backoff_delay()
        st = SourceState.OFFLINE if self._attempts > self.cfg.offline_after_attempts else SourceState.RECONNECTING
        self._set_state(st, f"tentative {self._attempts}, attente {delay:.0f} s")
        if self._stop.wait(delay):
            return False
        return self._open()

    def start(self) -> "VideoSource":
        self._set_state(SourceState.CONNECTING)
        if not self._open():
            if self.kind == "file":
                self._set_state(SourceState.OFFLINE, f"fichier illisible : {self.cfg.uri}")
                return self
            while not self._stop.is_set() and not self._reconnect():
                pass
        if self.cfg.mode == "live":
            self._thread = threading.Thread(target=self._reader_loop, daemon=True,
                                            name=f"reader-{self.camera_id}")
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
        self._set_state(SourceState.STOPPED)

    # ------------------------------------------------------------ lecture live
    def _reader_loop(self) -> None:
        fails = 0
        while not self._stop.is_set():
            if self._cap is None:
                if not self._reconnect():
                    continue
            ok = self._cap.grab()
            img = None
            if ok:
                now = self.clock()
                # D3 : seule l'image la plus récente sert ; on ne convertit qu'au rythme visé
                if now - self._last_retrieve >= 0.9 / self.cfg.target_fps:
                    ok, img = self._cap.retrieve()
                    if ok:
                        self._last_retrieve = now
                else:
                    self._raw_index += 1
                    if self.kind == "file":
                        time.sleep(1.0 / self._src_fps)
                    continue
            if not ok or img is None:
                fails += 1
                if self.kind == "file":
                    if self.cfg.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.loops += 1
                        continue
                    self._set_state(SourceState.ENDED)
                    return
                if fails >= 3:
                    fails = 0
                    self._reconnect()
                else:
                    time.sleep(0.05)
                continue
            fails = 0
            self._raw_index += 1
            with self._lock:
                self._latest = (self._raw_index, self.clock() - self._t0, img)
            if self.kind == "file":  # un fichier en mode live est lu au rythme réel
                time.sleep(1.0 / self._src_fps)

    # ---------------------------------------------------------------- lecture
    def read(self) -> Optional[Frame]:
        """Renvoie la prochaine image à analyser, ou None si aucune n'est disponible."""
        if self.cfg.mode == "fast":
            return self._read_fast()
        with self._lock:
            latest = self._latest
        if latest is None or latest[0] == self._consumed_idx:
            return None
        self._consumed_idx = latest[0]
        return self._make_frame(latest[2], latest[1])

    def _read_fast(self) -> Optional[Frame]:
        if self._cap is None or self.state in (SourceState.ENDED, SourceState.STOPPED, SourceState.OFFLINE):
            return None
        img = None
        for k in range(self._step):
            last = k == self._step - 1
            # images sautées : grab() seul (pas de conversion en image BGR, ~1,5x plus rapide)
            ok, im = self._cap.read() if last else (self._cap.grab(), None)
            if not ok:
                if self.cfg.loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.loops += 1
                    ok, im = self._cap.read() if last else (self._cap.grab(), None)
                if not ok:
                    self._set_state(SourceState.ENDED)
                    return None
            self._raw_index += 1
            img = im
        t = (self._raw_index - 1) / self._src_fps
        return self._make_frame(img, t)

    def _make_frame(self, img: np.ndarray, t: float) -> Frame:
        small, scale = resize_for_analysis(img, self.width)
        fr = Frame(self.camera_id, self._out_index, float(t), small, img, scale)
        self._out_index += 1
        return fr

    @property
    def finished(self) -> bool:
        return self.state in (SourceState.ENDED, SourceState.STOPPED) or (
            self.kind == "file" and self.state == SourceState.OFFLINE)

    @property
    def effective_fps(self) -> float:
        return self._src_fps / self._step if self._src_fps else self.cfg.target_fps
