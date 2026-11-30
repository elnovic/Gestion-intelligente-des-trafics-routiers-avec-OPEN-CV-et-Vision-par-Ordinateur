"""Sources vidéo : fichier, webcam, flux HLS/RTSP (avec reconnexion), découverte API 511."""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


def _is_live(src: str | int) -> bool:
    if isinstance(src, int) or str(src).isdigit():
        return True
    # un .m3u8 local est une vidéo enregistrée (VOD), pas un flux live
    return str(src).lower().startswith(("http://", "https://", "rtsp://", "rtmp://", "udp://"))


class VideoSource:
    """Lit des images depuis un fichier, une webcam ou un flux réseau.

    - Fichier : lecture séquentielle, horodatage = index / fps (déterministe).
    - Flux live : un thread lit en continu et ne garde que la dernière image
      (pas d'accumulation de retard si le traitement est plus lent que le flux),
      avec reconnexion automatique et backoff exponentiel.
    """

    def __init__(self, src: str | int, reconnect: bool = True, max_backoff: float = 30.0,
                 max_reconnects: int | None = None):
        self.src = int(src) if isinstance(src, str) and src.isdigit() else src
        self.live = _is_live(self.src)
        self.reconnect = reconnect
        self.max_backoff = max_backoff
        self.max_reconnects = max_reconnects
        self.cap = self._open()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (1.0 <= self.fps <= 120.0):
            self.fps = 25.0
        self._frame_idx = 0
        self._t0 = time.monotonic()
        self._latest: tuple[float, np.ndarray] | None = None
        self._seq = 0
        self._read_seq = -1
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if self.live:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    def _open(self) -> cv2.VideoCapture:
        backend = cv2.CAP_FFMPEG if isinstance(self.src, str) else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.src, backend)
        if isinstance(self.src, str) and self.live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise IOError(f"Impossible d'ouvrir la source : {self.src}")
        return cap

    def _reader(self) -> None:
        backoff, attempts = 1.0, 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                backoff, attempts = 1.0, 0
                with self._lock:
                    self._latest = (time.monotonic() - self._t0, frame)
                    self._seq += 1
                continue
            attempts += 1
            if not self.reconnect or (self.max_reconnects is not None
                                      and attempts > self.max_reconnects):
                break
            log.warning("Flux perdu, reconnexion dans %.0fs : %s", backoff, self.src)
            self.cap.release()
            time.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff)
            try:
                self.cap = self._open()
            except IOError:
                pass
        self._stop.set()

    def read(self, timeout: float = 10.0) -> tuple[float, np.ndarray] | None:
        """Renvoie (timestamp_en_secondes, image) ou None en fin de flux."""
        if not self.live:
            ok, frame = self.cap.read()
            if not ok:
                return None
            t = self._frame_idx / self.fps
            self._frame_idx += 1
            return t, frame
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest is not None and self._seq != self._read_seq:
                    self._read_seq = self._seq
                    return self._latest
            if self._stop.is_set():
                return None
            time.sleep(0.005)
        return None

    def release(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.cap.release()


# --------------------------------------------------------------------------- 511

KNOWN_511 = {
    "ny": "https://511ny.org",
    "ga": "https://511ga.org",
    "wi": "https://511wi.gov",
    "la": "https://511la.org",
}


def discover_511_cameras(region: str, api_key: str, timeout: float = 20.0) -> list[dict]:
    """Liste les caméras d'un portail 511 qui exposent un flux vidéo live (HLS).

    Gère les deux formats rencontrés : `VideoUrl` au niveau de la caméra
    (511NY v1) ou dans une liste `Views` (API v2 de GA/WI/LA...).
    """
    import requests

    base = KNOWN_511.get(region.lower(), region).rstrip("/")
    r = requests.get(f"{base}/api/v2/get/cameras",
                     params={"key": api_key, "format": "json"}, timeout=timeout)
    r.raise_for_status()
    out = []
    for cam in r.json():
        views = cam.get("Views") or [cam]
        for v in views:
            url = v.get("VideoUrl") or cam.get("VideoUrl")
            status = str(v.get("Status", cam.get("Status", "Enabled")))
            disabled = bool(cam.get("Disabled", False)) or bool(cam.get("Blocked", False))
            if url and status.lower() == "enabled" and not disabled:
                out.append({
                    "id": cam.get("Id") or cam.get("ID"),
                    "name": cam.get("Location") or cam.get("Name") or v.get("Description", ""),
                    "roadway": cam.get("Roadway") or cam.get("RoadwayName", ""),
                    "lat": cam.get("Latitude"),
                    "lon": cam.get("Longitude"),
                    "video_url": url,
                })
    return out
