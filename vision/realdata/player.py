"""Lecteur image par image pour les outils d'annotation (fenêtre OpenCV).

Les images sont réduites à la largeur d'analyse (960 px par défaut) : toutes les
coordonnées saisies sont donc directement dans le repère utilisé par le moteur.
Le temps d'une image = numéro d'image / fps natif, exactement comme le moteur en mode
« fast » : vérités terrain et résultats sont comparables à l'image près.
Retour arrière : tampon des 900 dernières images (pas de recherche dans le fichier,
peu fiable sur certains formats).
"""
from __future__ import annotations

import os
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

from ..sources.video_source import resize_for_analysis

KEYS_HELP = "espace: lecture/pause  n: image suivante  p: image precedente  r/a: ralentir/accelerer  q: quitter"


class FramePlayer:
    def __init__(self, path: str, width: int = 960, buffer: int = 900):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Vidéo illisible : {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else 15.0
        self.width = width
        self.buf: deque = deque(maxlen=buffer)     # (index, image réduite)
        self.pos = -1                               # position dans le tampon
        self.next_index = 0
        self.playing = False
        self.speed = 1.0
        self.ended = False

    def _read_new(self) -> bool:
        ok, img = self.cap.read()
        if not ok:
            self.ended = True
            return False
        small, _ = resize_for_analysis(img, self.width)
        self.buf.append((self.next_index, small))
        self.next_index += 1
        return True

    def forward(self, n: int = 1) -> None:
        for _ in range(n):
            if self.pos < len(self.buf) - 1:
                self.pos += 1
            elif self._read_new():
                self.pos = len(self.buf) - 1
            else:
                break

    def back(self, n: int = 1) -> None:
        self.pos = max(0, self.pos - n)

    def skip_seconds(self, s: float) -> None:
        self.forward(int(s * self.fps))

    @property
    def frame(self) -> Tuple[int, np.ndarray]:
        if self.pos < 0:
            self.forward()
        return self.buf[self.pos]

    @property
    def index(self) -> int:
        return self.frame[0]

    @property
    def t(self) -> float:
        return self.index / self.fps

    def handle_key(self, k: int) -> bool:
        """Touches communes ; renvoie False pour quitter."""
        if k == ord("q") or k == 27:
            return False
        if k == ord(" "):
            self.playing = not self.playing
        elif k in (ord("n"), ord(".")):          # lettres : identiques en AZERTY et QWERTY
            self.playing = False
            self.forward()
        elif k in (ord("p"), ord(",")):
            self.playing = False
            self.back()
        elif k in (ord("a"), ord("+"), ord("=")):
            self.speed = min(8.0, self.speed * 2)
        elif k in (ord("r"), ord("-")):
            self.speed = max(0.125, self.speed / 2)
        return True

    def tick(self) -> int:
        """Délai d'attente clavier (ms) et avance automatique en lecture."""
        if self.playing:
            step = max(1, int(round(self.speed))) if self.speed >= 1 else 1
            self.forward(step)
            return max(1, int(1000 / self.fps / min(self.speed, 1.0)))
        return 30


_scales: dict = {}
_scales_shown: set = set()
_limits: list = []


def _screen_limits() -> tuple:
    """Taille maximale d'une fenêtre, en pixels réels de l'écran.

    Sous Windows, la mise à l'échelle de l'affichage (125 %, 150 %) agrandit les fenêtres
    OpenCV : on la désactive pour ce processus, puis on lit la résolution réelle de l'écran.
    Réglage manuel possible : variables TRAFIC_ECRAN_HAUTEUR / TRAFIC_ECRAN_LARGEUR.
    """
    if _limits:
        return _limits[0]
    w, h = 1500, 850
    if os.name == "nt":
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
            sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
            if sw > 0 and sh > 0:
                w, h = int(sw * 0.92), int(sh * 0.80)
        except Exception:
            pass
    w = int(os.environ.get("TRAFIC_ECRAN_LARGEUR", w))
    h = int(os.environ.get("TRAFIC_ECRAN_HAUTEUR", h))
    _limits.append((w, h))
    return w, h


def display_scale(img: np.ndarray) -> float:
    """Réduit les grandes images ; agrandit les très petites (ex. 352x288 des caméras TfL) jusqu'à 2,5x."""
    max_w, max_h = _screen_limits()
    h, w = img.shape[:2]
    fit = min(max_h / h, max_w / w)
    return min(fit, 2.5) if h < 500 else min(1.0, fit)


def show(name: str, img: np.ndarray) -> None:
    """Affiche l'image réduite pour tenir à l'écran ; les clics restent en coordonnées d'analyse."""
    s = display_scale(img)
    _scales[name] = s
    if name not in _scales_shown:
        _scales_shown.add(name)
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(name, 0, 0)
    if s != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    cv2.imshow(name, img)


def on_click(name: str, callback) -> None:
    """``callback(event, x, y)`` reçoit des coordonnées dans l'image d'analyse (non réduite)."""
    _screen_limits()                 # avant la création de la fenêtre (mise à l'échelle Windows)
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, lambda ev, x, y, flags, param: callback(
        ev, round(x / _scales.get(name, 1.0), 1), round(y / _scales.get(name, 1.0), 1)))


def put_lines(img: np.ndarray, lines, org=(8, 18), color=(255, 255, 255)) -> None:
    """Texte lisible après la réduction d'affichage (taille compensée)."""
    f = 1.0 / display_scale(img)
    fs, th, step = 0.48 * f, max(1, int(round(f))), int(19 * f)
    x, y = int(org[0]), int(org[1])
    h = img.shape[0]
    if y + (len(lines) - 1) * step > h - 5:
        y = h - 5 - (len(lines) - 1) * step
    for t in lines:
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)
        y += step


def first_frame(source: str, width: int = 960, at_s: float = 2.0) -> np.ndarray:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    img = None
    for _ in range(max(1, int(at_s * fps))):
        ok, im = cap.read()
        if not ok:
            break
        img = im
    cap.release()
    if img is None:
        raise SystemExit(f"Impossible de lire une image de {source}")
    return resize_for_analysis(img, width)[0]


def stream_frame(uri: str, width: int = 960, timeout_s: int = 40) -> np.ndarray:
    """Une image d'un flux (HLS, RTSP, fichier) prise avec ffmpeg, pour l'éditeur de zones.
    Lève RuntimeError avec un message lisible si le flux ne répond pas."""
    import subprocess
    import tempfile
    from pathlib import Path
    from .collect import ffmpeg_exe
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "f.jpg"
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", uri,
               "-frames:v", "1", "-q:v", "2", str(out)]
        try:
            subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"le flux n'a pas répondu en {timeout_s} s") from None
        img = cv2.imread(str(out)) if out.exists() else None
    if img is None:
        raise RuntimeError("aucune image reçue du flux (caméra hors service ou adresse changée)")
    return resize_for_analysis(img, width)[0]
