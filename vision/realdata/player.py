"""Lecteur image par image pour les outils d'annotation (fenêtre OpenCV).

Les images sont réduites à la largeur d'analyse (960 px par défaut) : toutes les
coordonnées saisies sont donc directement dans le repère utilisé par le moteur.
Le temps d'une image = numéro d'image / fps natif, exactement comme le moteur en mode
« fast » : vérités terrain et résultats sont comparables à l'image près.
Retour arrière : tampon des 900 dernières images (pas de recherche dans le fichier,
peu fiable sur certains formats).
"""
from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

from ..sources.video_source import resize_for_analysis

KEYS_HELP = "espace: lecture/pause  .: image suivante  ,: image précédente  +/-: vitesse  q: quitter"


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
        elif k == ord("."):
            self.playing = False
            self.forward()
        elif k == ord(","):
            self.playing = False
            self.back()
        elif k == ord("+"):
            self.speed = min(8.0, self.speed * 2)
        elif k == ord("-"):
            self.speed = max(0.125, self.speed / 2)
        return True

    def tick(self) -> int:
        """Délai d'attente clavier (ms) et avance automatique en lecture."""
        if self.playing:
            step = max(1, int(round(self.speed))) if self.speed >= 1 else 1
            self.forward(step)
            return max(1, int(1000 / self.fps / min(self.speed, 1.0)))
        return 30


def put_lines(img: np.ndarray, lines, org=(8, 18), color=(255, 255, 255)) -> None:
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        y += 19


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
