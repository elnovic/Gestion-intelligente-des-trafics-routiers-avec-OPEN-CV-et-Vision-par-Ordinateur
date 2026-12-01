"""Lancement et suivi des traitements depuis l'interface (un processus par traitement).

Types :
* ``live``      : diffusion en direct (vidéo locale lue en temps réel et en boucle, ou flux) ;
* ``analyse``   : analyse complète d'une vidéo (mode fast) + vidéo annotée lisible dans le navigateur ;
* ``stabilize`` : stabilisation d'une vidéo filmée à la main (met la fiche caméra à jour).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

KINDS = {"live": "Diffusion en direct", "analyse": "Analyse complète", "stabilize": "Stabilisation",
         "autozones": "Proposition des zones"}


@dataclass
class Job:
    id: str
    kind: str
    camera_id: str
    cmd: List[str]
    log: Path
    started: float = field(default_factory=time.time)
    ended: Optional[float] = None
    returncode: Optional[int] = None
    proc: Optional[subprocess.Popen] = None
    stopped_by_user: bool = False

    @property
    def status(self) -> str:
        if self.returncode is None:
            return "en cours"
        if self.stopped_by_user:
            return "arrêté"
        return "terminé" if self.returncode == 0 else "échec"

    def tail(self, n: int = 25) -> str:
        try:
            lines = self.log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(l for l in lines[-n:] if "tag 0x" not in l and "fallback to use tag" not in l)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "label": KINDS.get(self.kind, self.kind),
                "camera_id": self.camera_id, "status": self.status, "started": self.started,
                "ended": self.ended, "returncode": self.returncode}


class JobManager:
    def __init__(self, root: str | Path, log_dir: str | Path):
        self.root = Path(root)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()

    def _command(self, kind: str, config: str, camera_id: str, video: Optional[str]) -> List[str]:
        py = [sys.executable, "-m", "vision"]
        if kind == "live":
            return py + ["run", config, "--single", "--set", "source.mode=live", "--set", "source.loop=true"]
        if kind == "analyse":
            return py + ["run", config, "--single", "--set", "source.mode=fast", "--set", "source.loop=false",
                         "--annotate", f"data/out/{camera_id}/annotated.webm"]
        if kind == "stabilize":
            return py + ["stabilize", "--input", video, "--update-config", config]
        if kind == "autozones":
            return py + ["autozones", config, "--out", f"data/out/{camera_id}/zones_proposees.json"]
        raise ValueError(kind)

    def running(self, camera_id: str) -> List[Job]:
        return [j for j in self.jobs.values() if j.camera_id == camera_id and j.returncode is None]

    def start(self, kind: str, camera_id: str, config: str, video: Optional[str] = None,
              then: Optional[str] = None) -> Job:
        """``then`` : traitement à lancer automatiquement si celui-ci se termine sans erreur."""
        with self._lock:
            self.poll()
            if self.running(camera_id):
                raise RuntimeError("un traitement est déjà en cours pour cette caméra : l'arrêter d'abord")
            jid = uuid.uuid4().hex[:10]
            cmd = self._command(kind, config, camera_id, video)
            job = Job(jid, kind, camera_id, cmd, self.log_dir / f"{jid}.log")
            job.then = (then, config, video) if then else None
            fh = job.log.open("w", encoding="utf-8")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            job.proc = subprocess.Popen(cmd, cwd=str(self.root), stdout=fh, stderr=subprocess.STDOUT, env=env,
                                        creationflags=flags)
            self.jobs[jid] = job
            return job

    def stop(self, jid: str) -> bool:
        job = self.jobs.get(jid)
        if not job or job.returncode is not None or job.proc is None:
            return False
        job.stopped_by_user = True
        job.proc.terminate()
        try:
            job.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            job.proc.kill()
        self.poll()
        return True

    def stop_all(self) -> None:
        for jid in list(self.jobs):
            self.stop(jid)

    def poll(self) -> None:
        with self._lock:
            follow = []
            for j in list(self.jobs.values()):
                if j.returncode is None and j.proc is not None:
                    rc = j.proc.poll()
                    if rc is not None:
                        j.returncode, j.ended = rc, time.time()
                        if rc == 0 and getattr(j, "then", None) and not getattr(j, "stopped_by_user", False):
                            follow.append((j.camera_id, j.then))
            for cid, (kind, config, video) in follow:
                try:
                    self.start(kind, cid, config, video)
                except RuntimeError:
                    pass

    def list(self) -> List[Job]:
        self.poll()
        return sorted(self.jobs.values(), key=lambda j: -j.started)
