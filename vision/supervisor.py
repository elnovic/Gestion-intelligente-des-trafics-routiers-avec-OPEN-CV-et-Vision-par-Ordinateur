"""Superviseur : un processus par caméra (décision D1), redémarré automatiquement en cas de panne."""
from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import time
from pathlib import Path
from typing import Dict, List

log = logging.getLogger(__name__)


def _worker_main(config_path: str, stop_event, log_level: int) -> None:
    logging.basicConfig(level=log_level, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # l'arrêt passe par stop_event
    from .config import load_camera_config
    from .worker import CameraWorker
    cfg = load_camera_config(config_path)
    CameraWorker(cfg).run(stop_flag=stop_event)


def run_cameras(config_paths: List[str], restart: bool = True, log_level: int = logging.INFO) -> None:
    from .config import load_camera_config
    for p in config_paths:          # validation de toutes les fiches avant de démarrer (D5)
        load_camera_config(p)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    procs: Dict[str, mp.Process] = {}
    restarts: Dict[str, int] = {}

    def start(p: str) -> None:
        proc = ctx.Process(target=_worker_main, args=(p, stop, log_level), name=f"cam-{Path(p).stem}",
                           daemon=False)
        proc.start()
        procs[p] = proc

    for p in config_paths:
        start(p)
    log.info("%d caméra(s) démarrée(s)", len(procs))
    try:
        while procs:
            time.sleep(1.0)
            for p, proc in list(procs.items()):
                if proc.is_alive():
                    continue
                code = proc.exitcode
                del procs[p]
                if code != 0 and restart and not stop.is_set():
                    n = restarts[p] = restarts.get(p, 0) + 1
                    delay = min(60, 2 ** n)
                    log.warning("processus %s arrêté (code %s) : redémarrage dans %d s", p, code, delay)
                    time.sleep(delay)
                    start(p)
                else:
                    log.info("processus %s terminé (code %s)", p, code)
    except KeyboardInterrupt:
        log.info("arrêt demandé")
        stop.set()
        for proc in procs.values():
            proc.join(timeout=15)
            if proc.is_alive():
                proc.terminate()
