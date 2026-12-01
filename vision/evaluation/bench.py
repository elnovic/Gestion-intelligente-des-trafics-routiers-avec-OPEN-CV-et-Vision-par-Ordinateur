"""Banc de performance (BNF1, BNF2) : N caméras en parallèle, un processus chacune.

Chaque processus lit la vidéo en boucle à la cadence maximale (mode « fast ») ; après
un échauffement de 10 s (montée en fréquence du processeur, compilation OpenVINO), on
mesure le nombre d'images analysées par seconde et par caméra.
"""
from __future__ import annotations

import multiprocessing as mp
import tempfile
import time
from typing import Optional


def _bench_proc(config_path: str, seconds: float, warmup: float, backend: Optional[str], idx: int, q,
                overrides=None) -> None:
    import logging
    logging.disable(logging.WARNING)
    from ..config import load_camera_config
    from ..worker import CameraWorker
    cfg = load_camera_config(config_path, overrides)
    tmp = tempfile.mkdtemp(prefix=f"bench{idx}_")
    cfg.camera_id = f"{cfg.camera_id}_b{idx}"
    cfg.source.mode, cfg.source.loop = "fast", True
    cfg.publish.jsonl_dir = f"{tmp}/out"
    cfg.evidence.dir = f"{tmp}/ev"
    cfg.plates.enabled = False
    cfg.publish.live_preview = False     # mesures non perturbées par l'aperçu web
    if backend:
        cfg.detector.backend = backend
    w = CameraWorker(cfg)
    w.source.start()
    t_start = time.perf_counter()
    n, t_meas = 0, None
    while True:
        fr = w.source.read()
        if fr is None:
            break
        w.step(fr)
        now = time.perf_counter()
        if t_meas is None and now - t_start >= warmup:
            t_meas, n = now, 0
        elif t_meas is not None:
            n += 1
            if now - t_meas >= seconds:
                break
    w.close()
    q.put({"camera": idx, "fps": round(n / max(1e-6, time.perf_counter() - (t_meas or t_start)), 2),
           "backend": w.detector.name})


def bench(config_path: str, cameras: int = 4, seconds: float = 60.0, backend: Optional[str] = None,
          warmup: float = 10.0, overrides=None) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_bench_proc, args=(config_path, seconds, warmup, backend, i, q, list(overrides or [])))
             for i in range(cameras)]
    for p in procs:
        p.start()
    res = [q.get() for _ in procs]
    for p in procs:
        p.join()
    fps = [r["fps"] for r in res]
    target = None
    try:
        from ..config import load_camera_config
        target = load_camera_config(config_path, overrides).source.target_fps
    except Exception:
        pass
    return {"cameras": cameras, "overrides": list(overrides or []), "target_fps": target,
            "keeps_up": (min(fps) >= target) if target else None, "per_camera": sorted(res, key=lambda r: r["camera"]),
            "min_fps": min(fps), "total_fps": round(sum(fps), 2),
            "objective_met": min(fps) >= 5.0, "objective": ">= 5 images/s par caméra (BNF1)"}
