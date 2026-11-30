"""Ligne de commande du moteur vision.

  python -m vision run configs/cameras/demo_synthetique.yaml --save-video
  python -m vision run configs/cameras/wi_i94.yaml --show
  python -m vision run-all configs/cameras/ --redis redis://localhost:6379/0
  python -m vision export --weights yolo26n.pt
  python -m vision discover --region wi --key VOTRE_CLE
  python -m vision keygen
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
from pathlib import Path


def _run_one(cfg_path: str, redis: str | None, out: str, max_seconds, show: bool, save_video: bool) -> dict:
    from .config import CameraConfig
    from .events import Publisher
    from .worker import CameraWorker

    cfg = CameraConfig.load(cfg_path)
    pub = Publisher(redis, out_dir=str(Path(out) / cfg.id))
    try:
        summary = CameraWorker(cfg, pub, out).run(max_seconds, show, save_video)
    finally:
        pub.close()
    (Path(out) / cfg.id / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    return summary


def _worker_entry(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    try:
        return _run_one(*args)
    except Exception as e:
        logging.exception("Échec de %s", args[0])
        return {"config": args[0], "error": str(e)}


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="python -m vision")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyser une caméra")
    r.add_argument("config")
    r.add_argument("--redis", default=None)
    r.add_argument("--out", default="outputs")
    r.add_argument("--max-seconds", type=float)
    r.add_argument("--show", action="store_true")
    r.add_argument("--save-video", action="store_true")

    ra = sub.add_parser("run-all", help="analyser toutes les caméras d'un dossier (un processus chacune)")
    ra.add_argument("folder")
    ra.add_argument("--redis", default=None)
    ra.add_argument("--out", default="outputs")
    ra.add_argument("--max-seconds", type=float)

    e = sub.add_parser("export", help="exporter un modèle YOLO en OpenVINO")
    e.add_argument("--weights", default="yolo26n.pt")
    e.add_argument("--imgsz", type=int, default=640)

    d = sub.add_parser("discover", help="lister les caméras 511 avec flux vidéo")
    d.add_argument("--region", required=True, help="ny | ga | wi | la | URL")
    d.add_argument("--key", required=True)
    d.add_argument("--output", default="cameras_511.json")

    sub.add_parser("keygen", help="générer une clé TRAFIC_PLATE_KEY")

    a = p.parse_args(argv)
    if a.cmd == "run":
        print(json.dumps(_run_one(a.config, a.redis, a.out, a.max_seconds, a.show, a.save_video),
                         indent=2, ensure_ascii=False))
    elif a.cmd == "run-all":
        cfgs = sorted(str(x) for x in Path(a.folder).glob("*.yaml"))
        if not cfgs:
            sys.exit(f"Aucune fiche .yaml dans {a.folder}")
        with mp.get_context("spawn").Pool(len(cfgs)) as pool:
            res = pool.map(_worker_entry, [(c, a.redis, a.out, a.max_seconds, False, False) for c in cfgs])
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif a.cmd == "export":
        from .detection import export_openvino
        print(export_openvino(a.weights, a.imgsz))
    elif a.cmd == "discover":
        from .discovery import discover_511
        cams = discover_511(a.region, a.key)
        Path(a.output).write_text(json.dumps(cams, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(cams)} caméras avec flux vidéo -> {a.output}")
    elif a.cmd == "keygen":
        from .plates import PlateVault
        print(PlateVault.new_key())


if __name__ == "__main__":
    main()
