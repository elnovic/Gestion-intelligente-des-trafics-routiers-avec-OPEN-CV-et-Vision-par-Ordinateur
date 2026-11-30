"""Point d'entrée.

Exemples :
  python main.py --config config/synthetic.yaml
  python main.py --config config/live_511.yaml --source "https://.../playlist.m3u8" --show
  python main.py discover --region wi --key VOTRE_CLE
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import yaml


def cmd_run(args):
    from traffic.pipeline import TrafficPipeline

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.detector:
        cfg.setdefault("detector", {})["type"] = args.detector
    source = args.source if args.source is not None else cfg["source"]
    res = TrafficPipeline(cfg).run(source, out_dir=args.out, show=args.show,
                                   save_video=not args.no_video, max_seconds=args.max_seconds)
    print(json.dumps({k: v for k, v in res.items() if k != "signal_switches"},
                     indent=2, ensure_ascii=False))


def cmd_discover(args):
    from traffic.sources import discover_511_cameras

    cams = discover_511_cameras(args.region, args.key)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(cams, f, indent=2, ensure_ascii=False)
    print(f"{len(cams)} caméras avec flux vidéo -> {args.output}")
    for c in cams[:10]:
        print(f"  [{c['id']}] {c['name']} :: {c['video_url']}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "discover":
        p = argparse.ArgumentParser(prog="main.py discover")
        p.add_argument("--region", required=True, help="ny | ga | wi | la | URL du portail 511")
        p.add_argument("--key", required=True, help="clé API du portail 511")
        p.add_argument("--output", default="cameras.json")
        cmd_discover(p.parse_args(argv[1:]))
        return
    p = argparse.ArgumentParser(description="Gestion intelligente du trafic (OpenCV)")
    p.add_argument("--config", required=True)
    p.add_argument("--source", help="fichier, index webcam, URL HLS/RTSP (remplace la config)")
    p.add_argument("--detector", choices=["yolo", "mog2"])
    p.add_argument("--out", default="outputs")
    p.add_argument("--show", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--max-seconds", type=float)
    cmd_run(p.parse_args(argv))


if __name__ == "__main__":
    main()
