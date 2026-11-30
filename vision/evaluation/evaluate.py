"""Évaluation de bout en bout d'une vidéo annotée (phase 8).

Lance le moteur en mode « fast » (reproductible), puis compare aux vérités terrain :
comptage, vitesse, règles, détection et suivi. Produit un rapport JSON + Markdown
confrontant chaque indicateur à son objectif (tableau 6 du dossier de conception).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

from ..config import load_camera_config
from ..worker import CameraWorker
from .metrics import counting_metrics, idf1, map50, rule_metrics

OBJECTIVES = [
    ("Détection", "mAP@50 véhicules (jour)", "detection.mAP50_vehicle", ">=", 0.85),
    ("Suivi", "IDF1", "tracking.IDF1", ">=", 0.70),
    ("Comptage", "Exactitude du comptage", "counting.accuracy", ">=", 0.95),
    ("Vitesse", "Erreur absolue moyenne (km/h)", "counting.speed_mae_kmh", "<=", 5.0),
    ("Règles", "Rappel infractions + incidents", "rules.recall", ">=", 0.90),
    ("Règles", "Fausses alertes / heure / caméra", "rules.false_alerts_per_hour", "<=", 1.0),
    ("Système", "Cadence d'analyse (images/s, 1 caméra)", "system.fps", ">=", 5.0),
]


def _get(d: dict, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _load_mot_pred(path: Path, min_h: float):
    rows = []
    for line in path.read_text().splitlines():
        f, t, tid, x, y, w, h, conf, cls = line.split(",")
        if float(h) < min_h:
            continue
        rows.append({"frame": round(float(t), 3), "id": int(tid), "conf": float(conf), "cls": cls,
                     "box": [float(x), float(y), float(x) + float(w), float(y) + float(h)]})
    return rows


def evaluate(config_path: str, gt_path: str, gt_mot_path: Optional[str] = None,
             out_dir: str = "data/eval", min_box_h: float = 12.0, annotate: bool = False) -> dict:
    cfg = load_camera_config(config_path)
    cfg.source.mode = "fast"
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg.publish.jsonl_dir = str(out / "publish")
    cfg.evidence.dir = str(out / "evidence")
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    worker = CameraWorker(cfg, eval_dir=str(out), annotate_path=str(out / "annotated.mp4") if annotate else None)
    t0 = time.perf_counter()
    events = worker.run()
    elapsed = time.perf_counter() - t0
    frames = worker.source._out_index
    duration = gt.get("duration", frames / max(worker.source.effective_fps, 1e-6))

    labels = {}
    for line in cfg.lines:
        labels[(line.id, 1)], labels[(line.id, -1)] = line.positive_label, line.negative_label
    line_id = gt.get("count_line", cfg.lines[0].id if cfg.lines else None)
    sys_cross = []
    for c in worker.counters:
        if c.id != line_id:
            continue
        for x in c.crossings:
            sys_cross.append({"t": x.t, "direction_label": labels[(c.id, x.direction)], "cls": x.cls,
                              "speed_kmh": x.speed_kmh})
    report = {"config": config_path, "frames": frames, "elapsed_s": round(elapsed, 2),
              "system": {"fps": round(frames / elapsed, 2), "backend": worker.detector.name,
                         "analysis_fps": round(worker.source.effective_fps, 2)}}
    report["counting"] = counting_metrics(gt["crossings"], sys_cross, gt.get("invalid_periods", []))
    report["rules"] = rule_metrics(gt["events"], [e.to_dict() for e in events], duration)

    if gt_mot_path and (out / "tracks_mot.txt").exists():
        k = gt.get("analysis_scale", 1.0)
        pred = _load_mot_pred(out / "tracks_mot.txt", min_box_h)
        pred_frames = {round(t, 3) for t in worker.processed_t}
        gt_rows = []
        for line in Path(gt_mot_path).read_text().splitlines():
            r = json.loads(line)
            b = [v * k for v in r["box"]]
            if b[3] - b[1] < min_box_h or round(r["t"], 3) not in pred_frames:
                continue
            gt_rows.append({"frame": round(r["t"], 3), "id": r["gt_id"], "cls": r["cls"], "box": b})
        gt_frames = {r["frame"] for r in gt_rows}
        pred = [r for r in pred if r["frame"] in gt_frames]
        report["detection"] = {**map50(gt_rows, pred, agnostic=False), "min_box_h_px": min_box_h,
                               "gt_boxes": len(gt_rows), "pred_boxes": len(pred)}
        report["tracking"] = idf1(gt_rows, pred)

    report["objectives"] = []
    for module, label, path, op, target in OBJECTIVES:
        v = _get(report, path)
        ok = None if v is None else (v >= target if op == ">=" else v <= target)
        report["objectives"].append({"module": module, "indicator": label, "value": v,
                                     "target": f"{op} {target}", "met": ok})
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(r: dict) -> str:
    lines = ["# Test du code sur scène SYNTHÉTIQUE", "",
             "> Ce rapport vérifie le fonctionnement du code sur une vidéo générée. Ce n'est PAS une "
             "évaluation : ne pas présenter ces chiffres comme des résultats.", "",
             f"- Configuration : `{r['config']}`",
             f"- Images analysées : {r['frames']} en {r['elapsed_s']} s "
             f"({r['system']['fps']} images/s, backend `{r['system']['backend']}`)", "",
             "| Module | Indicateur | Valeur | Objectif | Atteint |", "|---|---|---|---|---|"]
    for o in r["objectives"]:
        v = "—" if o["value"] is None else (f"{o['value']:.3f}" if isinstance(o["value"], float) else o["value"])
        met = "—" if o["met"] is None else ("oui" if o["met"] else "non")
        lines.append(f"| {o['module']} | {o['indicator']} | {v} | {o['target']} | {met} |")
    c = r["counting"]
    lines += ["", "## Comptage", "", f"Vérité terrain {c['gt_total']}, système {c['sys_total']}, "
              f"appariés {c['matched']} (rappel {c['recall']}, précision {c['precision']}), "
              f"catégorie correcte {c['class_accuracy']}.", ""]
    for d, v in c["by_direction"].items():
        lines.append(f"- sens {d} : {v['gt']} réels, {v['sys']} comptés (exactitude {v['accuracy']})")
    lines += ["", "## Règles", "", "| Type | Attendus | Détectés | Alertes | Fausses |", "|---|---|---|---|---|"]
    for k, v in sorted(r["rules"]["per_type"].items()):
        lines.append(f"| {k} | {v['gt']} | {v['detected']} | {v['sys']} | {v['false']} |")
    if r["rules"]["false_list"]:
        lines += ["", "Fausses alertes :"] + [f"- {x}" for x in r["rules"]["false_list"]]
    if "detection" in r:
        d = r["detection"]
        lines += ["", "## Détection et suivi", "",
                  f"mAP@50 véhicules : {d['mAP50_vehicle']:.3f} ; par classe : "
                  + ", ".join(f"{k} {v:.3f}" for k, v in (d.get('AP50_per_class') or {}).items() if v is not None),
                  f"(boîtes ≥ {d['min_box_h_px']} px de haut ; {d['gt_boxes']} réelles, {d['pred_boxes']} prédites)",
                  "", f"IDF1 : {r['tracking']['IDF1']} (IDP {r['tracking']['IDP']}, IDR {r['tracking']['IDR']})"]
    return "\n".join(lines) + "\n"
