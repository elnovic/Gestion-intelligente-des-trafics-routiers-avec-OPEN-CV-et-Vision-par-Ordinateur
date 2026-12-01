"""Évaluation sur données RÉELLES, à partir du manifeste.

Pour chaque clip de l'ensemble demandé (``reglage`` ou ``test``) : le moteur est lancé
en mode « fast » (reproductible), puis comparé aux vérités terrain disponibles pour ce
clip. Le rapport indique pour CHAQUE chiffre la vidéo, la durée et la condition, et liste
ce qui n'a pas pu être mesuré faute de vérité terrain. Aucun chiffre n'est extrapolé.

Règle de méthode : les seuils se règlent sur ``reglage`` ; ``test`` ne sert qu'à la
mesure finale.
"""
from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..config import load_camera_config
from ..evaluation.metrics import counting_metrics, idf1, map50, rule_metrics
from ..worker import CameraWorker
from .groundtruth import load_counts, load_cvat_mot, load_events, load_speeds
from .manifest import Clip, check_manifest, read_manifest

OBJECTIVES = {   # tableau 6 du dossier de conception
    "mAP50": (">=", 0.85), "IDF1": (">=", 0.70), "count_day": (">=", 0.95), "count_night": (">=", 0.85),
    "speed_mae": ("<=", 5.0), "rules_recall": (">=", 0.90), "false_per_hour": ("<=", 1.0), "fps": (">=", 5.0),
}
NIGHT = {"nuit", "aube_crepuscule"}


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def _velocity_kmh(points) -> Optional[float]:
    pts = [p for p in points if p.ground is not None]
    if len(pts) < 3 or pts[-1].t - pts[0].t < 0.4:
        return None
    ts = np.array([p.t for p in pts])
    xy = np.array([p.ground for p in pts])
    t = ts - ts.mean()
    v = (t[:, None] * (xy - xy.mean(axis=0))).sum(axis=0) / float((t * t).sum())
    return float(np.linalg.norm(v)) * 3.6


def speed_eval(refs: List[dict], tracks, max_px: float = 60.0) -> dict:
    rows = []
    for r in refs:
        best = None
        for tr in tracks:
            near = [p for p in tr.points if abs(p.t - r["t_a"]) <= 0.25]
            if not near:
                continue
            p = min(near, key=lambda p: abs(p.t - r["t_a"]))
            d = float(np.hypot(p.img[0] - r["xy"][0], p.img[1] - r["xy"][1]))
            if d <= max_px and (best is None or d < best[0]):
                best = (d, tr)
        if best is None:
            rows.append({**r, "matched": False})
            continue
        win = [p for p in best[1].points if r["t_a"] - 0.15 <= p.t <= r["t_b"] + 0.15]
        v = _velocity_kmh(win)
        rows.append({**r, "matched": v is not None, "track_id": best[1].id, "sys_kmh": v,
                     "partial": bool(win) and win[-1].t < r["t_b"] - 0.2})
    ok = [x for x in rows if x["matched"]]
    err = [abs(x["sys_kmh"] - x["speed_kmh"]) for x in ok]
    return {"n_ref": len(refs), "n_matched": len(ok),
            "mae_kmh": round(float(np.mean(err)), 2) if err else None,
            "p90_kmh": round(float(np.percentile(err, 90)), 2) if err else None,
            "bias_kmh": round(float(np.mean([x["sys_kmh"] - x["speed_kmh"] for x in ok])), 2) if ok else None,
            "ref_uncertainty_mean_kmh": round(float(np.mean([x["uncertainty_kmh"] for x in refs])), 2) if refs else None,
            "_errors": err, "rows": [{k: v for k, v in x.items() if k != "xy"} for x in rows]}


def evaluate_clip(clip: Clip, out_dir: Path, backend: Optional[str] = None, overrides=None) -> dict:
    cfg = load_camera_config(clip.path("config"), overrides)
    cfg.source.uri = str(clip.path("video"))
    cfg.source.kind, cfg.source.mode, cfg.source.loop = "file", "fast", False
    cfg.publish.jsonl_dir = str(out_dir / "publication")
    cfg.evidence.enabled = False
    cfg.publish.live_preview = False     # mesures non perturbées par l'aperçu web
    cfg.plates.enabled = False
    if backend:
        cfg.detector.backend = backend
    cap = cv2.VideoCapture(cfg.source.uri)
    orig_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cfg.analysis.width
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    k = min(1.0, cfg.analysis.width / orig_w)

    w = CameraWorker(cfg, eval_dir=str(out_dir))
    t0 = time.perf_counter()
    events = [e.to_dict() for e in w.run()]
    elapsed = time.perf_counter() - t0
    frames = w.source._out_index
    duration = frames / max(w.source.effective_fps, 1e-6)
    res: Dict = {"clip_id": clip.clip_id, "camera_id": clip.camera_id, "video": str(clip.path("video")),
                 "condition": clip.condition or "?", "meteo": clip.meteo, "date": clip.date, "heure": clip.heure,
                 "duration_s": round(duration, 1), "frames": frames, "native_fps": round(native_fps, 2),
                 "analysis_fps": round(w.source.effective_fps, 2), "processing_fps": round(frames / elapsed, 2),
                 "backend": w.detector.name, "model": cfg.detector.model if w.detector.name == "yolo" else "-",
                 "calibration_version": w.calibration.version if w.calibration else None,
                 "camera_bougee": clip.camera_bougee, "missing": []}

    # --- comptage
    p = clip.path("gt_counts")
    if p:
        gt = load_counts(p)
        labels = {}
        for line in cfg.lines:
            labels[(line.id, 1)], labels[(line.id, -1)] = line.positive_label, line.negative_label
        sysc = [{"t": c.t, "direction_label": labels[(c.line_id, c.direction)], "cls": c.cls,
                 "speed_kmh": c.speed_kmh}
                for cnt in w.counters if cnt.id == gt.line_id for c in cnt.crossings
                if gt.t_start <= c.t <= gt.t_end]
        if not any(cnt.id == gt.line_id for cnt in w.counters):
            res["missing"].append(f"ligne {gt.line_id} absente de la fiche caméra")
        res["counting"] = counting_metrics(gt.crossings, sysc, tol_s=1.5)
        res["counting"]["window_s"] = [gt.t_start, gt.t_end]
        n_gt, n_sys = len(gt.crossings), len(sysc)
        if n_gt == 0 or n_sys > 2 * n_gt + 5 or n_gt > 2 * n_sys + 5:
            res["counting"]["warning"] = (f"écart anormal ({n_sys} comptés par le système, {n_gt} à la main) : "
                                          "vérifier que le comptage manuel est complet avant d'interpréter")
        res["counting"]["line"] = gt.line_id
    else:
        res["missing"].append("comptage manuel")

    # --- vitesses
    p = clip.path("gt_speeds")
    tracks = list(w.store.tracks.values()) + w.store.finished
    if p and w.calibration is None:
        res["missing"].append("vitesse : aucune calibration active pour cette caméra")
    elif p:
        res["speed"] = speed_eval(load_speeds(p), tracks)
    else:
        res["missing"].append("vitesses de référence")

    # --- événements
    p = clip.path("gt_events")
    if p:
        gt_ev = []
        for e in load_events(p):
            delay = {"stopped_vehicle": 35.0, "no_stopping": 15.0, "congestion": 75.0}.get(e["type"], 5.0)
            gt_ev.append({**e, "lo": e["t"] - 3.0, "hi": e["t_end"] + delay})
        res["rules"] = rule_metrics(gt_ev, events, duration)
    else:
        res["missing"].append("événements réels annotés")
    res["events_emitted"] = len(events)

    # --- détection / suivi
    p = clip.path("gt_mot")
    if p:
        gt = load_cvat_mot(p)
        fps = native_fps or 25.0
        processed = {round(t, 3) for t in w.processed_t}
        gt_rows = []
        for r in gt.rows:
            t = round(r["frame"] / fps, 3)
            if t in processed:
                gt_rows.append({"frame": (clip.clip_id, t), "id": f"{clip.clip_id}:{r['id']}", "cls": r["cls"],
                                "box": [v * k for v in r["box"]]})
        pred = []
        for line in (out_dir / "tracks_mot.txt").read_text().splitlines():
            f_, t, tid, x, y, bw, bh, conf, cls = line.split(",")
            key = (clip.clip_id, round(float(t), 3))
            pred.append({"frame": key, "id": f"{clip.clip_id}:{tid}", "conf": float(conf), "cls": cls,
                         "box": [float(x), float(y), float(x) + float(bw), float(y) + float(bh)]})
        frames_gt = {r["frame"] for r in gt_rows}
        pred = [r for r in pred if r["frame"] in frames_gt]
        res["_det_gt"], res["_det_pred"] = gt_rows, pred
        res["detection"] = {**map50(gt_rows, pred, agnostic=False), "frames": len(frames_gt),
                            "gt_boxes": len(gt_rows)}
        res["tracking"] = idf1(gt_rows, pred)
    else:
        res["missing"].append("annotations CVAT (détection/suivi)")
    return res


def _met(key, v):
    if v is None:
        return None
    op, target = OBJECTIVES[key]
    return v >= target if op == ">=" else v <= target


def aggregate(results: List[dict]) -> dict:
    agg: Dict = {}
    # comptage : erreurs absolues cumulées par clip et par sens (les erreurs ne se compensent pas)
    for name, conds in (("count_day", lambda c: c not in NIGHT), ("count_night", lambda c: c in NIGHT)):
        gt = err = 0
        clips = []
        for r in results:
            if "counting" in r and conds(r["condition"]):
                for d in r["counting"]["by_direction"].values():
                    gt += d["gt"]
                    err += abs(d["sys"] - d["gt"])
                clips.append(r["clip_id"])
        fn = sum(len(r["counting"]["missed_t"]) for r in results if "counting" in r and conds(r["condition"]))
        fp = sum(len(r["counting"]["extra_t"]) for r in results if "counting" in r and conds(r["condition"]))
        agg[name] = {"value": round(1 - err / gt, 4) if gt else None, "gt_vehicles": gt, "abs_error": err,
                     "missed": fn, "extra": fp, "clips": clips,
                     "recall": round(1 - fn / gt, 4) if gt else None,
                     "precision": round((gt - fn) / (gt - fn + fp), 4) if gt and (gt - fn + fp) else None}
    errs = [e for r in results if "speed" in r for e in r["speed"]["_errors"]]
    agg["speed_mae"] = {"value": round(float(np.mean(errs)), 2) if errs else None, "n": len(errs),
                        "clips": [r["clip_id"] for r in results if "speed" in r]}
    ev = [r for r in results if "rules" in r]
    n_gt = sum(sum(v["gt"] for v in r["rules"]["per_type"].values()) for r in ev)
    n_det = sum(sum(v["detected"] for v in r["rules"]["per_type"].values()) for r in ev)
    n_false = sum(r["rules"]["false_alerts"] for r in ev)
    hours = sum(r["duration_s"] for r in ev) / 3600.0
    agg["rules_recall"] = {"value": round(n_det / n_gt, 4) if n_gt else None, "gt_events": n_gt,
                           "detected": n_det, "clips": [r["clip_id"] for r in ev]}
    agg["false_per_hour"] = {"value": round(n_false / hours, 2) if hours else None, "false_alerts": n_false,
                             "hours": round(hours, 2)}
    gt_rows = [x for r in results for x in r.get("_det_gt", [])]
    pred = [x for r in results for x in r.get("_det_pred", [])]
    agg["mAP50"] = {"value": round(map50(gt_rows, pred)["mAP50_vehicle"], 4) if gt_rows else None,
                    "boxes": len(gt_rows)}
    agg["IDF1"] = {"value": idf1(gt_rows, pred)["IDF1"] if gt_rows else None}
    fps = [r["processing_fps"] for r in results]
    agg["fps"] = {"value": round(min(fps), 2) if fps else None,
                  "note": "cadence la plus basse, 1 caméra à la fois ; pour 4 caméras utiliser `bench`"}
    for k, v in agg.items():
        v["met"] = _met(k, v["value"])
    for k in ("count_day", "count_night"):      # des erreurs qui se compensent ne valident pas l'objectif
        v = agg[k]
        if v["met"] and (not _met(k, v["recall"]) or not _met(k, v["precision"])):
            v["met"] = False
    # pas de conclusion sur des bases trop petites
    if agg["false_per_hour"]["hours"] < 1.0:
        agg["false_per_hour"]["met"] = None
        agg["false_per_hour"]["note"] = "moins d'1 h annotée : non concluant"
    if 0 < agg["rules_recall"]["gt_events"] < 10:
        agg["rules_recall"]["met"] = None
        agg["rules_recall"]["note"] = "moins de 10 événements réels : non concluant"
    return agg


def evaluate_manifest(manifest: str, split: str, out: str, backend: Optional[str] = None,
                      only: Optional[List[str]] = None, overrides=None, label: str = "") -> dict:
    clips = read_manifest(manifest)
    problems = check_manifest(clips)
    if problems:
        raise ValueError("Manifeste invalide :\n  " + "\n  ".join(problems))
    sel = [c for c in clips if c.split == split and (not only or c.clip_id in only)]
    if not sel:
        raise ValueError(f"aucun clip dans l'ensemble « {split} »")
    tag = f"_{label}" if label else ""
    out_dir = Path(out) / f"{split}_{datetime.now():%Y%m%d_%H%M%S}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for c in sel:
        print(f"[{len(results) + 1}/{len(sel)}] {c.clip_id} ({c.camera_id}, {c.condition})", flush=True)
        results.append(evaluate_clip(c, out_dir / c.clip_id, backend, overrides))
    rep = {"split": split, "manifest": str(manifest), "date": datetime.now().isoformat(timespec="seconds"),
           "git": _git_rev(), "variant": label or None, "overrides": list(overrides or []), "clips": results, "aggregate": aggregate(results)}
    clean = json.loads(json.dumps(rep, default=str))
    for r in clean["clips"]:
        for k in ("_det_gt", "_det_pred"):
            r.pop(k, None)
        if "speed" in r:
            r["speed"].pop("_errors", None)
    (out_dir / "rapport.json").write_text(json.dumps(clean, indent=1, ensure_ascii=False), encoding="utf-8")
    # utf-8-sig : accents lisibles dans PowerShell 5 (Get-Content) et Excel sous Windows
    (out_dir / "rapport.md").write_text(to_markdown(clean), encoding="utf-8-sig")
    print(f"Rapport : {out_dir / 'rapport.md'}")
    return clean


LABELS = {"mAP50": "Détection mAP@50", "IDF1": "Suivi IDF1", "count_day": "Comptage (jour, pointe, pluie)",
          "count_night": "Comptage (nuit)", "speed_mae": "Vitesse : erreur moyenne (km/h)",
          "rules_recall": "Règles : rappel", "false_per_hour": "Fausses alertes / heure / caméra",
          "fps": "Cadence d'analyse (images/s)"}


def to_markdown(r: dict) -> str:
    L = [f"# Évaluation sur données réelles — ensemble « {r['split']} »", "",
         f"Date : {r['date']} · commit `{r['git']}` · manifeste `{r['manifest']}`", "",
         (f"Variante : **{r.get('variant') or 'sans nom'}** — réglages modifiés : "
          + ", ".join(f"`{o}`" for o in r["overrides"]) + "\n") if r.get("overrides") else
         "Réglages : ceux des fiches caméras, sans modification.\n",
         "Tous les chiffres ci-dessous proviennent de vidéos réelles listées dans le tableau des clips. "
         "« — » signifie : non mesuré (pas de vérité terrain), et non pas zéro.", "",
         "## Indicateurs (tableau 6)", "", "| Indicateur | Valeur | Objectif | Atteint | Base de mesure |",
         "|---|---|---|---|---|"]
    a = r["aggregate"]
    bases = {
        "count_day": lambda v: (f"{v['gt_vehicles']} véhicules comptés à la main, {len(v['clips'])} clip(s) ; "
                                f"oubliés {v['missed']}, en trop {v['extra']} (rappel {v['recall']}, précision {v['precision']})"),
        "count_night": lambda v: (f"{v['gt_vehicles']} véhicules comptés à la main, {len(v['clips'])} clip(s) ; "
                                  f"oubliés {v['missed']}, en trop {v['extra']} (rappel {v['recall']}, précision {v['precision']})"),
        "speed_mae": lambda v: f"{v['n']} véhicules chronométrés",
        "rules_recall": lambda v: f"{v['gt_events']} événements réels, {len(v['clips'])} clip(s)"
                                  + (f" — {v['note']}" if v.get("note") else ""),
        "false_per_hour": lambda v: f"{v['false_alerts']} fausse(s) sur {v['hours']} h annotées"
                                    + (f" — {v['note']}" if v.get("note") else ""),
        "mAP50": lambda v: f"{v['boxes']} boîtes annotées", "IDF1": lambda v: "mêmes annotations",
        "fps": lambda v: v["note"]}
    for k, lab in LABELS.items():
        v = a[k]
        op, t = OBJECTIVES[k]
        val = "—" if v["value"] is None else v["value"]
        met = "—" if v["met"] is None else ("oui" if v["met"] else "**non**")
        L.append(f"| {lab} | {val} | {op} {t} | {met} | {bases[k](v)} |")
    L += ["", "## Clips", "", "| Clip | Caméra | Condition | Météo | Date / heure | Durée analysée | Backend | "
          "Comptage | Vitesse MAE | Règles (détectés/attendus, fausses) | mAP@50 | IDF1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["clips"]:
        cnt = c.get("counting")
        cnt_s = (f"{cnt['sys_total']}/{cnt['gt_total']} (oubliés {len(cnt['missed_t'])}, en trop {len(cnt['extra_t'])})"
                 if cnt else "—")
        sp = c.get("speed")
        sp_s = f"{sp['mae_kmh']} km/h (n={sp['n_matched']}/{sp['n_ref']})" if sp else "—"
        ru = c.get("rules")
        ru_s = (f"{sum(v['detected'] for v in ru['per_type'].values())}/"
                f"{sum(v['gt'] for v in ru['per_type'].values())}, {ru['false_alerts']}") if ru else "—"
        det = c.get("detection")
        L.append(f"| {c['clip_id']} | {c['camera_id']} | {c['condition']} | {c['meteo'] or '?'} | "
                 f"{c['date']} {c['heure']} | {c['duration_s']} s | {c['backend']} {c['model']} | {cnt_s} | {sp_s} | "
                 f"{ru_s} | {det['mAP50_vehicle'] if det and det['mAP50_vehicle'] is not None else '—'} | "
                 f"{c['tracking']['IDF1'] if c.get('tracking') else '—'} |")
    for c in r["clips"]:
        w = (c.get("counting") or {}).get("warning")
        if w:
            L += ["", f"> **Attention ({c['clip_id']})** : {w}."]
    FR = {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion", None: "?"}
    L += ["", "## Catégories (passages appariés)", "",
          "Exactitude de la catégorie sur les passages que le système a bien comptés (bus et camion "
          "confondus acceptés). Les véhicules oubliés n'y entrent pas : ils sont listés à part.", ""]
    for c in r["clips"]:
        cnt = c.get("counting")
        if not cnt or cnt.get("class_accuracy") is None:
            continue
        L.append(f"- {c['clip_id']} : **{cnt['class_accuracy']}** sur {cnt.get('class_matched', '?')} passages")
        for e in cnt.get("class_errors", []):
            L.append(f"  - t = {e['t']} s : référence {FR.get(e['ref'], e['ref'])}, système {FR.get(e['sys'], e['sys'])}")
        for m in cnt.get("missed_cls", []):
            L.append(f"  - oublié à t = {m['t']} s : {FR.get(m['ref'], m['ref'])}")
    L += ["", "## Non mesuré", ""]
    for c in r["clips"]:
        if c["missing"]:
            L.append(f"- {c['clip_id']} : {', '.join(c['missing'])}")
    L += ["", "## Erreurs relevées (à analyser dans le mémoire)", ""]
    for c in r["clips"]:
        cnt = c.get("counting")
        if cnt and (cnt["missed_t"] or cnt["extra_t"]):
            L.append(f"- {c['clip_id']} — comptage : oubliés à t = {cnt['missed_t']} s ; en trop à t = {cnt['extra_t']} s")
            if cnt.get("compensated"):
                L.append(f"  - **erreurs compensées** : le total ({cnt['sys_total']}/{cnt['gt_total']}) cache "
                         f"{len(cnt['missed_t']) + len(cnt['extra_t'])} erreurs ; juger sur le rappel et la précision")
        ru = c.get("rules")
        if ru and ru["false_list"]:
            L.append(f"- {c['clip_id']} — fausses alertes : " +
                     "; ".join(f"{x['type']} à {x['t']:.1f} s ({x['zone']})" for x in ru["false_list"]))
        if ru:
            missed = [f"{t}: {v['gt'] - v['detected']}" for t, v in ru["per_type"].items() if v["gt"] > v["detected"]]
            if missed:
                L.append(f"- {c['clip_id']} — événements manqués : {', '.join(missed)}")
        sp = c.get("speed")
        if sp:
            un = [str(x["vehicle"]) for x in sp["rows"] if not x["matched"]]
            if un:
                L.append(f"- {c['clip_id']} — véhicules chronométrés non retrouvés par le suivi : {', '.join(un)}")
    return "\n".join(L) + "\n"
