"""Indicateurs de succès (tableau 6) : comptage, vitesse, règles, détection (mAP@50), suivi (IDF1)."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..detection.simple_tracker import iou_matrix


# ------------------------------------------------------------------ comptage / vitesse
def match_crossings(gt: List[dict], sys: List[dict], tol_s: float = 1.0) -> List[Tuple[dict, dict]]:
    """Appariement optimal (méthode hongroise) : même sens, écart de temps <= tol_s, somme des écarts minimale.

    Plus robuste qu'un appariement au plus proche quand plusieurs véhicules passent en même temps.
    """
    if not gt or not sys:
        return []
    big = 1e6
    cost = np.full((len(gt), len(sys)), big)
    for i, g in enumerate(gt):
        for j, s in enumerate(sys):
            if s["direction_label"] == g["direction"]:
                dt = abs(s["t"] - g["t"])
                if dt <= tol_s:
                    cost[i, j] = dt
    r, c = linear_sum_assignment(cost)
    return [(gt[i], sys[j]) for i, j in zip(r, c) if cost[i, j] < big]


def counting_metrics(gt: List[dict], sys: List[dict], exclude: Sequence[Sequence[float]] = (),
                     tol_s: float = 1.0) -> dict:
    def ok(t):
        return not any(a <= t < b for a, b in exclude)
    gt = [g for g in gt if ok(g["t"])]
    sys = [s for s in sys if ok(s["t"])]
    res = {"gt_total": len(gt), "sys_total": len(sys), "by_direction": {}}
    for d in sorted({g["direction"] for g in gt} | {s["direction_label"] for s in sys}):
        ng = sum(1 for g in gt if g["direction"] == d)
        ns = sum(1 for s in sys if s["direction_label"] == d)
        res["by_direction"][d] = {"gt": ng, "sys": ns,
                                  "accuracy": round(1 - abs(ns - ng) / ng, 4) if ng else None}
    res["accuracy"] = round(1 - abs(len(sys) - len(gt)) / len(gt), 4) if gt else None
    pairs = match_crossings(gt, sys, tol_s)
    res["matched"] = len(pairs)
    mg = {id(g) for g, _ in pairs}
    ms = {id(x) for _, x in pairs}
    res["missed_t"] = [round(g["t"], 2) for g in gt if id(g) not in mg]        # oubliés par le système
    res["extra_t"] = [round(x["t"], 2) for x in sys if id(x) not in ms]       # comptés en trop
    res["compensated"] = bool(res["missed_t"]) and bool(res["extra_t"])
    res["recall"] = round(len(pairs) / len(gt), 4) if gt else None
    res["precision"] = round(len(pairs) / len(sys), 4) if sys else None
    errs = [abs(s["speed_kmh"] - g["speed_kmh"]) for g, s in pairs
            if s.get("speed_kmh") is not None and g.get("speed_kmh") is not None]
    res["speed_mae_kmh"] = round(float(np.mean(errs)), 2) if errs else None
    res["speed_p90_kmh"] = round(float(np.percentile(errs, 90)), 2) if errs else None
    res["speed_samples"] = len(errs)
    cls_ok = [g["cls"] == s["cls"] or {g["cls"], s["cls"]} <= {"bus", "truck"} for g, s in pairs]
    res["class_accuracy"] = round(float(np.mean(cls_ok)), 4) if cls_ok else None
    res["class_matched"] = len(cls_ok)
    res["class_errors"] = [{"t": round(g["t"], 2), "ref": g["cls"], "sys": s["cls"]}
                           for (g, s), ok in zip(pairs, cls_ok) if not ok]
    res["missed_cls"] = [{"t": round(g["t"], 2), "ref": g.get("cls")} for g in gt if id(g) not in mg]
    return res


# ------------------------------------------------------------------ règles
def rule_metrics(gt_events: List[dict], sys_events: List[dict], duration_s: float,
                 before_s: float = 5.0, after_s: float = 12.0) -> dict:
    used = set()
    per_type: Dict[str, dict] = defaultdict(lambda: {"gt": 0, "detected": 0, "sys": 0, "false": 0})
    matches = []
    for g in gt_events:
        tol = g.get("tolerance_s")
        if "lo" in g:
            lo, hi = g["lo"], g["hi"]
        elif tol:
            lo, hi = g["t"] - tol, g["t"] + tol
        else:
            lo, hi = g["t"] - before_s, g["t"] + after_s
        per_type[g["type"]]["gt"] += 1
        cand = [i for i, s in enumerate(sys_events) if i not in used and s["type"] == g["type"]
                and lo <= s["t"] <= hi and (g.get("zone") is None or s.get("zone") in (None, g["zone"]))]
        if cand:
            i = min(cand, key=lambda i: abs(sys_events[i]["t"] - g["t"]))
            used.add(i)
            per_type[g["type"]]["detected"] += 1
            matches.append({"type": g["type"], "gt_t": g["t"], "sys_t": sys_events[i]["t"],
                            "delay_s": round(sys_events[i]["t"] - g["t"], 2)})
    false = [s for i, s in enumerate(sys_events) if i not in used]
    for s in sys_events:
        per_type[s["type"]]["sys"] += 1
    for s in false:
        per_type[s["type"]]["false"] += 1
    n_gt = len(gt_events)
    return {
        "recall": round(sum(v["detected"] for v in per_type.values()) / n_gt, 4) if n_gt else None,
        "false_alerts": len(false),
        "false_alerts_per_hour": round(len(false) * 3600.0 / max(duration_s, 1e-6), 2),
        "per_type": dict(per_type), "matches": matches,
        "false_list": [{"type": s["type"], "t": s["t"], "zone": s.get("zone"), "track": s.get("track_id")}
                       for s in false],
    }


# ------------------------------------------------------------------ détection / suivi
def _group(rows: Iterable[dict]) -> Dict[int, List[dict]]:
    g: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        g[r["frame"]].append(r)
    return g


def average_precision(gt_rows: List[dict], pred_rows: List[dict], iou_thr: float = 0.5,
                      cls: Optional[str] = None) -> Optional[float]:
    if cls is not None:
        gt_rows = [r for r in gt_rows if r["cls"] == cls]
        pred_rows = [r for r in pred_rows if r["cls"] == cls]
    n_gt = len(gt_rows)
    if n_gt == 0:
        return None
    gts = _group(gt_rows)
    taken = {f: np.zeros(len(v), bool) for f, v in gts.items()}
    preds = sorted(pred_rows, key=lambda r: -r["conf"])
    tp = np.zeros(len(preds))
    for k, p in enumerate(preds):
        g = gts.get(p["frame"])
        if not g:
            continue
        ious = iou_matrix(np.array([p["box"]]), np.array([x["box"] for x in g]))[0]
        ious[taken[p["frame"]]] = -1
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr:
            taken[p["frame"]][j] = True
            tp[k] = 1
    ctp = np.cumsum(tp)
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(preds) + 1)
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], precision, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def map50(gt_rows: List[dict], pred_rows: List[dict], agnostic: bool = True) -> dict:
    out = {"mAP50_vehicle": average_precision(gt_rows, pred_rows)}
    if not agnostic:
        aps = {}
        for c in sorted({r["cls"] for r in gt_rows}):
            aps[c] = average_precision(gt_rows, pred_rows, cls=c)
        out["AP50_per_class"] = aps
        vals = [v for v in aps.values() if v is not None]
        out["mAP50_classes"] = float(np.mean(vals)) if vals else None
    return out


def idf1(gt_rows: List[dict], pred_rows: List[dict], iou_thr: float = 0.5) -> dict:
    gts, preds = _group(gt_rows), _group(pred_rows)
    gid = {i: k for k, i in enumerate(sorted({r["id"] for r in gt_rows}))}
    pid = {i: k for k, i in enumerate(sorted({r["id"] for r in pred_rows}))}
    C = np.zeros((len(gid), len(pid)))
    for f, g in gts.items():
        p = preds.get(f)
        if not p:
            continue
        iou = iou_matrix(np.array([x["box"] for x in g]), np.array([x["box"] for x in p]))
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] >= iou_thr:
                C[gid[g[i]["id"]], pid[p[j]["id"]]] += 1
    r, c = linear_sum_assignment(-C) if C.size else ([], [])
    idtp = float(C[r, c].sum()) if C.size else 0.0
    n_g, n_p = len(gt_rows), len(pred_rows)
    return {"IDF1": round(2 * idtp / (n_g + n_p), 4) if n_g + n_p else None,
            "IDP": round(idtp / n_p, 4) if n_p else None, "IDR": round(idtp / n_g, 4) if n_g else None,
            "gt_ids": len(gid), "pred_ids": len(pid)}
