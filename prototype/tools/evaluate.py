"""Compare les sorties du pipeline à la vérité terrain de la vidéo synthétique.

  python tools/evaluate.py --gt data/synthetic_groundtruth.json --events outputs/synthetic/events.csv
"""
import argparse
import csv
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--tol", type=float, default=0.5, help="tolérance temporelle (s)")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    ev = list(csv.DictReader(open(a.events)))
    report, errs = {}, []
    for lane, n_gt in gt["counts"].items():
        g = [e for e in gt["speeds_kmh"] if e["lane"] == lane]
        d = [e for e in ev if e["line"] == lane]
        used, tp = set(), 0
        for ge in g:
            best = min((i for i in range(len(d)) if i not in used),
                       key=lambda i: abs(float(d[i]["t"]) - ge["t"]), default=None)
            if best is not None and abs(float(d[best]["t"]) - ge["t"]) <= a.tol:
                used.add(best); tp += 1
                if d[best]["speed_kmh"]:
                    errs.append(float(d[best]["speed_kmh"]) - ge["kmh"])
        fp, fn = len(d) - tp, n_gt - tp
        report[lane] = {"gt": n_gt, "detected": len(d), "TP": tp, "FP": fp, "FN": fn}
    tot = {k: sum(r[k] for r in report.values()) for k in ("gt", "detected", "TP", "FP", "FN")}
    tot["precision"] = round(tot["TP"] / max(tot["detected"], 1), 3)
    tot["recall"] = round(tot["TP"] / max(tot["gt"], 1), 3)
    if errs:
        e = np.array(errs)
        tot["speed_MAE_kmh"] = round(float(np.abs(e).mean()), 2)
        tot["speed_bias_kmh"] = round(float(e.mean()), 2)
    print(json.dumps({"per_line": report, "total": tot}, indent=2))


if __name__ == "__main__":
    main()
