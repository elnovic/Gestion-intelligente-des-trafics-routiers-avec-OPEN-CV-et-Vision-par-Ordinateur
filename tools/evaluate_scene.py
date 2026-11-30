"""Compare la sortie du moteur vision à la vérité terrain de la scène de test.

  python tools/evaluate_scene.py --gt data/test_scene_groundtruth.json --out outputs/demo-scene-test
Code de sortie 1 si un critère n'est pas atteint (utilisable en intégration continue).
"""
import argparse
import json
import sys
from pathlib import Path


def evaluate(gt: dict, out_dir: Path) -> dict:
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    events = [json.loads(l) for l in (out_dir / "event.jsonl").read_text(encoding="utf-8").splitlines() if l]
    infractions = [e for e in events if e["category"] == "infraction"]
    # comptage : vérité terrain des voies + véhicules scriptés qui franchissent les lignes
    expected = dict(gt["counts"])
    expected["EB"] += 1          # excès de vitesse
    expected["NB"] += 1          # feu rouge
    expected["WB"] += 1          # contresens (sens négatif)
    counts = {k: v["total"] for k, v in summary["lines"].items()}
    count_err = {k: counts.get(k, 0) - n for k, n in expected.items()}
    # événements : chaque événement attendu doit être trouvé dans sa fenêtre de temps
    found, used = [], set()
    for g in gt["events"]:
        hit = next((i for i, e in enumerate(infractions) if i not in used and e["type"] == g["type"]
                    and g["t_min"] <= e["t"] <= g["t_max"]), None)
        found.append({**g, "detected": hit is not None})
        if hit is not None:
            used.add(hit)
    false_pos = [{"type": e["type"], "t": round(e["t"], 1)} for i, e in enumerate(infractions) if i not in used]
    tp = sum(f["detected"] for f in found)
    return {"counts": counts, "expected_counts": expected, "count_errors": count_err,
            "count_accuracy": round(1 - sum(map(abs, count_err.values())) / sum(expected.values()), 3),
            "events": found, "false_positives": false_pos,
            "event_recall": round(tp / len(found), 3),
            "event_precision": round(tp / max(len(infractions), 1), 3),
            "processing_fps": summary.get("processing_fps")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/test_scene_groundtruth.json")
    ap.add_argument("--out", default="outputs/demo-scene-test")
    ap.add_argument("--min-count-accuracy", type=float, default=0.95)
    a = ap.parse_args()
    r = evaluate(json.load(open(a.gt, encoding="utf-8")), Path(a.out))
    print(json.dumps(r, indent=2, ensure_ascii=False))
    ok = r["count_accuracy"] >= a.min_count_accuracy and r["event_recall"] == 1.0 and not r["false_positives"]
    sys.exit(0 if ok else 1)
