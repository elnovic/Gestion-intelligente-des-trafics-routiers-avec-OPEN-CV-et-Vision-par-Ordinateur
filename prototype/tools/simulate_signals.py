"""Compare feux adaptatifs et cycle fixe en boucle fermée (modèle de files simple).

Arrivées de Poisson par voie, écoulement à débit de saturation pendant le vert.
Le contrôleur ne voit que la file de chaque voie (ce que la vision mesure).

  python tools/simulate_signals.py --minutes 60 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic.signal_control import Phase, SignalController  # noqa: E402

SCENARIOS = {
    # débits d'arrivée (veh/s) par voie
    "equilibre":        {"EB": 0.15, "WB": 0.15, "SB": 0.15, "NB": 0.15},
    "axe_principal":    {"EB": 0.25, "WB": 0.22, "SB": 0.06, "NB": 0.05},
    "heure_de_pointe":  {"EB": 0.24, "WB": 0.12, "SB": 0.14, "NB": 0.05},
    "nuit":             {"EB": 0.03, "WB": 0.02, "SB": 0.02, "NB": 0.01},
}


def make_controller(mode: str) -> SignalController:
    return SignalController(phases=[
        Phase("EW", ["EB", "WB"], min_green=8, max_green=45, fixed_green=25),
        Phase("NS", ["SB", "NB"], min_green=8, max_green=45, fixed_green=25),
    ], mode=mode, yellow=3, all_red=2)


def run(mode: str, rates: dict, seconds: float, seed: int, dt: float = 0.5,
        sat_flow: float = 0.5, lost: float = 2.0) -> dict:
    rng = np.random.default_rng(seed)
    ctrl = make_controller(mode)
    queues = {l: [] for l in rates}          # temps d'arrivée des véhicules en attente
    credit = {l: 0.0 for l in rates}
    waits, served = [], 0
    t = 0.0
    while t < seconds:
        for l, r in rates.items():
            for _ in range(rng.poisson(r * dt)):
                queues[l].append(t)
        st = ctrl.update(t, {l: float(len(q)) for l, q in queues.items()})
        for l, light in st["lights"].items():
            if light == "green" and st["elapsed"] >= lost:
                credit[l] += sat_flow * dt
                while credit[l] >= 1 and queues[l]:
                    waits.append(t - queues[l].pop(0)); credit[l] -= 1; served += 1
                if not queues[l]:
                    credit[l] = 0.0
            else:
                credit[l] = 0.0
        t += dt
    left = [seconds - a for q in queues.values() for a in q]
    allw = np.array(waits + left)
    return {"mean_wait_s": float(allw.mean()) if len(allw) else 0.0,
            "p95_wait_s": float(np.percentile(allw, 95)) if len(allw) else 0.0,
            "served": served, "remaining": len(left)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = {}
    print(f"{'scénario':<16}{'fixe (s)':>10}{'adaptatif (s)':>15}{'gain':>8}   p95 fixe/adapt.")
    for name, rates in SCENARIOS.items():
        res = {m: [run(m, rates, a.minutes * 60, s) for s in range(a.seeds)]
               for m in ("fixed", "adaptive")}
        f = np.mean([r["mean_wait_s"] for r in res["fixed"]])
        ad = np.mean([r["mean_wait_s"] for r in res["adaptive"]])
        pf = np.mean([r["p95_wait_s"] for r in res["fixed"]])
        pa = np.mean([r["p95_wait_s"] for r in res["adaptive"]])
        out[name] = {"fixed_mean_wait_s": round(f, 1), "adaptive_mean_wait_s": round(ad, 1),
                     "gain_pct": round(100 * (f - ad) / f, 1),
                     "fixed_p95_s": round(pf, 1), "adaptive_p95_s": round(pa, 1)}
        print(f"{name:<16}{f:>10.1f}{ad:>15.1f}{100 * (f - ad) / f:>7.0f}%   {pf:.0f} / {pa:.0f}")
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/signal_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
