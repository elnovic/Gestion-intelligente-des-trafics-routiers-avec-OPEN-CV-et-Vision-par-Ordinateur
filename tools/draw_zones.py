"""Dessiner voies, lignes de comptage, zones d'arrêt interdit et feux sur l'image d'une caméra.

    python tools\\draw_zones.py --config configs\\cameras\\ma_camera.yaml [--source clip.mp4]

Touches :
  v  nouvelle VOIE : cliquer les coins du polygone, Entrée ; puis 2 clics dans le sens normal
     de circulation (du point de départ vers l'arrivée) ; la limite de vitesse est demandée
     dans la console
  c  nouvelle LIGNE de comptage : 2 clics (en travers de la route)
  z  nouvelle ZONE d'arrêt interdit : polygone, Entrée
  f  nouveau FEU : 2 clics (coins opposés du feu), puis 2 clics pour sa ligne d'arrêt
  a  ligne d'arrêt (feu) pour la dernière voie créée : 2 clics
  u  annuler le dernier élément      s  enregistrer dans la fiche      q  quitter
Les coordonnées sont celles de l'image d'analyse (largeur `analysis.width`).
"""
import argparse
import shutil

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from vision.realdata.player import first_frame, put_lines

COLORS = {"lanes": (255, 200, 0), "lines": (0, 255, 255), "no_stopping_zones": (0, 0, 255),
          "traffic_lights": (0, 165, 255)}


def ask(prompt, default=""):
    v = input(f"{prompt} [{default}] : ").strip()
    return v or default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", help="vidéo ou URL ; par défaut source.uri de la fiche")
    ap.add_argument("--at", type=float, default=2.0, help="instant de l'image (s)")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    width = (cfg.get("analysis") or {}).get("width", 960)
    img0 = first_frame(a.source or cfg["source"]["uri"], width, a.at)
    for k in COLORS:
        cfg.setdefault(k, [])
    history = []
    state = {"mode": None, "pts": [], "stage": 0, "tmp": {}}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and state["mode"]:
            state["pts"].append([float(x), float(y)])

    cv2.namedWindow("zones", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("zones", on_mouse)

    def finish(kind, item):
        cfg[kind].append(item)
        history.append(kind)
        state.update(mode=None, pts=[], stage=0, tmp={})
        print(f"ajouté : {kind} {item.get('id')}")

    while True:
        img = img0.copy()
        for kind, col in COLORS.items():
            for it in cfg[kind]:
                if kind in ("lanes", "no_stopping_zones"):
                    cv2.polylines(img, [np.int32(it["polygon"])], True, col, 2)
                    if kind == "lanes":
                        f = np.int32(it["flow"])
                        cv2.arrowedLine(img, tuple(f[0]), tuple(f[1]), col, 2, tipLength=0.08)
                        if it.get("stop_line"):
                            s = np.int32(it["stop_line"])
                            cv2.line(img, tuple(s[0]), tuple(s[1]), (255, 255, 255), 2)
                    p = np.int32(it["polygon"]).mean(axis=0).astype(int)
                    put_lines(img, [it["id"]], tuple(p), col)
                elif kind == "lines":
                    p = np.int32(it["points"])
                    cv2.line(img, tuple(p[0]), tuple(p[1]), col, 2)
                    put_lines(img, [f"{it['id']} (+{it['positive_label']})"], tuple(p[0]), col)
                else:
                    x, y, w, h = it["roi"]
                    cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
                    s = np.int32(it["stop_line"])
                    cv2.line(img, tuple(s[0]), tuple(s[1]), col, 2)
        for p in state["pts"]:
            cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 0, 255), -1)
        if len(state["pts"]) > 1:
            cv2.polylines(img, [np.int32(state["pts"])], False, (0, 0, 255), 1)
        put_lines(img, [f"mode : {state['mode'] or '-'}  (v voie, c ligne, z zone, f feu, a ligne d'arret, "
                        "u annuler, s enregistrer, q quitter)", "Entree : fermer le polygone"],
                  (8, img.shape[0] - 30))
        cv2.imshow("zones", img)
        k = cv2.waitKey(30) & 0xFF
        m, pts = state["mode"], state["pts"]
        if k in (ord("v"), ord("c"), ord("z"), ord("f"), ord("a")):
            state.update(mode={"v": "voie", "c": "ligne", "z": "zone", "f": "feu", "a": "arret"}[chr(k)],
                         pts=[], stage=0, tmp={})
        elif k == ord("u") and history:
            kind = history.pop()
            print("retiré :", cfg[kind].pop().get("id"))
        elif k == ord("s"):
            shutil.copy(a.config, a.config + ".bak")
            with open(a.config, "w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)
            print(f"enregistré dans {a.config} (copie de sécurité : .bak)")
        elif k == ord("q") or k == 27:
            break
        # --- progression des modes
        if m == "voie":
            if state["stage"] == 0 and k == 13 and len(pts) >= 3:
                state["tmp"]["polygon"], state["pts"], state["stage"] = pts[:], [], 1
                print("cliquer 2 points dans le SENS NORMAL de circulation")
            elif state["stage"] == 1 and len(pts) == 2:
                n = len(cfg["lanes"]) + 1
                finish("lanes", {"id": ask("identifiant de la voie", f"L{n}"), "polygon": state["tmp"]["polygon"],
                                 "flow": pts[:], "speed_limit_kmh": float(ask("limite de vitesse (km/h)", "50")),
                                 "stop_anomalous": ask("arrêt anormal sur cette voie ? (o/n)", "o") == "o"})
        elif m == "ligne" and len(pts) == 2:
            n = len(cfg["lines"]) + 1
            print("Sens « + » : pour une ligne tracée de GAUCHE à DROITE, ce sont les véhicules qui DESCENDENT "
                  "dans l'image (qui s'approchent de la caméra). Tracée de droite à gauche : l'inverse.")
            finish("lines", {"id": ask("identifiant", f"C{n}"), "points": pts[:],
                             "positive_label": ask("nom du sens +", "sud"), "negative_label": ask("nom du sens -", "nord")})
        elif m == "zone" and k == 13 and len(pts) >= 3:
            finish("no_stopping_zones", {"id": ask("identifiant", f"Z{len(cfg['no_stopping_zones']) + 1}"),
                                         "polygon": pts[:]})
        elif m == "feu":
            if state["stage"] == 0 and len(pts) == 2:
                (x1, y1), (x2, y2) = pts
                state["tmp"]["roi"] = [int(min(x1, x2)), int(min(y1, y2)), int(abs(x2 - x1)), int(abs(y2 - y1))]
                state["pts"], state["stage"] = [], 1
                print("cliquer 2 points : la ligne d'arrêt du feu")
            elif state["stage"] == 1 and len(pts) == 2:
                lanes = [x.strip() for x in ask("voies contrôlées (ex. L3,L4)", "").split(",") if x.strip()]
                finish("traffic_lights", {"id": ask("identifiant", f"F{len(cfg['traffic_lights']) + 1}"),
                                          "roi": state["tmp"]["roi"], "stop_line": pts[:], "lanes": lanes})
        elif m == "arret" and len(pts) == 2 and cfg["lanes"]:
            cfg["lanes"][-1]["stop_line"] = pts[:]
            print(f"ligne d'arrêt ajoutée à {cfg['lanes'][-1]['id']}")
            state.update(mode=None, pts=[])
    cv2.destroyAllWindows()
    print("Pensez à valider la fiche : python -m vision validate", a.config)


if __name__ == "__main__":
    main()
