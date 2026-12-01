"""Point d'entrée : ``python -m vision <commande>``.

Commandes :
  run        analyser une ou plusieurs caméras (un processus par caméra)
  collect    enregistrer des clips réels d'un flux 511 (ffmpeg, sans réencodage)
  tfl        caméras de Londres (TfL JamCams) : lister, collecter des extraits réels
  manifest   créer / vérifier le manifeste des clips réels (découpage par caméra)
  evaluate   mesurer les indicateurs sur les clips RÉELS annotés (reglage ou test)
  add-video  ajouter une vidéo locale (cadence fixe, catalogue, fiche caméra, stabilisation)
  stabilize  stabiliser une vidéo filmée par une caméra qui bouge (prétraitement)
  selftest   test du CODE sur une scène synthétique (jamais un résultat d'évaluation)
  bench      mesurer le débit (caméras simultanées, images/s) sur le PC cible
  web        lancer l'interface opérateur / administrateur
  calibrate  calibrer une caméra en ligne de commande (alternative à l'interface)
  validate   valider des fiches caméra YAML
  export     exporter YOLO26 au format OpenVINO
  discover   découvrir les caméras d'un portail 511
  purge      supprimer les preuves au-delà de la durée de conservation
  genkey     générer une clé maîtresse pour le chiffrement des plaques
"""
from __future__ import annotations

import argparse
import time
import json
import logging
import sys


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def cmd_run(a):
    if len(a.configs) == 1 or a.single:
        from .config import load_camera_config
        from .worker import CameraWorker
        cfg = load_camera_config(a.configs[0], a.set)
        if a.backend:
            cfg.detector.backend = a.backend
        CameraWorker(cfg, annotate_path=a.annotate, show=a.show).run(max_frames=a.max_frames)
    else:
        from .supervisor import run_cameras
        run_cameras(a.configs)


BANNER = ("=" * 78 + "\nTEST DU CODE SUR SCÈNE SYNTHÉTIQUE : vérifie que les règles se déclenchent.\n"
          "Ces chiffres ne sont PAS une évaluation et ne doivent pas figurer comme résultats.\n" + "=" * 78)


def cmd_selftest(a):
    from .evaluation.evaluate import evaluate, to_markdown
    from .simulation.scene import generate
    print(BANNER)
    r = generate(f"{a.out}/sim", duration=a.duration, camera_id="selftest_synthetique",
                 config_dir=f"{a.out}/configs", calibration_dir=f"{a.out}/calibrations", data_root=a.out)
    rep = evaluate(r["config"], r["gt"], r["gt_mot"], f"{a.out}/eval")
    print(to_markdown(rep))
    print(BANNER)


def cmd_collect(a):
    from .realdata.collect import record_schedule, resolve_511
    uri = a.uri
    if a.portal:
        uri = resolve_511(a.portal, a.key, a.camera_511)
        if not uri:
            raise SystemExit("caméra introuvable ou sans flux vidéo sur ce portail")
    record_schedule(uri, a.camera_id, a.every, a.count, out_dir=a.out, duration_s=a.duration,
                    segment_s=a.segment, notes=a.notes)


def cmd_add_video(a):
    from .realdata.addvideo import add_video, write_config
    r = add_video(a.input, a.name, a.camera_id, source_note=a.source, move=a.move)
    print(f"caméra « {r['camera_id']} » : {r['video']} ({r['largeur']}x{r['hauteur']}, {r['fps']} img/s, "
          f"{r['duree_s']} s){' — convertie en cadence fixe' if r['converted'] else ''}")
    if a.stabilize:
        from .realdata.stabilize import stabilize
        from pathlib import Path
        out = str(Path(r["video"]).with_name(Path(r["video"]).stem + "_stab.mp4"))
        st = stabilize(r["video"], out, log_csv=str(Path(out).with_suffix(".csv")))
        write_config(r["camera_id"], a.name, Path(out), "configs/cameras", 7.5)
        print(f"stabilisée : {out} (correction max {st['correction_max_px']} px)")
    print(f"fiche : {r['config']} -> tracer voies et lignes (interface web ou tools\\draw_zones.py)")


def cmd_stabilize(a):
    from pathlib import Path
    from .realdata.stabilize import residual_motion, stabilize
    out = a.output or str(Path(a.input).with_name(Path(a.input).stem + "_stab.mp4"))
    log = str(Path(out).with_suffix(".csv"))
    r = stabilize(a.input, out, width=a.width, ref_time=a.ref_time, log_csv=log)
    res = [x for _, x in residual_motion(out) if x is not None]
    print(json.dumps(r, ensure_ascii=False))
    if res:
        import numpy as np
        print(f"mouvement résiduel : moyenne {np.mean(res):.1f} px, max {np.max(res):.1f} px "
              f"(image de {r['taille_sortie'][0]} px de large) ; journal : {log}")
    print(f"vidéo stabilisée : {out}  -> à signaler dans la colonne notes du manifeste")
    if a.update_config:
        import yaml
        from pathlib import Path
        p = Path(a.update_config)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        data.setdefault("source", {})["uri"] = out.replace("\\", "/")
        p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"fiche mise à jour : {p} (source.uri -> vidéo stabilisée)")


def cmd_tfl(a):
    from .realdata import tfl
    if a.action == "list":
        cams = tfl.list_jamcams()
        q = (a.search or "").lower()
        sel = [c for c in cams if c.available and c.video_url and (q in c.name.lower() or q in c.view.lower())]
        for c in sel[: a.limit]:
            print(f"{c.id.replace('JamCams_', ''):>12}  {c.name[:45]:45}  vue : {c.view[:40]}")
        print(f"{len(sel)} caméra(s) disponible(s) sur {len(cams)} ({tfl.ATTRIBUTION})")
        return
    ids = [x.strip() for x in a.cameras.split(",") if x.strip()]
    paths = tfl.collect(ids, every_s=a.every, rounds=a.rounds, out_dir=a.out)
    print(f"{len(paths)} extrait(s) enregistré(s) ; catalogue : {a.out}/catalogue.csv")


def cmd_manifest(a):
    from .realdata.manifest import check_manifest, read_manifest, summary, write_manifest
    if a.action == "init":
        import csv
        from pathlib import Path
        if Path(a.manifest).exists():
            raise SystemExit(f"{a.manifest} existe déjà (ne pas l'écraser)")
        with open(a.catalogue, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh, delimiter=";"))
        base = Path(a.manifest).resolve().parent
        for r in rows:
            v = Path(r["video"]).resolve()
            r["video"] = str(v.relative_to(base) if base in v.parents else v).replace("\\", "/")
            r["config"] = f"../configs/cameras/{r['camera_id']}.yaml"
        write_manifest(a.manifest, rows)
        print(f"{len(rows)} clip(s) -> {a.manifest} : compléter split, condition, meteo, gt_*")
        return
    clips = read_manifest(a.manifest)
    errs = check_manifest(clips)
    print(summary(clips))
    if errs:
        print("\nPROBLÈMES :")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    print("\nManifeste valide.")


def cmd_evaluate(a):
    from .realdata.evaluate_real import evaluate_manifest
    evaluate_manifest(a.manifest, a.split, a.out, a.backend, a.clips.split(",") if a.clips else None,
                      overrides=a.set, label=a.label)


def cmd_bench(a):
    from .evaluation.bench import bench
    print(json.dumps(bench(a.config, a.cameras, a.seconds, a.backend, overrides=a.set), indent=2,
                     ensure_ascii=False))


def cmd_autozones(a):
    from .realdata.autozones import run_autozones
    try:
        run_autozones(a.config, a.seconds, a.out)
    except ValueError as exc:
        raise SystemExit(f"Proposition impossible : {exc}")


def cmd_web(a):
    from .web.app import create_app
    app = create_app(a.instance, public=a.public)
    jobs = app.extensions["trafic"].get("jobs")
    print(f"Interface : http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}"
          + ("  (mode public : à exposer via le tunnel https, voir docs/deploiement.md)" if a.public else ""),
          flush=True)
    try:
        try:
            from waitress import serve        # serveur de production, fonctionne sous Windows
        except ImportError:
            print("waitress absent (pip install waitress) : serveur de développement Flask utilisé.", flush=True)
            app.run(host=a.host, port=a.port, threaded=True)
        else:
            serve(app, host=a.host, port=a.port, threads=24, channel_timeout=120,
                  max_request_body_size=4 * 1024 ** 3)
    finally:
        if jobs:
            jobs.stop_all()


def cmd_calibrate(a):
    import cv2
    from .config import load_camera_config
    from .geometry.calibration import CalibrationStore, GroundCalibration
    cfg = load_camera_config(a.config)
    img_pts, wld_pts = [], []
    for pair in a.points.split(";"):
        i, w = pair.split("=")
        img_pts.append([float(v) for v in i.split(",")])
        wld_pts.append([float(v) for v in w.split(",")])
    cal = GroundCalibration.compute(img_pts, wld_pts, author="cli")
    print(f"erreur moyenne {cal.mean_error_m:.3f} m, max {cal.max_error_m:.3f} m")
    for w in cal.warnings:
        print("AVERTISSEMENT :", w)
    ref = cv2.imread(a.reference) if a.reference else None
    if a.save:
        v = CalibrationStore(cfg.calibration_path).save(cal, reference_image=ref)
        print(f"version {v} enregistrée et activée")


def cmd_validate(a):
    from .config import load_camera_config
    ok = True
    for p in a.configs:
        try:
            cfg = load_camera_config(p)
            print(f"OK   {p} ({cfg.camera_id}, {len(cfg.lanes)} voies, {len(cfg.lines)} lignes)")
        except Exception as exc:
            ok = False
            print(f"ERREUR {exc}")
    sys.exit(0 if ok else 1)


def cmd_export(a):
    from .detection.yolo_tracker import export_openvino
    print(export_openvino(a.model, a.imgsz, half=not a.fp32, int8=a.int8))


def cmd_discover(a):
    from .sources import discovery_511 as d5
    try:
        data = d5.refresh_cache(a.portal, a.key) if (a.refresh or d5.load_cache(a.portal) is None) \
            else d5.load_cache(a.portal)
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    allc = data["cameras"]
    vids = [c for c in allc if c.get("video_url")]
    when = time.strftime("%d/%m/%Y %H:%M", time.localtime(data["fetched"]))
    print(f"Portail {a.portal} (liste du {when}) : {len(allc)} vue(s) de caméra, dont {len(vids)} avec flux vidéo "
          f"et {len(allc) - len(vids)} avec image fixe seulement (inutilisables pour le suivi).")
    if allc and not vids:
        print("Ce portail ne fournit aucun flux vidéo par son API. Essayer --portal ca (Caltrans, sans clé) "
              "ou --portal ny (clé 511NY dans TRAFIC_511_NY_KEY).")
    if a.fields:
        print("Champs reçus — caméra :", ", ".join(data["fields"]["camera"]))
        print("Champs reçus — vue    :", ", ".join(data["fields"]["vue"]))
    found = d5.search(allc, a.search or "", only_video=not a.all)
    print(f"{len(found)} caméra(s) retenue(s)" + (f" pour « {a.search} »" if a.search else "") + " :")
    for i, c in enumerate(found[: a.limit]):
        line = f"{c['id']:>9}  {c['name'][:55]:55}  {c.get('roadway', '')[:12]:12} {c.get('direction', '')[:10]}"
        if a.test and i < a.test and c.get("video_url"):
            pr = d5.probe(c["video_url"])
            line += (f"  -> lisible {pr['width']}x{pr['height']} {pr['fps']} img/s" if pr["ok"]
                     else f"  -> ILLISIBLE ({pr['error']})")
        print(line)
        if a.write and c.get("video_url"):
            print("     fiche :", d5.write_camera_stub(c, a.write))


def cmd_purge(a):
    from .evidence.recorder import purge_evidence
    print(f"{purge_evidence(a.dir, a.days)} dossier(s) supprimé(s)")
    if a.db:
        from .web.store import Store
        print(f"{Store(a.db).purge(a.days)} événement(s) anonymisé(s)")


def cmd_genkey(a):
    from .privacy.vault import ENV_KEY, generate_master_key
    k = generate_master_key()
    print(f"{ENV_KEY}={k}")
    print("À placer dans les variables d'environnement (fichier .env non versionné).", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m vision", description="Gestion intelligente du trafic routier")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run")
    s.add_argument("configs", nargs="+")
    s.add_argument("--single", action="store_true", help="dans ce processus (débogage)")
    s.add_argument("--backend", choices=["yolo", "opencv"])
    s.add_argument("--max-frames", type=int)
    s.add_argument("--annotate", help="écrire une vidéo annotée (débogage)")
    s.add_argument("--show", action="store_true", help="afficher une fenêtre OpenCV")
    s.add_argument("--set", action="append", default=[], metavar="CHEMIN=VALEUR",
                   help="variante sans modifier la fiche (avec --single), ex. --set source.target_fps=15")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("selftest")
    s.add_argument("--out", default="data/selftest")
    s.add_argument("--duration", type=float, default=280.0)
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("collect")
    s.add_argument("--camera-id", required=True, help="identifiant de la caméra (= nom de sa fiche)")
    s.add_argument("--uri", help="URL .m3u8 / rtsp")
    s.add_argument("--portal", help="ou : portail 511 (ga, ny...) + --camera-511 (clé : TRAFIC_511_<PORTAIL>_KEY)")
    s.add_argument("--key", help=argparse.SUPPRESS)
    s.add_argument("--camera-511")
    s.add_argument("--duration", type=float, default=1800, help="durée de chaque session (s)")
    s.add_argument("--segment", type=int, default=600, help="durée d'un clip (s)")
    s.add_argument("--every", type=float, default=0, help="relancer toutes les N secondes")
    s.add_argument("--count", type=int, default=1, help="nombre de sessions")
    s.add_argument("--out", default="data/clips")
    s.add_argument("--notes", default="")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("add-video")
    s.add_argument("--input", required=True, help="fichier vidéo")
    s.add_argument("--name", required=True, help="nom lisible (ex. « Passerelle avenue X »)")
    s.add_argument("--camera-id", help="identifiant (par défaut : dérivé du nom)")
    s.add_argument("--source", default="", help="origine et licence (ex. « Pexels n°123, licence Pexels »)")
    s.add_argument("--stabilize", action="store_true", help="caméra tenue à la main")
    s.add_argument("--move", action="store_true", help="déplacer au lieu de copier")
    s.set_defaults(func=cmd_add_video)

    s = sub.add_parser("stabilize")
    s.add_argument("--input", required=True)
    s.add_argument("--output")
    s.add_argument("--width", type=int, default=1080, help="largeur de la vidéo produite")
    s.add_argument("--ref-time", type=float, default=0.0, help="instant de l'image de référence (s)")
    s.add_argument("--update-config", help="fiche caméra dont la source devient la vidéo stabilisée")
    s.set_defaults(func=cmd_stabilize)

    s = sub.add_parser("tfl")
    s.add_argument("action", choices=["list", "collect"])
    s.add_argument("--search", help="filtrer par nom de rue ou de vue (list)")
    s.add_argument("--limit", type=int, default=60)
    s.add_argument("--cameras", default="", help="identifiants séparés par des virgules, ex. 00001.07450")
    s.add_argument("--every", type=float, default=300, help="intervalle entre deux passages (s)")
    s.add_argument("--rounds", type=int, default=12, help="nombre de passages")
    s.add_argument("--out", default="data/clips")
    s.set_defaults(func=cmd_tfl)

    s = sub.add_parser("manifest")
    s.add_argument("action", choices=["init", "check"])
    s.add_argument("--manifest", default="data/manifeste.csv")
    s.add_argument("--catalogue", default="data/clips/catalogue.csv")
    s.set_defaults(func=cmd_manifest)

    s = sub.add_parser("evaluate")
    s.add_argument("--manifest", default="data/manifeste.csv")
    s.add_argument("--split", choices=["reglage", "test"], required=True)
    s.add_argument("--out", default="resultats")
    s.add_argument("--backend", choices=["yolo", "opencv"])
    s.add_argument("--clips", help="limiter à certains clip_id (séparés par des virgules)")
    s.add_argument("--set", action="append", default=[], metavar="CHEMIN=VALEUR",
                   help="variante sans modifier la fiche, ex. --set source.target_fps=15 (répétable)")
    s.add_argument("--label", default="", help="nom court de la variante (dans le nom du dossier)")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("bench")
    s.add_argument("--config", required=True)
    s.add_argument("--cameras", type=int, default=4)
    s.add_argument("--seconds", type=float, default=60.0)
    s.add_argument("--backend", choices=["yolo", "opencv"])
    s.add_argument("--set", action="append", default=[], metavar="CHEMIN=VALEUR")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("autozones", help="proposer voies et ligne de comptage à partir des trajectoires observées")
    s.add_argument("config")
    s.add_argument("--seconds", type=float, default=30.0, help="durée analysée (s)")
    s.add_argument("--out", help="fichier JSON (défaut : data/out/<id>/zones_proposees.json)")
    s.set_defaults(func=cmd_autozones)

    s = sub.add_parser("web")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)
    s.add_argument("--instance", default="instance", help="dossier de la base et des réglages")
    s.add_argument("--public", action="store_true",
                   help="derrière un tunnel https (Cloudflare) : cookies sécurisés, en-têtes du proxy")
    s.set_defaults(func=cmd_web)

    s = sub.add_parser("calibrate")
    s.add_argument("--config", required=True)
    s.add_argument("--points", required=True, help="'x,y=X,Y;...' (pixels d'analyse = mètres)")
    s.add_argument("--reference", help="image de référence (taille d'analyse)")
    s.add_argument("--save", action="store_true")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("validate")
    s.add_argument("configs", nargs="+")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("export")
    s.add_argument("--model", default="yolo26n.pt")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--fp32", action="store_true")
    s.add_argument("--int8", action="store_true")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("discover", help="caméras d'un portail 511 (clé dans TRAFIC_511_<PORTAIL>_KEY)")
    s.add_argument("--portal", default="ga")
    s.add_argument("--key", help=argparse.SUPPRESS)          # déconseillé : la clé resterait dans l'historique
    s.add_argument("--refresh", action="store_true", help="rappeler l'API (sinon : liste gardée en cache)")
    s.add_argument("--search", help="mots à chercher dans le nom, la route, le sens (ex. \"I-75 Atlanta\")")
    s.add_argument("--all", action="store_true", help="inclure les caméras sans flux vidéo")
    s.add_argument("--fields", action="store_true", help="afficher les noms des champs reçus de l'API")
    s.add_argument("--test", type=int, default=0, help="tester la lecture des N premiers flux (ffprobe)")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--write", help="dossier où créer les fiches YAML (ex. configs/cameras)")
    s.set_defaults(func=cmd_discover)


    s = sub.add_parser("purge")
    s.add_argument("--dir", default="data/evidence")
    s.add_argument("--days", type=int, default=30)
    s.add_argument("--db", default="instance/trafic.db")
    s.set_defaults(func=cmd_purge)

    s = sub.add_parser("genkey")
    s.set_defaults(func=cmd_genkey)

    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    a.func(a)


if __name__ == "__main__":
    main()
