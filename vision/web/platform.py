"""Pages de la plateforme : vidéos, éditeur de zones, caméra en direct, traitements, résultats, rapports."""
from __future__ import annotations

import atexit
import csv
import html
import io
import json
import os
import re
import shutil
import time
from pathlib import Path

import yaml
from flask import (Response, abort, flash, g, jsonify, redirect, render_template, request, send_file,
                   url_for)
from werkzeug.utils import secure_filename

from pydantic import ValidationError

from ..config import CameraConfig
from .jobs import KINDS, JobManager

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".webm", ".m4v"}


def md_to_html(text: str) -> str:
    """Rendu Markdown minimal (titres, tableaux, listes, citations, gras, code) pour les rapports."""
    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    out, table, ul = [], [], False

    def flush_table():
        if table:
            rows = [r for r in table if not re.fullmatch(r"\|?[\s|:-]+\|?", r)]
            out.append("<table>")
            for i, r in enumerate(rows):
                cells = [c.strip() for c in r.strip().strip("|").split("|")]
                tag = "th" if i == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            out.append("</table>")
            table.clear()
    for line in text.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if ul and not line.startswith(("- ", "  - ")):
            out.append("</ul>")
            ul = False
        if line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{min(n + 1, 4)}>{inline(line[n:].strip())}</h{min(n + 1, 4)}>")
        elif line.startswith(("- ", "  - ")):
            if not ul:
                out.append("<ul>")
                ul = True
            out.append(f"<li>{inline(line.strip()[2:])}</li>")
        elif line.startswith(">"):
            out.append(f"<div class='flash'>{inline(line.lstrip('> '))}</div>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    flush_table()
    if ul:
        out.append("</ul>")
    return "\n".join(out)


KIND_FR = {"lanes": "Voie", "lines": "Ligne", "no_stopping_zones": "Zone", "traffic_lights": "Feu"}
FIELD_FR = {"flow": "flèche du sens", "polygon": "contour", "points": "tracé", "roi": "cadre du feu",
            "stop_line": "ligne d'arrêt", "lanes": "voies concernées", "id": "identifiant",
            "speed_limit_kmh": "limite de vitesse"}


def explain_errors(exc, data: dict) -> str:
    """Erreurs de validation en français lisible : « Voie L1 (flèche du sens) : … »."""
    out = []
    for e in exc.errors():
        loc, msg = e.get("loc", ()), str(e.get("msg", "")).replace("Value error, ", "")
        if len(loc) >= 2 and loc[0] in KIND_FR and isinstance(loc[1], int):
            try:
                ident = data[loc[0]][loc[1]].get("id", loc[1] + 1)
            except (IndexError, AttributeError, KeyError):
                ident = loc[1] + 1
            what = f"{KIND_FR[loc[0]]} {ident}"
            if len(loc) >= 3:
                what += f" ({FIELD_FR.get(loc[2], loc[2])})"
            if "identiques" in msg or "identical" in msg:
                msg += " — supprimer l'élément (✕) et le retracer avec deux clics bien séparés"
            out.append(f"{what} : {msg}")
        else:
            out.append(f"{'.'.join(map(str, loc)) or 'fiche'} : {msg}")
    return " ; ".join(out)


def read_catalogue(path: Path) -> list:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def register_platform(app, ctx: dict) -> None:
    cameras = ctx["cameras"]
    login_required = ctx["login_required"]
    store = ctx["store"]
    settings = ctx["settings"]
    ingester = ctx["ingester"]
    instance: Path = ctx["instance"]
    root = Path.cwd()
    jobs = JobManager(root, instance / "jobs")
    app.extensions["trafic"]["jobs"] = jobs
    atexit.register(jobs.stop_all)
    clips_dir = Path(settings.get("clips_dir", "data/clips"))

    def out_dir(cid: str) -> Path:
        return Path(settings["jsonl_dir"]).resolve() / cid

    def cam_or_404(cid: str) -> dict:
        c = cameras().get(cid)
        if not c or c["cfg"] is None:
            abort(404)
        return c

    def is_file_source(c) -> bool:
        return c["cfg"].source.kind in ("file", "auto") and not c["cfg"].source.uri.startswith(("http", "rtsp"))

    def _calibrated(cfg) -> bool:
        try:
            from ..geometry.calibration import CalibrationStore
            return CalibrationStore(cfg.calibration_path).active_version() is not None
        except Exception:
            return False

    @app.context_processor
    def _platform_ctx():
        return {"JOB_KINDS": KINDS}

    # ------------------------------------------------------------------ vidéos et caméras
    @app.route("/videos")
    @login_required()
    def videos():
        cams = cameras()
        cat = read_catalogue(clips_dir / "catalogue.csv")
        clips_by_cam = {}
        for r in cat:
            clips_by_cam.setdefault(r["camera_id"], []).append(r)
        running = {j.camera_id: j for j in jobs.list() if j.returncode is None}
        info = {}
        for cid, c in cams.items():
            if c["cfg"] is None:
                continue
            cfg = c["cfg"]
            info[cid] = {"zones": len(cfg.lanes) + len(cfg.lines) + len(cfg.no_stopping_zones) + len(cfg.traffic_lights),
                         "annotated": (out_dir(cid) / "annotated.webm").exists(),
                         "file": is_file_source(c), "exists": Path(cfg.source.uri).exists(),
                         "calibrated": _calibrated(cfg)}
        return render_template("videos.html", cams=cams, info=info, clips=clips_by_cam, running=running,
                               jobs=jobs.list()[:15])

    @app.route("/videos/upload", methods=["POST"])
    @login_required("admin")
    def video_upload():
        from ..realdata.addvideo import add_video
        f = request.files.get("video")
        name = (request.form.get("name") or "").strip()
        if not f or not f.filename or not name:
            flash("Choisir un fichier vidéo et lui donner un nom.")
            return redirect(url_for("videos"))
        ext = Path(f.filename).suffix.lower()
        if ext not in VIDEO_EXT:
            flash(f"Format non accepté ({ext}). Formats : {', '.join(sorted(VIDEO_EXT))}")
            return redirect(url_for("videos"))
        up = instance / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        tmp = up / f"{int(time.time())}_{secure_filename(f.filename) or 'video' + ext}"
        f.save(tmp)
        try:
            r = add_video(tmp, name, source_note=request.form.get("source", ""), move=True,
                          config_dir=settings["configs_dir"], out_dir=str(clips_dir))
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            flash(f"Échec de l'ajout : {exc}")
            return redirect(url_for("videos"))
        store.audit(g.user["username"], "video_upload", None, f"{r['camera_id']} {Path(r['video']).name}")
        msg = (f"Vidéo ajoutée : {r['largeur']}x{r['hauteur']}, {r['fps']} img/s, {r['duree_s']} s"
               + (" (cadence variable convertie en fixe)" if r["converted"] else ""))
        auto = bool(request.form.get("auto"))
        if request.form.get("stabilize"):
            jobs.start("stabilize", r["camera_id"], r["config"], r["video"], then="autozones" if auto else None)
            msg += " — stabilisation lancée" + (", puis proposition automatique des zones" if auto else "") + "."
        elif auto:
            jobs.start("autozones", r["camera_id"], r["config"], r["video"])
            msg += " — proposition automatique des zones en cours (environ une minute)."
        flash(msg)
        return redirect(url_for("zones", camera_id=r["camera_id"]))

    @app.route("/cameras/<camera_id>/delete", methods=["POST"])
    @login_required("admin")
    def camera_delete(camera_id):
        c = cam_or_404(camera_id)
        for j in jobs.running(camera_id):
            jobs.stop(j.id)
        Path(c["path"]).rename(Path(c["path"]).with_suffix(".yaml.supprime"))
        store.audit(g.user["username"], "camera_delete", None, camera_id)
        flash(f"Fiche {camera_id} retirée (renommée en .yaml.supprime ; vidéos conservées).")
        return redirect(url_for("videos"))

    # ------------------------------------------------------------------ supervision (tableau de bord)
    def _is_live(cid: str) -> bool:
        return ingester.is_active(cid)

    @app.route("/api/overview")
    @login_required()
    def api_overview():
        """Débit par caméra (minute par minute, 30 dernières minutes) et répartition par catégorie."""
        now = time.time()
        since = now - 30 * 60
        names = {cid: c["name"] for cid, c in cameras().items()}
        buckets: dict = {}
        for r in store.measures(None, since, now):
            flow = sum(float(l.get("flow_veh_h") or 0) for l in (r.get("lines") or {}).values())
            buckets.setdefault(r["camera_id"], {})[int(r["ts"] // 60)] = flow
        minutes = list(range(int(since // 60) + 1, int(now // 60) + 1))
        series = [{"id": cid, "name": names.get(cid, cid),
                   "values": [b.get(m) for m in minutes]}
                  for cid, b in sorted(buckets.items(), key=lambda kv: -sum(kv[1].values()))[:4]]
        classes = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        total, flow_total, live = 0, 0.0, []
        for cid, m in ingester.latest_measures.items():
            if not _is_live(cid) or not m:
                continue
            live.append(cid)
            for l in (m.get("lines") or {}).values():
                total += int(l.get("total") or 0)
                flow_total += float(l.get("flow_veh_h") or 0)
                for cl in (l.get("totals") or {}).values():
                    for k, v in cl.items():
                        classes[k] = classes.get(k, 0) + int(v)
        return jsonify({"minutes": [m * 60 for m in minutes], "series": series, "classes": classes,
                        "total": total, "flow": round(flow_total), "live": live})

    @app.route("/api/demo/start", methods=["POST"])
    @login_required("admin")
    def api_demo_start():
        """Lance la diffusion en direct sur 4 caméras prêtes (flux en direct d'abord, puis vidéos)."""
        ready = []
        for cid, c in cameras().items():
            cfg = c["cfg"]
            if cfg is None or not (cfg.lanes or cfg.lines):
                continue
            if not is_file_source(c) or Path(cfg.source.uri).exists():
                ready.append((0 if not is_file_source(c) else 1, cid, c))
        ready.sort(key=lambda x: (x[0], x[1]))
        started, skipped = [], []
        for _, cid, c in ready:
            if len(started) + len([j for j in jobs.list() if j.returncode is None and j.kind == "live"]) >= 4:
                break
            if jobs.running(cid):
                continue
            try:
                jobs.start("live", cid, c["path"], c["cfg"].source.uri)
                started.append(cid)
            except RuntimeError as exc:
                skipped.append(f"{cid} : {exc}")
        store.audit(g.user["username"], "demo_start", None, ", ".join(started))
        return jsonify({"ok": bool(started), "started": started, "skipped": skipped,
                        "error": None if started else "aucune caméra prête (zones à tracer) ou déjà en cours"})

    @app.route("/api/demo/stop", methods=["POST"])
    @login_required("admin")
    def api_demo_stop():
        n = len([j for j in jobs.list() if j.returncode is None])
        jobs.stop_all()
        store.audit(g.user["username"], "demo_stop", None, str(n))
        return jsonify({"ok": True, "stopped": n})

    # ------------------------------------------------------------------ caméras 511 (flux publics)
    @app.route("/cameras511")
    @login_required("admin")
    def cameras511():
        from ..sources import discovery_511 as d5
        portal = request.args.get("portal", "ga")
        q = request.args.get("q", "")
        data = d5.load_cache(portal)
        found = d5.search(data["cameras"], q) if data else []
        have = {cid for cid in cameras()}
        return render_template("cameras511.html", portal=portal, portals=d5.KNOWN_PORTALS, q=q, data=data,
                               found=found[:200], n_found=len(found), have=have, stub_id=d5.stub_id,
                               key_env=d5.key_env(portal), has_key=portal in d5.NO_KEY or bool(os.environ.get(d5.key_env(portal))))

    @app.route("/cameras511/refresh", methods=["POST"])
    @login_required("admin")
    def cameras511_refresh():
        from ..sources import discovery_511 as d5
        portal = request.form.get("portal", "ga")
        data = d5.load_cache(portal)
        if data and time.time() - data["fetched"] < 60:
            flash("Liste déjà actualisée il y a moins d'une minute (l'API limite à 10 appels par minute).")
        else:
            try:
                data = d5.refresh_cache(portal)
                n = sum(1 for c in data["cameras"] if c.get("video_url"))
                flash(f"Liste actualisée : {len(data['cameras'])} vues, dont {n} avec flux vidéo.")
                store.audit(g.user["username"], "511_refresh", None, portal)
            except RuntimeError as exc:
                flash(f"Échec : {exc}")
        return redirect(url_for("cameras511", portal=portal))

    @app.route("/api/cameras511/probe", methods=["POST"])
    @login_required("admin")
    def cameras511_probe():
        from ..sources import discovery_511 as d5
        body = request.get_json(force=True)
        data = d5.load_cache(body.get("portal", "ga")) or {"cameras": []}
        cam = next((c for c in data["cameras"] if c["id"] == body.get("id")), None)
        if not cam or not cam.get("video_url"):
            return jsonify({"ok": False, "error": "caméra inconnue ou sans flux vidéo"}), 404
        return jsonify(d5.probe(cam["video_url"]))

    @app.route("/cameras511/add", methods=["POST"])
    @login_required("admin")
    def cameras511_add():
        from ..sources import discovery_511 as d5
        portal, cid511 = request.form.get("portal", "ga"), request.form.get("id", "")
        data = d5.load_cache(portal) or {"cameras": []}
        cam = next((c for c in data["cameras"] if c["id"] == cid511), None)
        if not cam or not cam.get("video_url"):
            flash("Caméra inconnue ou sans flux vidéo.")
            return redirect(url_for("cameras511", portal=portal))
        pr = d5.probe(cam["video_url"])
        if not pr["ok"]:
            flash(f"Flux illisible depuis ce PC ({pr.get('error')}) : caméra non ajoutée. En choisir une autre.")
            return redirect(url_for("cameras511", portal=portal, q=request.form.get("q", "")))
        path = d5.write_camera_stub(cam, settings["configs_dir"], fps=pr.get("fps"))
        cid = path.stem
        store.audit(g.user["username"], "511_add", None, f"{portal} {cid511} -> {cid}")
        try:
            jobs.start("autozones", cid, str(path))
            flash(f"Caméra ajoutée ({pr['width']}x{pr['height']}, {pr['fps']} img/s). Le système observe le "
                  "flux pendant 30 s pour proposer les zones.")
        except RuntimeError as exc:
            flash(f"Caméra ajoutée ; proposition des zones non lancée : {exc}")
        return redirect(url_for("zones", camera_id=cid))

    # ------------------------------------------------------------------ éditeur de zones
    @app.route("/cameras/<camera_id>/frame.jpg")
    @login_required()
    def camera_frame(camera_id):
        c = cam_or_404(camera_id)
        cache = out_dir(camera_id) / "frame.jpg"
        src = Path(c["cfg"].source.uri)
        if is_file_source(c) and src.exists():
            if not cache.exists() or cache.stat().st_mtime < src.stat().st_mtime \
                    or request.args.get("refresh"):
                import cv2
                from ..realdata.player import first_frame
                cache.parent.mkdir(parents=True, exist_ok=True)
                try:
                    img = first_frame(str(src), c["cfg"].analysis.width, float(request.args.get("t", 2.0)))
                except SystemExit:
                    abort(404)
                cv2.imwrite(str(cache), img)
            return send_file(cache, max_age=0)
        snap = out_dir(camera_id) / "snapshot.jpg"
        if snap.exists():
            return send_file(snap, max_age=0)
        # flux en direct sans image encore reçue : on en prend une (ffmpeg), gardée 10 minutes
        if not is_file_source(c):
            if not cache.exists() or time.time() - cache.stat().st_mtime > 600 or request.args.get("refresh"):
                import cv2
                from ..realdata.player import stream_frame
                try:
                    img = stream_frame(c["cfg"].source.uri, c["cfg"].analysis.width)
                except Exception as exc:
                    return Response(f"Image du flux indisponible : {exc}", status=404, mimetype="text/plain")
                cache.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cache), img)
            return send_file(cache, max_age=0)
        abort(404)

    @app.route("/cameras/<camera_id>/zones")
    @login_required("admin")
    def zones(camera_id):
        c = cam_or_404(camera_id)
        cfg = c["cfg"].model_dump(mode="json")
        geo = {k: cfg[k] for k in ("lanes", "lines", "no_stopping_zones", "traffic_lights")}
        prop = out_dir(camera_id) / "zones_proposees.json"
        run = jobs.running(camera_id)
        return render_template("zones.html", cam=c, geo=json.dumps(geo),
                               running=bool(run) and run[0].kind != "autozones",
                               auto_running=bool(run) and run[0].kind == "autozones",
                               has_proposal=prop.exists() and prop.stat().st_mtime >= Path(c["path"]).stat().st_mtime)

    @app.route("/cameras/<camera_id>/zones_proposees.json")
    @login_required("admin")
    def zones_proposal(camera_id):
        cam_or_404(camera_id)
        p = out_dir(camera_id) / "zones_proposees.json"
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="application/json", max_age=0)

    @app.route("/api/cameras/<camera_id>/zones", methods=["POST"])
    @login_required("admin")
    def zones_save(camera_id):
        c = cam_or_404(camera_id)
        body = request.get_json(force=True)
        path = Path(c["path"])
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for k in ("lanes", "lines", "no_stopping_zones", "traffic_lights"):
            data[k] = body.get(k, [])
        if body.get("name"):
            data["name"] = body["name"]
        try:
            CameraConfig.model_validate(data)
        except ValidationError as exc:
            return jsonify({"ok": False, "error": explain_errors(exc, data)}), 400
        shutil.copy(path, path.with_suffix(".yaml.bak"))
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        store.audit(g.user["username"], "zones_save", None,
                    f"{camera_id}: {len(data['lanes'])} voies, {len(data['lines'])} lignes")
        return jsonify({"ok": True, "restart": bool(jobs.running(camera_id))})

    # ------------------------------------------------------------------ traitements
    @app.route("/api/jobs")
    @login_required()
    def api_jobs():
        return jsonify([dict(j.to_dict(), log=j.tail(8)) for j in jobs.list()[:30]])

    @app.route("/api/jobs/start", methods=["POST"])
    @login_required("admin")
    def api_job_start():
        body = request.get_json(force=True)
        kind, cid = body.get("kind"), body.get("camera_id")
        if kind not in KINDS:
            abort(400)
        c = cam_or_404(cid)
        cfg = c["cfg"]
        if kind == "autozones":
            (out_dir(cid) / "zones_proposees.json").unlink(missing_ok=True)
        if kind in ("analyse", "stabilize") and not is_file_source(c):
            return jsonify({"ok": False, "error": "réservé aux vidéos locales"}), 400
        if kind in ("live", "analyse") and not (cfg.lanes or cfg.lines):
            return jsonify({"ok": False, "error": "tracer d'abord au moins une voie ou une ligne de comptage"}), 400
        if kind == "analyse":
            (out_dir(cid) / "annotated.webm").unlink(missing_ok=True)
        try:
            job = jobs.start(kind, cid, c["path"], cfg.source.uri)
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 409
        store.audit(g.user["username"], f"job_{kind}", None, cid)
        return jsonify({"ok": True, "job": job.to_dict()})

    @app.route("/api/jobs/<jid>/stop", methods=["POST"])
    @login_required("admin")
    def api_job_stop(jid):
        ok = jobs.stop(jid)
        store.audit(g.user["username"], "job_stop", None, jid)
        return jsonify({"ok": ok})

    @app.route("/api/jobs/<jid>/log")
    @login_required()
    def api_job_log(jid):
        j = jobs.jobs.get(jid) or abort(404)
        return Response(j.tail(200), mimetype="text/plain; charset=utf-8")

    # ------------------------------------------------------------------ direct
    @app.route("/live/<camera_id>.jpg")
    @login_required()
    def live_jpg(camera_id):
        p = out_dir(camera_id) / "live.jpg"
        if not p.exists():
            abort(404)
        return send_file(p, max_age=0)

    @app.route("/live/<camera_id>.mjpg")
    @login_required()
    def live_mjpg(camera_id):
        p = out_dir(camera_id) / "live.jpg"

        def gen():
            last, idle = 0.0, 0.0
            while idle < 60:
                try:
                    m = p.stat().st_mtime
                    if m != last:
                        last, idle = m, 0.0
                        data = p.read_bytes()
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                except OSError:
                    pass
                time.sleep(0.1)
                idle += 0.1
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.route("/camera/<camera_id>")
    @login_required()
    def camera_page(camera_id):
        c = cam_or_404(camera_id)
        cfg = c["cfg"]
        geo = {"lines": [{"id": l.id, "points": l.points} for l in cfg.lines] if cfg else [],
               "lanes": [{"id": l.id, "polygon": l.polygon} for l in cfg.lanes] if cfg else []}
        return render_template("camera.html", cam=c, file_source=is_file_source(c), calibrated=_calibrated(cfg),
                               geo=json.dumps(geo).replace("</", "<\\/"))

    @app.route("/api/camera/<camera_id>/events")
    @login_required()
    def api_camera_events(camera_id):
        from ..types import EVENT_LABELS_FR
        return jsonify([{"id": e["id"], "ts": e["ts"], "type": EVENT_LABELS_FR.get(e["type"], e["type"]),
                         "severity": e["severity"], "status": e["status"]}
                        for e in store.events(camera=camera_id, limit=15)])

    # ------------------------------------------------------------------ passages (type, sens, vitesse, plaque)
    PLATE_FR = {"read": "lue", "unreadable": "illisible", "too_small": "trop petite", "no_plate": "non visible",
                "disabled": "lecture désactivée", "error": "erreur", "no_image": "pas d'image", None: "en cours"}

    def _passage_json(p):
        return {"id": p["id"], "camera_id": p["camera_id"], "ts": p["ts"], "t": p["t"], "line": p["line"],
                "direction": p["direction"], "cls": p["cls"], "speed_kmh": p["speed_kmh"],
                "plate_status": p["plate_status"], "plate": PLATE_FR.get(p["plate_status"], p["plate_status"]),
                "plate_conf": p["plate_conf"], "has_plate": bool(p["plate_ct"]),
                "thumb": url_for("passage_thumb", camera_id=p["camera_id"], name=p["thumb"]) if p["thumb"] else None}

    @app.route("/api/passages")
    @login_required()
    def api_passages():
        rows = store.passages(camera=request.args.get("camera") or None,
                              limit=min(500, int(request.args.get("limit", 30))))
        return jsonify([_passage_json(p) for p in rows])

    @app.route("/passages/<camera_id>/<name>")
    @login_required()
    def passage_thumb(camera_id, name):
        p = out_dir(secure_filename(camera_id)) / "passages" / secure_filename(name)
        if not p.exists():
            abort(404)
        return send_file(p, max_age=3600)

    @app.route("/api/passages/<pid>/plate", methods=["POST"])
    @login_required()
    def api_passage_plate(pid):
        """Affichage du texte de la plaque, à la demande, réservé aux comptes autorisés, tracé."""
        vault = app.extensions["trafic"].get("vault")
        if not g.user["can_view_plates"] or vault is None:
            store.audit(g.user["username"], "plate_denied", None, f"passage {pid}")
            return jsonify({"ok": False, "error": "non autorisé"}), 403
        p = store.passage(pid)
        if not p or not p["plate_ct"]:
            abort(404)
        try:
            text = vault.decrypt(p["plate_ct"], pid)
        except Exception:
            return jsonify({"ok": False, "error": "déchiffrement impossible (clé différente ?)"}), 409
        store.audit(g.user["username"], "plate_view", None, f"passage {pid}")
        return jsonify({"ok": True, "plate": text})

    @app.route("/export/passages.csv")
    @login_required()
    def export_passages():
        rows = store.passages(camera=request.args.get("camera") or None, limit=100000)
        out = io.StringIO()
        w = csv.writer(out, delimiter=";")
        w.writerow(["date", "camera", "ligne", "sens", "type", "vitesse_kmh", "plaque_statut", "plaque_confiance"])
        for p in rows:
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p["ts"])), p["camera_id"], p["line"],
                        p["direction"], p["cls"], p["speed_kmh"] if p["speed_kmh"] is not None else "",
                        PLATE_FR.get(p["plate_status"], p["plate_status"]), p["plate_conf"] or ""])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=passages.csv"})

    # ------------------------------------------------------------------ résultats
    @app.route("/cameras/<camera_id>/results")
    @login_required()
    def results(camera_id):
        c = cam_or_404(camera_id)
        m = ingester.latest_measures.get(camera_id)
        evs = store.events(camera=camera_id, limit=200)
        by_type = {}
        for e in evs:
            by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        summary = None
        sp = out_dir(camera_id) / "annotated.json"
        if sp.exists():
            try:
                summary = json.loads(sp.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return render_template("results.html", cam=c, m=m, summary=summary, events=evs[:50], by_type=by_type,
                               annotated=(out_dir(camera_id) / "annotated.webm").exists(),
                               cam_jobs=[j for j in jobs.list() if j.camera_id == camera_id][:10])

    @app.route("/annotated/<camera_id>.webm")
    @login_required()
    def annotated(camera_id):
        p = out_dir(camera_id) / "annotated.webm"
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="video/webm", conditional=True, max_age=0)

    @app.route("/rapports")
    @login_required()
    def reports():
        items = []
        for p in sorted(Path("resultats").glob("*/rapport.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            items.append({"name": p.parent.name, "mtime": p.stat().st_mtime})
        return render_template("reports.html", items=items)

    @app.route("/rapports/<name>")
    @login_required()
    def report(name):
        p = Path("resultats") / secure_filename(name) / "rapport.md"
        if not p.exists():
            abort(404)
        return render_template("report.html", name=name,
                               body=md_to_html(p.read_text(encoding="utf-8-sig")))
