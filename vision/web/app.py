"""Interface opérateur / administrateur (BF12) — Flask.

Opérateur : tableau de bord, alertes (réserver, consulter les preuves, confirmer/rejeter),
historique, exports. Administrateur : en plus, calibration, caméras, utilisateurs, audit.
Le déchiffrement d'une plaque exige le droit « voir les plaques » et est journalisé.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import logging
import os
import secrets
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
import yaml
from flask import (Flask, Response, abort, flash, g, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)

from ..config import load_camera_config
from ..geometry.calibration import CalibrationError, CalibrationStore, GroundCalibration
from ..privacy.vault import PlateVault, VaultKeyMissing
from ..types import CLASS_LABELS_FR, EVENT_LABELS_FR
from .ingest import Ingester
from .store import Store

log = logging.getLogger(__name__)

DEFAULT_SETTINGS = {
    "configs_dir": "configs/cameras",
    "jsonl_dir": "data/out",
    "evidence_dir": "data/evidence",
    "redis_url": None,
    "retention_days": 30,
    "clips_dir": "data/clips",
}
DETAIL_LABELS = {
    "limit_kmh": "Limite (km/h)", "excess_kmh": "Dépassement (km/h)", "peak_kmh": "Pointe (km/h)",
    "distance": "Distance à contresens", "unit": "Unité", "duration_s": "Durée (s)", "red_for_s": "Rouge depuis (s)",
    "surrounding_traffic": "Trafic autour", "occupancy": "Occupation", "mean_speed_kmh": "Vitesse moyenne (km/h)",
    "shift_px": "Décalage (px)", "reasons": "Cause", "calibration_version": "Version de calibration",
    "latency_ms": "Latence image → alerte (ms)",
}
STATUS_LABELS = {"NOUVEAU": "Nouveau", "EN_COURS": "En cours", "CONFIRME": "Confirmé", "REJETE": "Rejeté"}


def _load_settings(instance: Path) -> dict:
    instance.mkdir(parents=True, exist_ok=True)
    f = instance / "settings.yaml"
    if not f.exists():
        f.write_text(yaml.safe_dump(DEFAULT_SETTINGS, sort_keys=False), encoding="utf-8")
    s = {**DEFAULT_SETTINGS, **(yaml.safe_load(f.read_text(encoding="utf-8")) or {})}
    keyf = instance / "secret_key"
    if not keyf.exists():
        keyf.write_text(secrets.token_hex(32))
    s["secret_key"] = keyf.read_text().strip()
    return s


def create_app(instance_dir: str = "instance", start_ingester: bool = True, public: bool = False) -> Flask:
    """``public`` : derrière un tunnel https (Cloudflare) -> cookies sécurisés, en-têtes du proxy pris en compte."""
    instance = Path(instance_dir).resolve()
    settings = _load_settings(instance)
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(SECRET_KEY=settings["secret_key"], SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Lax", PERMANENT_SESSION_LIFETIME=8 * 3600,
                      MAX_CONTENT_LENGTH=4 * 1024 ** 3)
    if public:
        from werkzeug.middleware.proxy_fix import ProxyFix
        from flask.sessions import SecureCookieSessionInterface
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

        class _Session(SecureCookieSessionInterface):
            def get_cookie_secure(self, app):     # https (lien public) : cookie « Secure » ; localhost : normal
                return request.is_secure
        app.session_interface = _Session()
    failed_logins: dict = {}
    store = Store(str(instance / "trafic.db"))
    ingester = Ingester(store, settings["jsonl_dir"], settings["redis_url"])
    if start_ingester:
        ingester.start()
    app.extensions["trafic"] = {"store": store, "ingester": ingester, "settings": settings}

    if store.user_count() == 0:          # premier démarrage : compte administrateur
        pw = os.environ.get("TRAFIC_ADMIN_PASSWORD") or secrets.token_urlsafe(10)
        store.create_user("admin", pw, "admin", can_view_plates=True)
        msg = f"Compte administrateur créé : admin / {pw}  (à changer après connexion)"
        log.warning(msg)
        print(msg, flush=True)

    try:
        vault = PlateVault()
    except (VaultKeyMissing, ValueError):
        vault = None
    app.extensions["trafic"]["vault"] = vault

    # ------------------------------------------------------------------ outils
    def cameras() -> dict:
        out = {}
        for p in sorted(Path(settings["configs_dir"]).glob("*.yaml")):
            try:
                cfg = load_camera_config(p)
                out[cfg.camera_id] = {"id": cfg.camera_id, "name": cfg.name or cfg.camera_id, "path": str(p),
                                      "cfg": cfg, "error": None}
            except Exception as exc:
                out[p.stem] = {"id": p.stem, "name": p.stem, "path": str(p), "cfg": None, "error": str(exc)}
        for cid in set(ingester.latest_health) | set(ingester.latest_measures):
            out.setdefault(cid, {"id": cid, "name": cid, "path": None, "cfg": None, "error": None})
        return out

    def login_required(role: str | None = None):
        def deco(fn):
            @wraps(fn)
            def wrapper(*a, **kw):
                if "user" not in session:
                    if request.path.startswith("/api/"):
                        abort(401)
                    return redirect(url_for("login", next=request.path))
                user = store.user(session["user"])
                if not user or not user["active"]:
                    session.clear()
                    return redirect(url_for("login"))
                if role == "admin" and user["role"] != "admin":
                    abort(403)
                g.user = user
                return fn(*a, **kw)
            return wrapper
        return deco

    def check_csrf():
        tok = request.headers.get("X-CSRF") or request.form.get("csrf")
        if not tok or tok != session.get("csrf"):
            abort(400, "jeton CSRF invalide")

    @app.before_request
    def _before():
        store.release_stale()            # alerte inactive > 15 min : retour à NOUVEAU
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        if request.method == "POST" and request.endpoint != "login":
            check_csrf()

    @app.context_processor
    def _ctx():
        return {"EVENT_LABELS": EVENT_LABELS_FR, "DETAIL_LABELS": DETAIL_LABELS, "STATUS_LABELS": STATUS_LABELS, "CLASS_LABELS": CLASS_LABELS_FR,
                "user": getattr(g, "user", None), "csrf": session.get("csrf", ""),
                "fmt_ts": lambda ts: datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M:%S") if ts else "",
                "nb_new": store.counts_by_status().get("NOUVEAU", 0) if "user" in session else 0}

    # ------------------------------------------------------------------ connexion
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            ip = request.remote_addr or "?"
            recent = [t for t in failed_logins.get(ip, []) if time.time() - t < 600]
            failed_logins[ip] = recent
            if len(recent) >= 5:            # 5 échecs en 10 min : blocage temporaire
                flash("Trop de tentatives : réessayer dans quelques minutes.")
                return render_template("login.html"), 429
            u = store.authenticate(request.form.get("username", ""), request.form.get("password", ""))
            if not u:
                failed_logins[ip].append(time.time())
            if u:
                session.clear()
                session["user"] = u["username"]
                session["csrf"] = secrets.token_hex(16)
                store.audit(u["username"], "login")
                nxt = request.args.get("next", "/")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
            flash("Identifiants invalides")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        if "user" in session:
            store.audit(session["user"], "logout")
        session.clear()
        return redirect(url_for("login"))

    # ------------------------------------------------------------------ tableau de bord
    @app.route("/")
    @login_required()
    def dashboard():
        return render_template("dashboard.html", cams=cameras(), stats=store.stats_by_type())

    @app.route("/api/state")
    @login_required()
    def api_state():
        cams = []
        for cid, c in cameras().items():
            cams.append({"id": cid, "name": c["name"], "error": c["error"],
                         "health": ingester.latest_health.get(cid), "measures": ingester.latest_measures.get(cid),
                         "snapshot": url_for("snapshot", camera_id=cid), "live": _live_recent(cid),
                         "active": ingester.is_active(cid)})
        recent = store.events(limit=8)
        return jsonify({"cameras": cams, "counts": store.counts_by_status(),
                        "recent": [{"id": e["id"], "type": EVENT_LABELS_FR.get(e["type"], e["type"]),
                                    "camera": e["camera_id"], "ts": e["ts"], "status": e["status"],
                                    "severity": e["severity"], "category": e["category"]} for e in recent],
                        "now": time.time()})

    def _live_recent(cid: str) -> bool:
        p = Path(settings["jsonl_dir"]).resolve() / cid / "live.jpg"
        try:
            return time.time() - p.stat().st_mtime < 5
        except OSError:
            return False

    @app.route("/snapshot/<camera_id>.jpg")
    @login_required()
    def snapshot(camera_id):
        d = Path(settings["jsonl_dir"]).resolve() / camera_id
        if not (d / "snapshot.jpg").exists():
            abort(404)
        resp = send_from_directory(d, "snapshot.jpg")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    # ------------------------------------------------------------------ alertes
    @app.route("/alerts")
    @login_required()
    def alerts():
        f = {k: request.args.get(k) or None for k in ("status", "type", "camera")}
        fp = None
        plate_q = request.args.get("plate", "").strip()
        if plate_q:
            if not g.user["can_view_plates"] or vault is None:
                abort(403)
            fp = vault.fingerprint(plate_q)
            store.audit(g.user["username"], "plate_search", None, "recherche par empreinte")
        evs = store.events(status=f["status"], type_=f["type"], camera=f["camera"], fingerprint=fp)
        return render_template("alerts.html", events=evs, f=f, plate_q=plate_q, cams=cameras())

    @app.route("/alerts/<event_id>")
    @login_required()
    def alert(event_id):
        ev = store.event(event_id)
        if not ev:
            abort(404)
        readonly = True
        if ev["status"] in ("NOUVEAU", "EN_COURS"):
            readonly = not store.reserve(event_id, g.user["username"])
            ev = store.event(event_id)
        elif ev["status"] in ("CONFIRME", "REJETE"):
            readonly = True
        store.audit(g.user["username"], "view", event_id)
        return render_template("alert.html", ev=ev, readonly=readonly,
                               can_plate=bool(g.user["can_view_plates"]) and vault is not None)

    @app.route("/api/alerts/<event_id>/decision", methods=["POST"])
    @login_required()
    def api_decision(event_id):
        body = request.get_json(force=True)
        if body.get("decision") not in ("confirm", "reject"):
            abort(400)
        comment = (body.get("comment") or "").strip()
        if body["decision"] == "reject" and not comment:
            return jsonify({"ok": False, "error": "Un commentaire est requis pour rejeter une alerte."}), 400
        ok = store.decide(event_id, g.user["username"], body["decision"], comment)
        return jsonify({"ok": ok, "error": None if ok else "Alerte non réservée par vous (délai dépassé ?)"})

    @app.route("/api/alerts/<event_id>/release", methods=["POST"])
    @login_required()
    def api_release(event_id):
        return jsonify({"ok": store.release(event_id, g.user["username"])})

    @app.route("/api/alerts/<event_id>/plate", methods=["POST"])
    @login_required()
    def api_plate(event_id):
        if not g.user["can_view_plates"]:
            store.audit(g.user["username"], "plate_denied", event_id)
            abort(403)
        ev = store.event(event_id)
        if not ev or not ev["plate_ct"]:
            abort(404)
        if vault is None:
            return jsonify({"ok": False, "error": "Clé de chiffrement absente (TRAFIC_PLATE_KEY)"}), 500
        reason = (request.get_json(force=True).get("reason") or "").strip()
        if not reason:
            return jsonify({"ok": False, "error": "Motif obligatoire"}), 400
        plate = vault.decrypt(ev["plate_ct"], event_id)
        store.audit(g.user["username"], "plate_reveal", event_id, reason)
        return jsonify({"ok": True, "plate": plate})

    @app.route("/evidence/<path:rel>")
    @login_required()
    def evidence(rel):
        root = Path(settings["evidence_dir"]).resolve()
        return send_from_directory(root, rel)   # send_from_directory refuse les chemins sortant du dossier

    # ------------------------------------------------------------------ historique / exports
    @app.route("/history")
    @login_required()
    def history():
        return render_template("history.html", cams=cameras())

    def _range():
        def parse(s, default):
            if not s:
                return default
            return datetime.fromisoformat(s).timestamp()
        until = parse(request.args.get("until"), time.time())
        since = parse(request.args.get("since"), until - 24 * 3600)
        return since, until

    @app.route("/api/history")
    @login_required()
    def api_history():
        since, until = _range()
        rows = store.measures(request.args.get("camera"), since, until)
        return jsonify(rows)

    @app.route("/export/<kind>.<fmt>")
    @login_required()
    def export(kind, fmt):
        since, until = _range()
        cam = request.args.get("camera") or None
        if kind == "events":
            rows = []
            for e in store.events(camera=cam, since=since, until=until, limit=100000):
                rows.append({"id": e["id"], "date": datetime.fromtimestamp(e["ts"]).isoformat(),
                             "camera": e["camera_id"], "type": e["type"], "category": e["category"],
                             "severity": e["severity"], "vehicle_class": e["vehicle_class"],
                             "speed_kmh": e["speed_kmh"], "zone": e["zone"], "status": e["status"],
                             "decided_by": e["decided_by"], "comment": e["comment"],
                             "plate_status": e["plate_status"]})        # jamais la plaque
        elif kind == "measures":
            rows = []
            for m in store.measures(cam, since, until):
                base = {"date": datetime.fromtimestamp(m["ts"]).isoformat(), "camera": m["camera_id"],
                        "valid": m.get("valid")}
                for lid, l in (m.get("lanes") or {}).items():
                    rows.append({**base, "lane": lid, **l})
                for cid, c in (m.get("lines") or {}).items():
                    rows.append({**base, "line": cid, "total": c["total"], "flow_veh_h": c["flow_veh_h"],
                                 "totals": json.dumps(c["totals"], ensure_ascii=False)})
        else:
            abort(404)
        store.audit(g.user["username"], f"export:{kind}.{fmt}", None, f"{len(rows)} lignes")
        name = f"{kind}_{datetime.now():%Y%m%d_%H%M}.{fmt}"
        if fmt == "json":
            return Response(json.dumps(rows, ensure_ascii=False, indent=1), mimetype="application/json",
                            headers={"Content-Disposition": f"attachment; filename={name}"})
        if fmt == "csv":
            buf = io.StringIO()
            keys = sorted({k for r in rows for k in r}) if rows else ["vide"]
            w = csv.DictWriter(buf, fieldnames=keys, delimiter=";")
            w.writeheader()
            w.writerows(rows)
            return Response("﻿" + buf.getvalue(), mimetype="text/csv",
                            headers={"Content-Disposition": f"attachment; filename={name}"})
        abort(404)

    # ------------------------------------------------------------------ administration
    @app.route("/admin/cameras")
    @login_required("admin")
    def admin_cameras():
        cams = cameras()
        for c in cams.values():
            if c["cfg"] is not None:
                st = CalibrationStore(c["cfg"].calibration_path)
                c["cal_versions"], c["cal_active"] = st.versions(), st.active_version()
        return render_template("cameras.html", cams=cams)

    @app.route("/admin/calibrate/<camera_id>")
    @login_required("admin")
    def calibrate(camera_id):
        c = cameras().get(camera_id)
        if not c or c["cfg"] is None:
            abort(404)
        st = CalibrationStore(c["cfg"].calibration_path)
        cur = st.load()
        return render_template("calibrate.html", cam=c, current=cur.to_dict() if cur else None,
                               versions=st.versions(), active=st.active_version(),
                               overlay=json.dumps({"lanes": [l.polygon for l in c["cfg"].lanes],
                                                   "lines": [l.points for l in c["cfg"].lines]}))

    def _snapshot_img(camera_id):
        d = Path(settings["jsonl_dir"]) / camera_id
        for name in ("frame.jpg", "snapshot.jpg"):       # image de la vidéo, sinon dernière image du flux
            img = cv2.imread(str(d / name))
            if img is not None:
                return img
        abort(409, "aucune image de la caméra : ouvrir d'abord « Tracer les zones » ou lancer une diffusion")

    @app.route("/api/calibrate/<camera_id>/compute", methods=["POST"])
    @login_required("admin")
    def api_cal_compute(camera_id):
        body = request.get_json(force=True)
        try:
            cal = GroundCalibration.compute(body["image_points"], body["world_points"], g.user["username"])
        except (CalibrationError, KeyError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        top = cal.birdseye(_snapshot_img(camera_id), px_per_m=float(body.get("px_per_m", 8)))
        _, buf = cv2.imencode(".jpg", top)
        return jsonify({"ok": True, "mean_error_m": round(cal.mean_error_m, 3), "max_error_m": round(cal.max_error_m, 3),
                        "warnings": cal.warnings, "birdseye": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})

    @app.route("/api/calibrate/<camera_id>/save", methods=["POST"])
    @login_required("admin")
    def api_cal_save(camera_id):
        c = cameras().get(camera_id)
        if not c or c["cfg"] is None:
            abort(404)
        body = request.get_json(force=True)
        try:
            cal = GroundCalibration.compute(body["image_points"], body["world_points"], g.user["username"])
        except (CalibrationError, KeyError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        v = CalibrationStore(c["cfg"].calibration_path).save(cal, reference_image=_snapshot_img(camera_id))
        store.audit(g.user["username"], "calibration_save", None, f"{camera_id} v{v} err={cal.mean_error_m:.3f}m")
        return jsonify({"ok": True, "version": v})

    @app.route("/api/calibrate/<camera_id>/activate", methods=["POST"])
    @login_required("admin")
    def api_cal_activate(camera_id):
        c = cameras().get(camera_id)
        if not c or c["cfg"] is None:
            abort(404)
        st = CalibrationStore(c["cfg"].calibration_path)
        body = request.get_json(force=True)
        try:
            v = st.rollback() if body.get("rollback") else (st.activate(int(body["version"])) or int(body["version"]))
        except CalibrationError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        store.audit(g.user["username"], "calibration_activate", None, f"{camera_id} v{v}")
        return jsonify({"ok": True, "version": v})

    @app.route("/admin/users", methods=["GET", "POST"])
    @login_required("admin")
    def admin_users():
        if request.method == "POST":
            act = request.form.get("action")
            name = request.form.get("username", "").strip()
            try:
                if act == "create":
                    pw = request.form.get("password") or ""
                    if len(pw) < 10:
                        raise ValueError("mot de passe : 10 caractères minimum")
                    store.create_user(name, pw, request.form.get("role", "operator"),
                                      bool(request.form.get("can_view_plates")))
                elif act == "update":
                    if name == g.user["username"] and request.form.get("role") != "admin":
                        raise ValueError("vous ne pouvez pas retirer votre propre rôle administrateur")
                    store.update_user(name, role=request.form.get("role"),
                                      can_view_plates=bool(request.form.get("can_view_plates")),
                                      active=bool(request.form.get("active")),
                                      password=request.form.get("password") or None)
                store.audit(g.user["username"], f"user_{act}", None, name)
                flash("Enregistré")
            except Exception as exc:
                flash(f"Erreur : {exc}")
            return redirect(url_for("admin_users"))
        return render_template("users.html", users=store.users())

    @app.route("/account", methods=["GET", "POST"])
    @login_required()
    def account():
        if request.method == "POST":
            if not store.authenticate(g.user["username"], request.form.get("old", "")):
                flash("Mot de passe actuel incorrect")
            elif len(request.form.get("new", "")) < 10:
                flash("Nouveau mot de passe : 10 caractères minimum")
            else:
                store.update_user(g.user["username"], password=request.form["new"])
                store.audit(g.user["username"], "password_change")
                flash("Mot de passe modifié")
        return render_template("account.html")

    @app.route("/admin/audit")
    @login_required("admin")
    def admin_audit():
        return render_template("audit.html", rows=store.audit_log())

    from .platform import register_platform
    register_platform(app, {"cameras": cameras, "login_required": login_required, "store": store,
                            "settings": settings, "ingester": ingester, "instance": instance})
    from .plate_proof import register_plate_proof
    register_plate_proof(app, {"login_required": login_required, "store": store, "instance": instance})

    @app.errorhandler(403)
    def _403(e):
        return render_template("error.html", code=403, msg="Accès refusé"), 403

    @app.errorhandler(404)
    def _404(e):
        return render_template("error.html", code=404, msg="Introuvable"), 404

    return app
