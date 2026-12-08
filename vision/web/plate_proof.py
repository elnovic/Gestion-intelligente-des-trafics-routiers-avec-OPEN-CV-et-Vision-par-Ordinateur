"""Preuve de lecture de plaques sur deux photos fournies par l'équipe.

Principe (honnêteté) :
* les photos sont celles de l'équipe, déposées par un administrateur ; rien n'est généré ;
* la vraie plaque est saisie par la personne qui connaît la photo : le système la lit seul,
  puis on compare. Un échec est affiché comme un échec ;
* c'est une démonstration sur deux images, pas une mesure de performance ;
* texte lu et texte attendu sont chiffrés (coffre) ; la photo affichée aux comptes sans droit
  « plaques » a la plaque pixellisée ; chaque affichage du texte est tracé dans l'audit.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from flask import abort, flash, g, jsonify, redirect, render_template, request, send_file, url_for

from ..config import PlatesCfg
from ..measures.passages import pixelate
from ..plates.reader import PlateReader

SLOTS = ("1", "2")
MAX_BYTES = 15 * 1024 * 1024
MAX_SIDE = 2400
STATUS_FR = {
    "read": "Plaque lue",
    "unreadable": "Lecture trop incertaine : aucun texte retenu",
    "no_plate": "Aucune plaque détectée",
    "too_small": "Image trop petite",
    "disabled": "Lecture indisponible",
    "error": "Erreur de lecture",
}

HINTS = {
    "unreadable": "Le système a trouvé une plaque mais refuse de donner un texte dont il n'est pas sûr. Causes fréquentes : "
                  "photo floue ou de biais, plaque trop petite (viser au moins 150 px de large), reflet, ou format de plaque "
                  "non pris en charge (le modèle lit les caractères latins ; pas les kanji, par exemple). Refaire la photo de face, nette.",
    "no_plate": "Aucune plaque trouvée. Cadrer le véhicule avec la plaque entière, bien éclairée, de face ou de trois quarts.",
    "too_small": "L'image est trop petite pour lire une plaque. Rapprocher l'appareil ou utiliser une photo plus grande.",
    "error": "La lecture a échoué. Relancer ; si cela persiste, déposer une autre photo.",
}


class PlateProof:
    def __init__(self, directory: Path, vault, reader_factory: Optional[Callable[[], PlateReader]] = None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vault = vault
        self._factory = reader_factory or (lambda: PlateReader(PlatesCfg(), vault))
        self._reader: Optional[PlateReader] = None
        self._lock = threading.Lock()
        self._db = self.dir / "proofs.json"

    # -- état sur disque
    def load(self) -> dict:
        try:
            return json.loads(self._db.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, data: dict) -> None:
        tmp = self._db.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._db)

    def path(self, slot: str, kind: str = "orig") -> Path:
        return self.dir / f"slot{slot}_{kind}.jpg"

    def reader(self) -> PlateReader:
        if self._reader is None or not self._reader.available:
            self._reader = self._factory()
        return self._reader

    # -- lecture
    def run(self, slot: str, user: str) -> dict:
        """Lit la photo du créneau et enregistre le résultat tel quel (succès comme échec)."""
        img = cv2.imread(str(self.path(slot)))
        if img is None:
            raise FileNotFoundError(slot)
        with self._lock:
            data = self.load()
            entry = data.get(slot, {})
            rd = self.reader()
            t0 = time.time()
            res, boxes = rd.read_crop(img, f"proof-{slot}")
            res = dict(res)
            res["seconds"] = round(time.time() - t0, 2)
            # comparaison avec la plaque saisie : par empreinte, sans déchiffrer
            match = None
            if res.get("status") == "read" and entry.get("expected_fp") and res.get("fingerprint"):
                match = res["fingerprint"] == entry["expected_fp"]
            # photos dérivées : encadrée (plaque visible) et floutée (plaque pixellisée)
            open_img, blur_img = img.copy(), img.copy()
            for b in boxes:
                cv2.rectangle(open_img, (b[0], b[1]), (b[2], b[3]), (0, 201, 167), max(2, img.shape[1] // 400))
                pixelate(blur_img, b, block=8)
            cv2.imwrite(str(self.path(slot, "open")), open_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(self.path(slot, "blur")), blur_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            entry.update({"result": {k: v for k, v in res.items() if k != "vehicle_width_px"} | (
                              {"image_width_px": int(img.shape[1])}),
                          "boxes": boxes, "match": match, "ran_at": time.time(), "ran_by": user,
                          "ocr_model": getattr(rd, "ocr_model", None) if rd.available else None})
            data[slot] = entry
            self._save(data)
            return entry

    def store_photo(self, slot: str, raw: bytes, note: str, expected: str, user: str) -> None:
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError("Ce fichier n'est pas une image lisible (formats : JPG, PNG, WebP).")
        h, w = arr.shape[:2]
        if max(h, w) > MAX_SIDE:
            k = MAX_SIDE / max(h, w)
            arr = cv2.resize(arr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self.path(slot)), arr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        for kind in ("open", "blur"):
            self.path(slot, kind).unlink(missing_ok=True)
        entry = {"note": note.strip()[:200], "uploaded_at": time.time(), "uploaded_by": user,
                 "width": int(arr.shape[1]), "height": int(arr.shape[0])}
        if expected.strip() and self.vault is not None:
            entry["expected_ct"] = self.vault.encrypt(expected, f"proof-{slot}-expected")
            entry["expected_fp"] = self.vault.fingerprint(expected)
        with self._lock:
            data = self.load()
            data[slot] = entry
            self._save(data)

    def remove(self, slot: str) -> None:
        with self._lock:
            data = self.load()
            data.pop(slot, None)
            self._save(data)
        for kind in ("orig", "open", "blur"):
            self.path(slot, kind).unlink(missing_ok=True)


def register_plate_proof(app, ctx: dict) -> PlateProof:
    login_required = ctx["login_required"]
    store = ctx["store"]
    vault = app.extensions["trafic"].get("vault")
    proof = PlateProof(ctx["instance"] / "plate_proofs", vault, ctx.get("plate_reader_factory"))
    app.extensions["trafic"]["plate_proof"] = proof

    def _passage_stats() -> dict:
        rows = store.passages(limit=100000)
        counts: dict = {}
        for p in rows:
            counts[p["plate_status"] or "pending"] = counts.get(p["plate_status"] or "pending", 0) + 1
        return {"total": len(rows), "counts": counts}

    def _slot_view(slot: str, data: dict) -> dict:
        e = data.get(slot)
        if not e or not proof.path(slot).exists():
            return {"slot": slot, "empty": True}
        r = e.get("result")
        return {"slot": slot, "empty": False, "note": e.get("note", ""), "uploaded_at": e.get("uploaded_at"),
                "width": e.get("width"), "height": e.get("height"), "has_expected": bool(e.get("expected_fp")),
                "ran": bool(r), "status": (r or {}).get("status"), "confidence": (r or {}).get("confidence"),
                "reason": (r or {}).get("reason"), "seconds": (r or {}).get("seconds"),
                "match": e.get("match"), "n_boxes": len(e.get("boxes") or []), "ocr_model": e.get("ocr_model"),
                "v": int(e.get("ran_at") or e.get("uploaded_at") or 0)}

    @app.route("/plaques")
    @login_required()
    def plates_proof():
        data = proof.load()
        return render_template("plates.html", slots=[_slot_view(s, data) for s in SLOTS],
                               status_fr=STATUS_FR, hints=HINTS, stats=_passage_stats(),
                               can_text=bool(g.user["can_view_plates"]) and vault is not None,
                               vault_ok=vault is not None, can_edit=g.user["role"] == "admin")

    @app.route("/plaques/photo/<slot>")
    @login_required()
    def plates_photo(slot):
        if slot not in SLOTS:
            abort(404)
        # compte sans droit « plaques » : photo avec plaque pixellisée, jamais l'originale
        if g.user["can_view_plates"] and vault is not None:
            order = ("open", "orig")
        else:
            order = ("blur",)
        for kind in order:
            p = proof.path(slot, kind)
            if p.exists():
                resp = send_file(p)
                resp.headers["Cache-Control"] = "private, max-age=60"
                return resp
        abort(404)

    @app.route("/api/plates/proof/<slot>", methods=["POST"])
    @login_required("admin")
    def plates_proof_upload(slot):
        if slot not in SLOTS:
            abort(404)
        f = request.files.get("photo")
        if not f or not f.filename:
            return jsonify({"ok": False, "error": "Choisir une photo."}), 400
        raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return jsonify({"ok": False, "error": "Photo trop lourde (15 Mo maximum)."}), 400
        expected = request.form.get("expected", "")
        if expected.strip() and vault is None:
            return jsonify({"ok": False, "error": "La clé de chiffrement des plaques (TRAFIC_PLATE_KEY) "
                                                    "n'est pas définie : la plaque saisie ne peut pas être protégée."}), 400
        try:
            proof.store_photo(slot, raw, request.form.get("note", ""), expected, g.user["username"])
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        store.audit(g.user["username"], "plate_proof_upload", None, f"photo {slot}")
        try:
            entry = proof.run(slot, g.user["username"])
        except Exception as exc:    # la photo reste enregistrée ; l'échec est dit tel quel
            return jsonify({"ok": True, "warning": f"Photo enregistrée, lecture en échec : {exc}"})
        return jsonify({"ok": True, "status": entry["result"].get("status")})

    @app.route("/api/plates/proof/<slot>/rerun", methods=["POST"])
    @login_required("admin")
    def plates_proof_rerun(slot):
        if slot not in SLOTS or not proof.path(slot).exists():
            abort(404)
        try:
            entry = proof.run(slot, g.user["username"])
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500
        return jsonify({"ok": True, "status": entry["result"].get("status")})

    @app.route("/api/plates/proof/<slot>/expected", methods=["POST"])
    @login_required("admin")
    def plates_proof_expected(slot):
        """Saisir la vraie plaque après coup, puis comparer sans relire la photo."""
        if slot not in SLOTS or not proof.path(slot).exists():
            abort(404)
        text = (request.get_json(silent=True) or {}).get("expected", "").strip()
        if not text or vault is None:
            return jsonify({"ok": False, "error": "Saisir la plaque telle qu'elle est écrite."}), 400
        with proof._lock:
            data = proof.load()
            e = data.get(slot) or {}
            e["expected_ct"] = vault.encrypt(text, f"proof-{slot}-expected")
            e["expected_fp"] = vault.fingerprint(text)
            r = e.get("result") or {}
            e["match"] = (r.get("fingerprint") == e["expected_fp"]) if r.get("status") == "read" and r.get("fingerprint") else None
            data[slot] = e
            proof._save(data)
        store.audit(g.user["username"], "plate_proof_expected", None, f"photo {slot}")
        return jsonify({"ok": True, "match": e["match"]})

    @app.route("/api/plates/proof/<slot>/delete", methods=["POST"])
    @login_required("admin")
    def plates_proof_delete(slot):
        if slot not in SLOTS:
            abort(404)
        proof.remove(slot)
        store.audit(g.user["username"], "plate_proof_delete", None, f"photo {slot}")
        return jsonify({"ok": True})

    @app.route("/api/plates/proof/<slot>/text", methods=["POST"])
    @login_required()
    def plates_proof_text(slot):
        """Texte lu et texte attendu, à la demande, comptes autorisés uniquement, tracé."""
        if slot not in SLOTS:
            abort(404)
        if not g.user["can_view_plates"] or vault is None:
            store.audit(g.user["username"], "plate_denied", None, f"preuve {slot}")
            return jsonify({"ok": False, "error": "non autorisé"}), 403
        e = proof.load().get(slot) or {}
        r = e.get("result") or {}
        try:
            read = vault.decrypt(r["ciphertext"], f"proof-{slot}") if r.get("ciphertext") else None
            expected = vault.decrypt(e["expected_ct"], f"proof-{slot}-expected") if e.get("expected_ct") else None
        except Exception:
            return jsonify({"ok": False, "error": "déchiffrement impossible (clé différente ?)"}), 409
        store.audit(g.user["username"], "plate_view", None, f"preuve {slot}")
        return jsonify({"ok": True, "read": read, "expected": expected})

    return proof
