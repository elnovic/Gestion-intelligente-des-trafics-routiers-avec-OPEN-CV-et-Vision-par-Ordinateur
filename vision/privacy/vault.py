"""Coffre des plaques (section 8) : chiffrement AES-256-GCM + empreinte HMAC-SHA256.

* La clé maîtresse (32 octets, base64) vient de la variable d'environnement
  ``TRAFIC_PLATE_KEY`` ; elle n'est jamais écrite dans le dépôt.
* Deux sous-clés indépendantes sont dérivées par HKDF : chiffrement et empreinte.
* L'empreinte (normalisée : majuscules, sans tiret ni espace) permet de rechercher
  une plaque sans la révéler.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
from typing import Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ENV_KEY = "TRAFIC_PLATE_KEY"


class VaultKeyMissing(RuntimeError):
    pass


def generate_master_key() -> str:
    return base64.b64encode(os.urandom(32)).decode()


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class PlateVault:
    def __init__(self, master_key_b64: Optional[str] = None):
        key_b64 = master_key_b64 or os.environ.get(ENV_KEY)
        if not key_b64:
            raise VaultKeyMissing(f"variable d'environnement {ENV_KEY} absente "
                                  "(python -m vision genkey pour en créer une)")
        master = base64.b64decode(key_b64)
        if len(master) != 32:
            raise ValueError("la clé maîtresse doit faire 32 octets (256 bits)")
        self._enc = self._derive(master, b"trafic/plate-encryption")
        self._mac = self._derive(master, b"trafic/plate-fingerprint")

    @staticmethod
    def _derive(master: bytes, info: bytes) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)

    def fingerprint(self, plate: str) -> str:
        return hmac.new(self._mac, normalize_plate(plate).encode(), hashlib.sha256).hexdigest()

    def encrypt(self, plate: str, associated: str = "") -> str:
        nonce = os.urandom(12)
        ct = AESGCM(self._enc).encrypt(nonce, normalize_plate(plate).encode(), associated.encode())
        return base64.b64encode(nonce + ct).decode()

    def decrypt(self, token: str, associated: str = "") -> str:
        raw = base64.b64decode(token)
        return AESGCM(self._enc).decrypt(raw[:12], raw[12:], associated.encode()).decode()

    def protect(self, plate: str, event_id: str) -> dict:
        """Ce qui est stocké avec l'événement : jamais la plaque en clair."""
        return {"ciphertext": self.encrypt(plate, event_id), "fingerprint": self.fingerprint(plate)}
