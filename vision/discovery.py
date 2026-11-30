"""Découverte des caméras à flux vidéo sur les portails 511 (API v2 commune à NY, GA, WI, LA…)."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

PORTALS = {"ny": "https://511ny.org", "ga": "https://511ga.org",
           "wi": "https://511wi.gov", "la": "https://511la.org"}


def discover_511(region: str, api_key: str, timeout: float = 30.0) -> list[dict]:
    base = PORTALS.get(region.lower(), region).rstrip("/")
    url = f"{base}/api/v2/get/cameras?" + urllib.parse.urlencode({"key": api_key, "format": "json"})
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data = json.load(r)
    out = []
    for cam in data:
        for view in cam.get("Views") or [cam]:
            url = view.get("VideoUrl") or cam.get("VideoUrl")
            status = str(view.get("Status", cam.get("Status", "Enabled"))).lower()
            if url and status == "enabled" and not cam.get("Disabled") and not cam.get("Blocked"):
                out.append({"id": cam.get("Id") or cam.get("ID"),
                            "name": cam.get("Location") or cam.get("Name") or view.get("Description", ""),
                            "roadway": cam.get("Roadway") or cam.get("RoadwayName", ""),
                            "lat": cam.get("Latitude"), "lon": cam.get("Longitude"),
                            "video_url": url})
    return out
