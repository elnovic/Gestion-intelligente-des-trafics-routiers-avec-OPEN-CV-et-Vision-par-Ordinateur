"""Règles sur les trajectoires : infractions et incidents.

Infractions : excès de vitesse, contresens, arrêt interdit, feu rouge.
Incidents   : véhicule arrêté (là où un arrêt est anormal), congestion.
Chaque règle exige une durée minimale pour éviter les alertes sur un seul instant bruité,
et ne se déclenche qu'une fois par véhicule et par type.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .analytics import LineCounter, ZoneMonitor
from .config import RulesConfig
from .events import Event
from .tracks import Track
from .traffic_light import TrafficLightReader


class RuleEngine:
    def __init__(self, camera_id: str, cfg: RulesConfig, zones: list[ZoneMonitor],
                 lines: list[LineCounter], lights: dict[str, TrafficLightReader],
                 wrong_way_min_px: float = 60.0):
        self.cam, self.cfg = camera_id, cfg
        self.zones, self.lines, self.lights = zones, lines, lights
        self.wrong_way_min_px = wrong_way_min_px
        self.since: dict[tuple[int, str], float] = {}       # (piste, règle) -> début de la condition
        self.emitted: set[tuple[int, str]] = set()
        self.congested_since: dict[str, float] = {}
        self.congestion_open: set[str] = set()

    # ------------------------------------------------------------------ utilitaires
    def _hold(self, key, cond: bool, t: float, duration: float) -> bool:
        """Vrai quand `cond` est vraie sans interruption depuis `duration` secondes."""
        if not cond:
            self.since.pop(key, None)
            return False
        start = self.since.setdefault(key, t)
        return t - start >= duration

    def _emit(self, out, tr: Track, typ: str, t: float, zone=None, severity="moyenne", **details):
        key = (tr.id, typ)
        if key in self.emitted:
            return
        self.emitted.add(key)
        out.append(Event(typ, self.cam, t, track_id=tr.id, vehicle_class=tr.cls, zone=zone,
                         speed_kmh=None if tr.speed_kmh is None else round(tr.speed_kmh, 1),
                         severity=severity, details=details))

    # ------------------------------------------------------------------ évaluation
    def evaluate(self, tracks: list[Track], crossings: list[tuple[LineCounter, Track, str]],
                 t: float) -> list[Event]:
        out: list[Event] = []
        c = self.cfg
        zone_of = defaultdict(list)
        for z in self.zones:
            for tr in z.inside:
                zone_of[tr.id].append(z)

        for tr in tracks:
            for z in zone_of[tr.id]:
                zc = z.cfg
                stopped = tr.speed_kmh is not None and tr.speed_kmh < c.stopped_speed_kmh
                # excès de vitesse
                if zc.speed_limit_kmh is not None and tr.speed_kmh is not None:
                    limit = zc.speed_limit_kmh + c.speeding_tolerance_kmh
                    if self._hold((tr.id, "v:" + z.name), tr.speed_kmh > limit, t, c.speeding_min_duration_s):
                        excess = tr.speed_kmh - zc.speed_limit_kmh
                        self._emit(out, tr, "exces_vitesse", t, z.name,
                                   "haute" if excess >= 30 else "moyenne",
                                   limite_kmh=zc.speed_limit_kmh, depassement_kmh=round(excess, 1))
                # arrêt interdit
                if zc.kind == "no_stopping" and self._hold((tr.id, "ai:" + z.name), stopped, t, c.no_stopping_s):
                    self._emit(out, tr, "arret_interdit", t, z.name, "faible", duree_s=c.no_stopping_s)
                # véhicule arrêté là où ce n'est pas normal (autoroute, voie rapide)
                if zc.stop_is_incident and self._hold((tr.id, "va:" + z.name), stopped, t, c.stopped_incident_s):
                    others = [o.speed_kmh for o in z.inside if o.id != tr.id and o.speed_kmh is not None]
                    isolated = bool(others) and float(np.median(others)) > 20
                    self._emit(out, tr, "vehicule_arrete", t, z.name, "haute" if isolated else "moyenne",
                               duree_s=c.stopped_incident_s, trafic_autour_fluide=isolated)
                # contresens
                if zc.flow is not None:
                    self._wrong_way(out, tr, z, t)

        # feu rouge : franchissement d'une ligne d'arrêt pendant le rouge
        for line, tr, _ in crossings:
            name = line.cfg.stop_line_for_light
            if name and name in self.lights and self.lights[name].red_for(t) >= 0.5:
                self._emit(out, tr, "feu_rouge", t, line.name, "haute",
                           rouge_depuis_s=round(self.lights[name].red_for(t), 1))

        # congestion par voie
        for z in self.zones:
            cond = (z.mean_speed is not None and z.mean_speed < c.congestion_speed_kmh
                    and z.occupancy > c.congestion_occupancy)
            if self._hold(("zone", "cg:" + z.name), cond, t, c.congestion_min_s):
                if z.name not in self.congestion_open:
                    self.congestion_open.add(z.name)
                    out.append(Event("congestion", self.cam, t, zone=z.name, severity="moyenne",
                                     details={"occupation": round(z.occupancy, 2),
                                              "vitesse_moyenne_kmh": round(z.mean_speed, 1)}))
            elif not cond:
                self.congestion_open.discard(z.name)

        alive = {tr.id for tr in tracks}
        self.since = {k: v for k, v in self.since.items() if k[0] == "zone" or k[0] in alive}
        return out

    def _wrong_way(self, out, tr: Track, z: ZoneMonitor, t: float, window_s: float = 3.0) -> None:
        """Contresens jugé uniquement sur les positions DANS la voie, sur au moins 0,8 s.

        Robuste aux changements d'identifiant du suivi : un véhicule qui ne fait que frôler
        la voie, ou une piste qui saute d'un véhicule à un autre, ne suffit pas.
        """
        recent = [e for e in tr.hist if t - e[0] <= window_s]
        inside = [e for e in recent if z.poly.contains(e[1], e[2])]
        if len(inside) < 4 or inside[-1][0] - inside[0][0] < 0.8 or len(inside) < 0.8 * len(recent):
            return
        (ax, ay), (bx, by) = z.cfg.flow
        e = np.array([bx - ax, by - ay], float)
        e /= np.linalg.norm(e) + 1e-9
        a, b = np.array(inside[0]), np.array(inside[-1])
        d_img = b[1:3] - a[1:3]
        if np.linalg.norm(d_img) < 1e-6 or float(d_img @ e) / float(np.linalg.norm(d_img)) >= -0.5:
            return
        if not np.isnan(b[3]) and not np.isnan(a[3]):
            dist = float(np.linalg.norm(b[3:5] - a[3:5]))
            ok = dist >= self.cfg.wrong_way_min_m
        else:
            dist = float(np.linalg.norm(d_img))
            ok = dist >= self.wrong_way_min_px
        if ok:
            self._emit(out, tr, "contresens", t, z.name, "haute", distance=round(dist, 1))
