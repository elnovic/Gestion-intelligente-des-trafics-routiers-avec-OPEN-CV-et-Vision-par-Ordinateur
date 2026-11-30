"""Moteur de règles (section 7 du dossier de conception, tableau 12).

Chaque règle combine une condition géométrique (voie, zone, ligne, sens) et une
condition temporelle (durée minimale) ; elle ne se déclenche qu'une fois par véhicule
et par type. Les incidents de niveau caméra (congestion, caméra déplacée, source
dégradée) ne produisent qu'un événement par épisode.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from ..config import RulesCfg, ZoneCfg
from ..geometry.shapes import Polygon, crossing_direction
from ..measures.lanes import LaneGeometry
from ..measures.zone_monitor import ZoneMonitor
from ..scene.traffic_light import TrafficLightReader
from ..tracking.track_store import Track
from ..types import Event, EventType, INFRACTIONS


def _category(et: EventType) -> str:
    return "infraction" if et in INFRACTIONS else "incident"


class RuleEngine:
    def __init__(self, camera_id: str, cfg: RulesCfg, lanes: List[LaneGeometry],
                 zone_monitors: Dict[str, ZoneMonitor], no_stopping: List[ZoneCfg],
                 lights: List[TrafficLightReader]):
        self.camera_id = camera_id
        self.cfg = cfg
        self.lanes = lanes
        self.zm = zone_monitors
        self.no_stop = [(z.id, Polygon(z.polygon)) for z in no_stopping]
        self.lights = lights
        self.calibrated = False
        self.suspended = False
        self.suspend_reason = ""
        self._cong: Dict[str, dict] = {l.id: {"since": None, "active": False, "clear_since": None}
                                       for l in lanes}
        self._light_lanes = {r.cfg.id: [l for l in lanes if l.id in r.cfg.lanes] for r in lights}

    # ----------------------------------------------------------------- outils
    def _event(self, et: EventType, t: float, severity: str, tr: Optional[Track] = None,
               zone: Optional[str] = None, **details) -> Event:
        ev = Event(self.camera_id, et.value, _category(et), severity, t, zone=zone, details=details)
        if tr is not None:
            ev.track_id, ev.vehicle_class = tr.id, tr.cls
            ev.speed_kmh, ev.box = tr.speed_kmh, tr.last.box
        return ev

    def lane_of(self, tr: Track) -> Optional[LaneGeometry]:
        for lane in self.lanes:
            if lane.poly.contains(tr.last.img):
                return lane
        return None

    def incident(self, et: EventType, t: float, severity: str = "medium", **details) -> Event:
        return self._event(et, t, severity, **details)

    def suspend(self, reason: str) -> None:
        self.suspended, self.suspend_reason = True, reason

    def resume(self) -> None:
        self.suspended, self.suspend_reason = False, ""

    # ---------------------------------------------------------------- règles
    def evaluate(self, tracks: List[Track], t: float) -> List[Event]:
        if self.suspended:
            return []
        events: List[Event] = []
        for tr in tracks:
            lane = self.lane_of(tr)
            for rule in (self._speeding, self._wrong_way, self._stopped_vehicle):
                ev = rule(tr, lane, t)
                if ev:
                    events.append(ev)
            for ev in (self._no_stopping(tr, t), self._red_light(tr, lane, t)):
                if ev:
                    events.append(ev)
        events.extend(self._congestion(t))
        return events

    def _fire(self, tr: Track, et: EventType) -> bool:
        if et in tr.fired:
            return False
        tr.fired.add(et)
        return True

    def _speeding(self, tr: Track, lane: Optional[LaneGeometry], t: float) -> Optional[Event]:
        c = self.cfg.speeding
        if not c.enabled or lane is None or tr.speed_kmh is None or len(tr.speed_estimates) < 3:
            return None
        limit = lane.cfg.speed_limit_kmh
        if tr.speed_kmh > limit + c.tolerance_kmh:
            since = tr.rule_state.setdefault("speed_since", t)
            peak = max(tr.rule_state.get("speed_peak", 0.0), tr.speed_kmh)
            tr.rule_state["speed_peak"] = peak
            if t - since >= c.min_duration_s and self._fire(tr, EventType.SPEEDING):
                excess = tr.speed_kmh - limit
                return self._event(EventType.SPEEDING, t, "high" if excess >= 20 else "medium", tr,
                                   zone=lane.id, limit_kmh=limit, excess_kmh=round(excess, 1),
                                   peak_kmh=round(peak, 1))
        else:
            tr.rule_state.pop("speed_since", None)
        return None

    def _wrong_way(self, tr: Track, lane: Optional[LaneGeometry], t: float) -> Optional[Event]:
        """Contresens jugé sur la TENDANCE de la trajectoire dans la voie, pas sur un saut isolé.

        Conditions (toutes requises) : pente de la régression position/temps opposée au sens
        normal ; recul net (premier -> dernier point) >= seuil ; au moins 60 % des déplacements
        élémentaires à rebours ; durée >= min_duration_s. Sans calibration, le seuil en pixels
        est au moins 1,5 fois la hauteur de la boîte (il suit la perspective).
        """
        c = self.cfg.wrong_way
        if not c.enabled or lane is None:
            return None
        hist = tr.rule_state.get("ww")
        if tr.rule_state.get("ww_lane") != lane.id or hist is None:
            hist = tr.rule_state["ww"] = deque(maxlen=300)
            tr.rule_state["ww_lane"] = lane.id
        metric = tr.last.ground is not None and lane.flow_ground is not None
        if metric:
            proj, dmin = float(np.dot(tr.last.ground, lane.flow_ground)), c.min_distance_m
        else:
            proj = float(np.dot(tr.last.img, lane.flow_img))
            x1, y1, x2, y2 = tr.last.box
            dmin = max(c.min_distance_px, 1.5 * (y2 - y1))
        hist.append((t, proj))
        if len(hist) < 4 or hist[-1][0] - hist[0][0] < c.min_duration_s:
            return None
        ts = np.array([h[0] for h in hist])
        ps = np.array([h[1] for h in hist])
        tc = ts - ts.mean()
        slope = float((tc * (ps - ps.mean())).sum() / max((tc * tc).sum(), 1e-9))
        back = float(ps[0] - ps[-1])
        steps = np.diff(ps)
        frac_back = float((steps < 0).mean()) if len(steps) else 0.0
        if slope < 0 and back >= dmin and frac_back >= 0.6 and self._fire(tr, EventType.WRONG_WAY):
            return self._event(EventType.WRONG_WAY, t, "high", tr, zone=lane.id, distance=round(back, 1),
                               unit="m" if metric else "px", share_backward=round(frac_back, 2))
        return None

    def _no_stopping(self, tr: Track, t: float) -> Optional[Event]:
        c = self.cfg.no_stopping
        if not c.enabled or not self.no_stop:
            return None
        zone = next((zid for zid, poly in self.no_stop if poly.contains(tr.last.img)), None)
        if zone and tr.is_stationary(c.max_speed_kmh, c.max_speed_px_s) and len(tr.points) > 3:
            since = tr.rule_state.setdefault("ns_since", t)
            if t - since >= c.min_duration_s and self._fire(tr, EventType.NO_STOPPING):
                return self._event(EventType.NO_STOPPING, t, "low", tr, zone=zone,
                                   duration_s=round(t - since, 1))
        else:
            tr.rule_state.pop("ns_since", None)
        return None

    def _red_light(self, tr: Track, lane: Optional[LaneGeometry], t: float) -> Optional[Event]:
        c = self.cfg.red_light
        if not c.enabled or tr.prev is None:
            return None
        for reader in self.lights:
            a, b = reader.cfg.stop_line
            d = crossing_direction(a, b, tr.prev.img, tr.last.img)
            if d is None:
                continue
            lanes = self._light_lanes.get(reader.cfg.id) or []
            if lanes:
                move = np.subtract(tr.last.img, tr.prev.img)
                if not any(np.dot(move, l.flow_img) > 0 for l in lanes):
                    continue        # franchissement dans l'autre sens : pas concerné
            red = reader.red_for(t)
            if red >= c.min_red_s and self._fire(tr, EventType.RED_LIGHT):
                return self._event(EventType.RED_LIGHT, t, "high", tr, zone=reader.cfg.id,
                                   red_for_s=round(red, 1))
        return None

    def _lane_held_by_red(self, lane: LaneGeometry) -> bool:
        for reader in self.lights:
            if lane.id in reader.cfg.lanes and reader.color in ("red", "yellow"):
                return True
        return False

    def _stopped_vehicle(self, tr: Track, lane: Optional[LaneGeometry], t: float) -> Optional[Event]:
        c = self.cfg.stopped_vehicle
        if not c.enabled or lane is None or not lane.cfg.stop_anomalous:
            tr.rule_state.pop("sv_since", None)
            return None
        held = self._lane_held_by_red(lane) or self._cong[lane.id]["active"]
        if not held and tr.is_stationary(c.max_speed_kmh, c.max_speed_px_s) and len(tr.points) > 3:
            since = tr.rule_state.setdefault("sv_since", t)
            if t - since >= c.min_duration_s and self._fire(tr, EventType.STOPPED_VEHICLE):
                others = [o.speed_kmh for l in self.lanes for o in self.zm[l.id].vehicles
                          if o.id != tr.id and o.speed_kmh is not None]
                fluid = bool(others) and float(np.median(others)) >= c.fluid_speed_kmh
                return self._event(EventType.STOPPED_VEHICLE, t, "high" if fluid else "medium", tr,
                                   zone=lane.id, duration_s=round(t - since, 1),
                                   surrounding_traffic="fluide" if fluid else "lent ou inconnu")
        else:
            tr.rule_state.pop("sv_since", None)
        return None

    def _congestion(self, t: float) -> List[Event]:
        c = self.cfg.congestion
        out: List[Event] = []
        if not c.enabled:
            return out
        for lane in self.lanes:
            zm, st = self.zm[lane.id], self._cong[lane.id]
            slow = zm.mean_speed_kmh is None or zm.mean_speed_kmh < c.max_speed_kmh
            busy = zm.occupancy > c.min_occupancy
            if busy and slow and zm.vehicles:
                st["clear_since"] = None
                if st["since"] is None:
                    st["since"] = t
                if not st["active"] and t - st["since"] >= c.min_duration_s:
                    st["active"] = True
                    out.append(self._event(EventType.CONGESTION, t, "medium", zone=lane.id,
                                           occupancy=round(zm.occupancy, 2),
                                           mean_speed_kmh=None if zm.mean_speed_kmh is None
                                           else round(zm.mean_speed_kmh, 1),
                                           duration_s=round(t - st["since"], 1)))
            else:
                st["since"] = None
                if st["active"]:      # fin d'épisode après 10 s de trafic dégagé
                    st["clear_since"] = st["clear_since"] or t
                    if t - st["clear_since"] >= 10.0:
                        st["active"], st["clear_since"] = False, None
        return out
