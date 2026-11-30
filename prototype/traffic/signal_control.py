"""Contrôle adaptatif des feux à partir de la demande mesurée par voie.

Logique (actuated + pression) :
- chaque phase a un vert minimum (sécurité piétons) et maximum (équité) ;
- à l'ouverture d'une phase, la durée de vert visée est proportionnelle à sa part
  de la demande totale ;
- « gap-out » : si la phase en vert se vide après le vert minimum alors qu'une autre
  phase attend, on bascule tôt ;
- s'il n'y a aucune demande ailleurs, on reste au vert (repos au vert) ;
- la phase suivante est celle de plus forte pression, pondérée par le temps
  d'attente (anti-famine).
Le mode `fixed` reproduit un cycle fixe pour comparer les deux stratégies.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Phase:
    name: str
    lanes: list[str]
    min_green: float = 8.0
    max_green: float = 45.0
    fixed_green: float = 25.0
    last_end: float = 0.0


@dataclass
class SignalController:
    phases: list[Phase]
    mode: str = "adaptive"          # "adaptive" | "fixed"
    yellow: float = 3.0
    all_red: float = 2.0
    gap_threshold: float = 0.5      # demande sous laquelle une voie est « vide »
    wait_weight: float = 0.05       # bonus de pression par seconde d'attente
    current: int = 0
    state: str = "green"            # green | yellow | all_red
    state_start: float = 0.0
    planned_green: float = 0.0
    log: list = field(default_factory=list)
    _next: int | None = None

    def __post_init__(self):
        self.planned_green = self.phases[0].fixed_green if self.mode == "fixed" \
            else self.phases[0].min_green

    def phase_demand(self, i: int, demands: dict[str, float]) -> float:
        return sum(demands.get(l, 0.0) for l in self.phases[i].lanes)

    def _pressure(self, i: int, demands, t) -> float:
        d = self.phase_demand(i, demands)
        if d < self.gap_threshold:
            return 0.0
        return d + self.wait_weight * (t - self.phases[i].last_end)

    def _plan(self, i: int, demands) -> float:
        ph = self.phases[i]
        if self.mode == "fixed":
            return ph.fixed_green
        total = sum(self.phase_demand(k, demands) for k in range(len(self.phases)))
        share = self.phase_demand(i, demands) / total if total > 0 else 0.0
        return ph.min_green + (ph.max_green - ph.min_green) * share

    def update(self, t: float, demands: dict[str, float]) -> dict:
        el = t - self.state_start
        ph = self.phases[self.current]

        if self.state == "green":
            if self.mode == "fixed":
                switch = el >= self.planned_green
                nxt = (self.current + 1) % len(self.phases)
                reason = "cycle fixe"
            else:
                others = [k for k in range(len(self.phases)) if k != self.current]
                press = {k: self._pressure(k, demands, t) for k in others}
                waiting = any(p > 0 for p in press.values())
                own = self.phase_demand(self.current, demands)
                nxt = max(press, key=press.get) if others else self.current
                switch, reason = False, ""
                if waiting and el >= ph.min_green:
                    if own < self.gap_threshold:
                        switch, reason = True, "gap-out (voie vide)"
                    elif el >= ph.max_green:
                        switch, reason = True, "vert max atteint"
                    elif el >= self.planned_green:
                        switch, reason = True, "durée planifiée écoulée"
            if switch and nxt != self.current:
                self._next = nxt
                self.state, self.state_start = "yellow", t
                self.log.append({"t": round(t, 2), "from": ph.name,
                                 "to": self.phases[nxt].name, "green_s": round(el, 1),
                                 "reason": reason})

        elif self.state == "yellow" and el >= self.yellow:
            self.state, self.state_start = "all_red", t
            ph.last_end = t

        elif self.state == "all_red" and el >= self.all_red:
            self.current = self._next
            self.state, self.state_start = "green", t
            self.planned_green = self._plan(self.current, demands)

        return self.status(t)

    def lights(self) -> dict[str, str]:
        out = {}
        for i, ph in enumerate(self.phases):
            for lane in ph.lanes:
                if i == self.current and self.state in ("green", "yellow"):
                    out[lane] = self.state
                else:
                    out[lane] = "red"
        return out

    def status(self, t: float) -> dict:
        return {"phase": self.phases[self.current].name, "state": self.state,
                "elapsed": round(t - self.state_start, 1),
                "planned_green": round(self.planned_green, 1), "lights": self.lights()}


def build_controller(cfg: dict) -> SignalController:
    phases = [Phase(**p) for p in cfg["phases"]]
    params = {k: v for k, v in cfg.items() if k != "phases"}
    return SignalController(phases=phases, **params)
