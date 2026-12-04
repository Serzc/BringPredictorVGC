"""Supervisor por reglas de la capa de sistema (Etapa 3, Research/ETAPA3_PLAN.md §3.3).

Envuelve al agente RL: calcula su decision, la compara con referencias baratas y levanta
banderas. Con >= n_sustituir banderas reemplaza el bring por el de Tipos (respaldo).

| Bandera | Regla                                                                    |
|---------|--------------------------------------------------------------------------|
| S1      | margen p(top1) - p(top2) de la distribucion del agente < margen_min      |
| S2      | algun token <UNK> (especie, objeto, habilidad, movimiento) en los equipos|
| S3      | el par lider del agente no comparte ningun Pokemon con BC ni con Tipos   |
| S4      | puntaje de tipos del bring elegido < mejor puntaje de tipos - tipos_gap  |
| S5      | E[v-hat] del bring elegido < max E[v-hat] - vhat_gap (solo si hay v-hat) |

Los umbrales salen de src/config/etapa3.yaml y se fijan SOLO con val (oraculo de val).
Solo las banderas de umbrales['activas'] cuentan para la accion; las demas se calculan y se
registran en 'informativas' (en val, S1 y S5 no siguieron al regret: ver etapa3.yaml).
"""
from __future__ import annotations

import numpy as np

from baselines.tipos import TiposBring
from utils.brings import BRINGS

CATS_MON = ("species", "item", "ability")


def tokens_unk(cod, team: list[dict]) -> list[str]:
    """Tokens del equipo que no estan en el vocabulario de train."""
    v, out = cod.vocab, []
    for m in team:
        out += [f"{c}:{m[c]}" for c in CATS_MON if m.get(c) and v.idx(c, m[c]) == 1]
        out += [f"move:{mv}" for mv in m["moves"] if mv and v.idx("move", mv) == 1]
    return out


def puntaje_tipos(mon_scores: np.ndarray) -> np.ndarray:
    """(90,) suma del puntaje de tipos de los 4 Pokemon que lleva cada bring."""
    return np.array([mon_scores[list(L + R)].sum() for L, R in BRINGS])


class Supervisor:
    def __init__(self, agente, bc, cod, umbrales: dict, planner=None):
        self.agente, self.bc, self.cod, self.u = agente, bc, cod, umbrales
        self.tipos, self.planner = TiposBring(), planner

    def decidir(self, team_self: list[dict], team_opp: list[dict]) -> dict:
        """Decision del agente + banderas + accion. Todo lo que se registra sale de aqui."""
        phi = self.agente.estado(team_self, team_opp)
        p = self.agente.probs_desde_estado(phi)                  # distribucion completa (90,)
        elegido = int(np.argmax(self.agente.probs(team_self, team_opp)))   # el que juega (greedy autorregresivo)
        q = self.bc.probs_desde_estado(self.bc.estado(team_self, team_opp))
        b_bc = int(np.argmax(self.bc.probs(team_self, team_opp)))
        b_tipos = int(np.argmax(self.tipos.probs(team_self, team_opp)))
        orden = np.argsort(-p)
        margen = float(p[orden[0]] - p[orden[1]])
        unk = tokens_unk(self.cod, team_self) + tokens_unk(self.cod, team_opp)
        lideres = set(BRINGS[elegido][0])
        pt = puntaje_tipos(self.tipos.mon_scores(team_self, team_opp))
        gap_tipos = float(pt.max() - pt[elegido])

        banderas = []
        if margen < self.u["margen_min"]:
            banderas.append("S1_confianza_baja")
        if unk:
            banderas.append("S2_fuera_de_distribucion")
        if not lideres & set(BRINGS[b_bc][0]) and not lideres & set(BRINGS[b_tipos][0]):
            banderas.append("S3_desacuerdo")
        if gap_tipos > self.u["tipos_gap"]:
            banderas.append("S4_regla_tipos")
        gap_vhat = None
        if self.planner is not None:
            ev = self.planner.expected(team_self, team_opp)
            gap_vhat = float(ev.max() - ev[elegido])
            if gap_vhat > self.u["vhat_gap"]:
                banderas.append("S5_vhat_bajo")

        activas = [b for b in banderas if b.split("_")[0] in self.u["activas"]]
        informativas = [b for b in banderas if b not in activas]
        banderas = activas
        if len(banderas) >= self.u["n_sustituir"]:
            accion, final = "sustituir", b_tipos
        else:
            accion, final = ("alertar" if banderas else "aceptar"), elegido
        return {
            "bring_agente": elegido, "bring_final": final, "accion": accion, "banderas": banderas,
            "informativas": informativas,
            "top5": [[int(k), round(float(p[k]), 4)] for k in orden[:5]],
            "margen": round(margen, 4),
            "entropia": round(float(-(p * np.log(p + 1e-12)).sum()), 4),
            "kl_bc": round(float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum()), 4),
            "bring_bc": b_bc, "bring_tipos": b_tipos, "gap_tipos": round(gap_tipos, 4),
            "gap_vhat": None if gap_vhat is None else round(gap_vhat, 4), "tokens_unk": unk,
        }


def deteccion(marcadas: np.ndarray, regret: np.ndarray, umbral_regret: float) -> dict:
    """Precision y recall de las banderas frente a 'claramente suboptima' (regret > umbral)."""
    marcadas, malas = np.asarray(marcadas, bool), np.asarray(regret) > umbral_regret
    vp = int((marcadas & malas).sum())
    return {"n": len(malas), "malas": int(malas.sum()), "marcadas": int(marcadas.sum()), "vp": vp,
            "precision": float(vp / marcadas.sum()) if marcadas.any() else None,
            "recall": float(vp / malas.sum()) if malas.any() else None}
