"""Oraculo de 90 brings (Etapa 3, plan §4.2): win rate de cada bring fijo contra el rival Usage.

Por par y orientacion (mi equipo, equipo rival) se juegan los 90 brings, n_per_bring batallas
cada uno. Con eso se define el arrepentimiento (regret) de un metodo:
    regret = max_k WR(k) - WR(bring elegido por el metodo)
y "decision claramente suboptima" = regret > umbral (etapa3.yaml).
Ojo: el max de 90 estimaciones ruidosas esta sesgado hacia arriba; se declara.

Salida: src/output/oraculo_<pares>_<fecha>/{oraculo.csv, meta.json}. oraculo.csv se escribe
por (par, orientacion), asi que una corrida cortada se reanuda donde quedo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.config import OUTPUT_DIR, Run, leer_meta, set_seed
from dataPrep.parser import parse_packed_team
from models.base import MetodoBring
from sim.arena import Arena

COLUMNAS = ["pair_id", "pair_battle", "orientation", "bring", "n", "wins", "draws", "win_rate"]


class BringFijo(MetodoBring):
    """Siempre juega el mismo bring k (one-hot)."""
    deterministic = True

    def __init__(self, k: int):
        self.k, self.name = k, f"fijo{k}"

    def probs(self, team_self, team_opp):
        p = np.zeros(90)
        p[self.k] = 1.0
        return p


def _corrida_reanudable(tag: str, config: dict):
    """Ultima corrida sin terminar con el mismo tag y la misma config, o None."""
    for d in sorted(OUTPUT_DIR.glob(f"{tag}_*"), reverse=True):
        m = leer_meta(d)
        if m and not m.get("complete") and m.get("config") == config:
            return d
    return None


async def oraculo(arena: Arena, opponent, pairs: list[dict], pares: str, n_per_bring: int, seed: int,
                  cfg: dict, smoke: bool = False) -> pd.DataFrame:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    config = {**cfg, "pairs": pares, "n_pairs": len(pairs), "n_per_bring": n_per_bring,
              "opponent": opponent.name}
    tag = f"{'smoke_' if smoke else ''}oraculo_{pares}"
    previa = _corrida_reanudable(tag, config)
    run = Run.reabrir(previa) if previa else Run(f"oraculo_{pares}", config, seed, smoke=smoke)
    csv = run.dir / "oraculo.csv"
    hechos = set()
    if csv.exists():
        cuenta = pd.read_csv(csv).groupby(["pair_id", "orientation"])["bring"].nunique()
        hechos = {(int(pid), o) for (pid, o), c in cuenta.items() if c == 90}
    for pid, p in enumerate(pairs):
        for orient in ("A", "B"):
            if (pid, orient) in hechos:
                continue
            pm, po = (p["packed_A"], p["packed_B"]) if orient == "A" else (p["packed_B"], p["packed_A"])
            prob_o = opponent.probs(parse_packed_team(po), parse_packed_team(pm))

            def ch_o():
                return int(prob_o.argmax()) if opponent.deterministic else int(rng.choice(90, p=prob_o))

            filas = []
            for k in range(90):
                got, hechas = [], 0
                while hechas < n_per_bring:
                    b = min(cfg["block"], n_per_bring - hechas)
                    got += await arena.play(pm, po, b, lambda k=k: k, ch_o)
                    hechas += b
                n, wins = len(got), sum(r["won"] for r in got)
                filas.append({"pair_id": pid, "pair_battle": p["battle_id"], "orientation": orient, "bring": k,
                              "n": n, "wins": wins, "draws": sum(r["reward"] == 0 for r in got),
                              "win_rate": round(wins / n, 4) if n else np.nan})
            pd.DataFrame(filas, columns=COLUMNAS).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            run.save_meta(progreso=f"par {pid} orientacion {orient}")
            print(f"[oraculo] {pares} par {pid}{orient}: mejor WR {max(f['win_rate'] for f in filas):.3f}")
    df = pd.read_csv(csv)
    run.save_meta(complete=True, T_battles_per_s=round(arena.throughput, 3))
    return df


def regret(oraculo_df: pd.DataFrame, elegidos: dict[tuple[int, str], int]) -> pd.DataFrame:
    """Regret por (par, orientacion). elegidos[(pair_id, orientation)] = bring del metodo."""
    out = []
    for (pid, orient), g in oraculo_df.groupby(["pair_id", "orientation"]):
        wr = g.set_index("bring")["win_rate"]
        k = elegidos[(pid, orient)]
        out.append({"pair_id": pid, "orientation": orient, "bring": k, "win_rate": wr[k],
                    "best_bring": int(wr.idxmax()), "best_win_rate": wr.max(), "regret": wr.max() - wr[k]})
    return pd.DataFrame(out)
