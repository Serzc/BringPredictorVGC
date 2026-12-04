"""Servicio de operacion y monitoreo (Etapa 3, plan §3.2). Solo biblioteca estandar.

    python src/main.py servir [--puerto 8080]      ->  abrir http://localhost:8080

| Ruta                  | Que hace                                                               |
|-----------------------|------------------------------------------------------------------------|
| GET  /                | panel (sistema/panel.html)                                             |
| GET  /api/decisiones  | todas las lineas del registro de esta sesion                           |
| POST /api/recomendar  | {equipo, rival} -> decision del supervisor (se registra)               |
| POST /api/jugar       | {equipo, rival, n} -> juega n batallas con el bring final (se registran)|
| GET  /replays/<html>  | replays guardados de esta sesion                                       |

equipo = texto de Export de Showdown (6 Pokemon); rival = 6 especies (se completan con los sets
mas comunes de train, como en demo.py). El rival elige su bring con Usage estocastico, igual que en
todas las evaluaciones, y ambos lados juegan con la misma pi_b.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from baselines.usage import UsageBring
from config.config import FORMAT, OUTPUT_DIR, load_config
from dataPrep.parser import parse_packed_team
from sistema.registro import Registro, hash_equipo
from utils.brings import BRINGS
from utils.spreads import impute_packed

PANEL = Path(__file__).with_name("panel.html")
MAX_BATALLAS = 50          # por pedido: el servicio es para operar y mirar, no para evaluar


def nombres_bring(k: int, equipo: list[dict]) -> dict:
    L, R = BRINGS[k]
    n = [m["species_name"] for m in equipo]
    return {"id": k, "lideres": [n[i] for i in L], "reservas": [n[i] for i in R]}


class Sistema:
    """Estado del servicio: modelos cargados una vez, registro de la sesion y lock de batallas."""

    def __init__(self, cod, supervisor, sets_train, smoke: bool = False):
        self.cod, self.sup, self.sets = cod, supervisor, sets_train
        self.usage = UsageBring(cod.usage)
        self.acfg = load_config("arena", smoke)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = OUTPUT_DIR / f"{'smoke_' if smoke else ''}sistema_{stamp}"
        self.reg = Registro(self.dir / "decisiones.jsonl")
        self.replays = self.dir / "replays"
        self.replays.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()          # una tanda de batallas a la vez
        self.rng = np.random.default_rng(0)
        self.ids = itertools.count(1)

    def equipos(self, equipo: str, rival: str):
        from demo import equipo_desde_export, rival_desde_nombres
        pm, po = equipo_desde_export(equipo), rival_desde_nombres(rival, self.sets)
        return pm, po, parse_packed_team(pm), parse_packed_team(po)

    def recomendar(self, equipo: str, rival: str, registrar: bool = True) -> dict:
        pm, po, tm, to = self.equipos(equipo, rival)
        d = self.sup.decidir(tm, to)
        vista = {"final": nombres_bring(d["bring_final"], tm), "agente": nombres_bring(d["bring_agente"], tm),
                 "bc": nombres_bring(d["bring_bc"], tm), "tipos": nombres_bring(d["bring_tipos"], tm),
                 "top5": [{**nombres_bring(k, tm), "p": p} for k, p in d["top5"]],
                 "rival": [m["species_name"] for m in to]}
        fila = {"origen": "recomendar", "equipo": hash_equipo(pm), "rival": hash_equipo(po), **d, "vista": vista}
        if registrar:
            self.reg.escribir(**fila)
        return {**fila, "_packed": (pm, po, tm, to)}

    def jugar(self, equipo: str, rival: str, n: int) -> list[dict]:
        n = max(1, min(int(n), MAX_BATALLAS))
        rec = self.recomendar(equipo, rival, registrar=False)
        pm, po, tm, to = rec.pop("_packed")
        p_rival = self.usage.probs(to, tm)
        with self.lock:
            res = asyncio.run(self._batallas(pm, po, rec["bring_final"], p_rival, n))
        filas = []
        for r in res:
            r["bring_rival_vista"] = nombres_bring(r["bring_rival"], to)
            filas.append(self.reg.escribir(**{**rec, "origen": "batalla", **r}))
        return filas

    async def _batallas(self, pm, po, bring, p_rival, n) -> list[dict]:
        from poke_env import AccountConfiguration, ServerConfiguration
        from sim.jugador import BringPlayer
        a = self.acfg
        server = ServerConfiguration(f"ws://localhost:{a['port']}/showdown/websocket",
                                     "https://play.pokemonshowdown.com/action.php?")
        tag = next(self.ids)
        kw = dict(battle_format=FORMAT, max_concurrent_battles=1, auto_mega=a["auto_mega"],
                  server_configuration=server)
        yo = BringPlayer(account_configuration=AccountConfiguration(f"Sistema{tag}", None),
                         save_replays=str(self.replays), team=impute_packed(pm, a["a8_rule"]), **kw)
        rv = BringPlayer(account_configuration=AccountConfiguration(f"RivalSis{tag}", None),
                         team=impute_packed(po, a["a8_rule"]), **kw)
        yo.chooser = lambda: bring
        rv.chooser = lambda: int(self.rng.choice(90, p=p_rival))
        try:
            await asyncio.wait_for(yo.battle_against(rv, n_battles=n), 120 + 30 * n)
        finally:
            for j in (yo, rv):
                await j.ps_client.stop_listening()
        out = []
        for t, b in yo.battles.items():
            tope = b.turn > a["max_turns"]
            r = 0 if (tope or not (b.won or b.lost)) else (1 if b.won else -1)
            out.append({"battle_tag": t, "reward": r, "won": int(r == 1), "turns": b.turn, "capped": int(tope),
                        "bring_rival": rv.chosen.get(t), "replay": f"{yo.username} - {t}.html"})
        return out


def handler(sis: Sistema):
    class H(BaseHTTPRequestHandler):
        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _archivo(self, ruta: Path, tipo: str):
            if not ruta.is_file():
                return self._json({"error": "no existe"}, 404)
            body = ruta.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._archivo(PANEL, "text/html; charset=utf-8")
            if self.path == "/api/decisiones":
                return self._json({"sesion": sis.dir.name, "filas": sis.reg.leer()})
            if self.path.startswith("/replays/"):
                nombre = Path(unquote(self.path[len("/replays/"):])).name     # sin subir de carpeta
                return self._archivo(sis.replays / nombre, "text/html; charset=utf-8")
            self._json({"error": "ruta desconocida"}, 404)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                datos = json.loads(self.rfile.read(n) or b"{}")
                equipo, rival = str(datos.get("equipo", "")), str(datos.get("rival", ""))
                if self.path == "/api/recomendar":
                    r = sis.recomendar(equipo, rival)
                    r.pop("_packed", None)
                    return self._json(r)
                if self.path == "/api/jugar":
                    return self._json({"batallas": sis.jugar(equipo, rival, datos.get("n", 1))})
                self._json({"error": "ruta desconocida"}, 404)
            except SystemExit as e:            # errores de entrada de demo.py (equipo invalido, etc.)
                self._json({"error": str(e)}, 400)
            except Exception as e:             # noqa: BLE001 - se informa al panel en vez de tirar el servidor
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def log_message(self, fmt, *args):     # sin una linea por cada consulta del panel
            pass
    return H


def servir(sis: Sistema, puerto: int) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", puerto), handler(sis))
    print(f"[servir] panel en http://localhost:{puerto}   registro: {sis.reg.ruta}   (Ctrl+C para salir)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
