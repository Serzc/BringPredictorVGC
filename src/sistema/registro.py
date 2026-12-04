"""Registro de decisiones de la capa de sistema: una linea JSON por decision (JSONL).

Lo leen el panel (en vivo) y el analisis de la Etapa 3. Una linea por linea para que un
corte a la mitad nunca deje el archivo ilegible (como mucho se pierde la ultima linea).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


def hash_equipo(packed: str) -> str:
    return hashlib.sha1(packed.encode("utf-8")).hexdigest()[:12]


class Registro:
    def __init__(self, ruta: Path):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)

    def escribir(self, **campos) -> dict:
        fila = {"fecha": datetime.now().isoformat(timespec="seconds"), **campos}
        with open(self.ruta, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
        return fila

    def leer(self) -> list[dict]:
        if not self.ruta.exists():
            return []
        filas = []
        for linea in self.ruta.read_text(encoding="utf-8").splitlines():
            try:
                filas.append(json.loads(linea))
            except ValueError:      # ultima linea a medio escribir
                pass
        return filas
