import numpy as np

from sistema.registro import Registro
from sistema.supervisor import Supervisor, deteccion, puntaje_tipos, tokens_unk
from utils.brings import bring_index
from utils.vocab import Vocab

U = {"activas": ["S2", "S3", "S4"], "margen_min": 0.01, "tipos_gap": 0.5, "vhat_gap": 0.05, "n_sustituir": 2}
MON = {"species": "Incineroar", "item": "Safety Goggles", "ability": "Intimidate", "moves": ["Fake Out", ""]}


class Cod:
    vocab = Vocab.build([[MON]])


def one_hot(k):
    p = np.zeros(90)
    p[k] = 1
    return p


class Politica:
    """Stub: distribucion fija y bring greedy fijo."""
    def __init__(self, p, k):
        self.p, self.k = p, k

    def estado(self, a, b):
        return None

    def probs_desde_estado(self, phi):
        return self.p

    def probs(self, a, b):
        return one_hot(self.k)


class Tipos:
    def __init__(self, scores):
        self.s = np.asarray(scores, float)

    def mon_scores(self, a, b):
        return self.s

    def probs(self, a, b):
        o = list(np.argsort(-self.s, kind="stable"))
        return one_hot(bring_index(o[:2], o[2:4]))


def supervisor(p, k_agente, k_bc, scores):
    s = Supervisor(Politica(p, k_agente), Politica(np.full(90, 1 / 90), k_bc), Cod, U)
    s.tipos = Tipos(scores)
    return s


def test_tokens_unk():
    raro = {**MON, "species": "Missingno", "moves": ["Fake Out", "Splash"]}
    assert tokens_unk(Cod, [MON]) == []
    assert tokens_unk(Cod, [raro]) == ["species:Missingno", "move:Splash"]


def test_puntaje_tipos():
    pt = puntaje_tipos(np.array([1, 1, 1, 1, 0, 0.0]))
    assert pt.max() == 4 and pt[bring_index((0, 1), (2, 3))] == 4


def test_caso_limpio_acepta():
    k = bring_index((0, 1), (2, 3))
    p = np.full(90, 0.5 / 89)
    p[k] = 0.5
    d = supervisor(p, k, k, [1, 1, 1, 1, 0, 0])
    d = d.decidir([MON] * 6, [MON] * 6)
    assert d["banderas"] == [] and d["accion"] == "aceptar" and d["bring_final"] == k


def test_decision_mala_se_sustituye():
    malo, bueno = bring_index((4, 5), (2, 3)), bring_index((0, 1), (2, 3))
    d = supervisor(np.full(90, 1 / 90), malo, bueno, [1, 1, 1, 1, 0, 0]).decidir([MON] * 6, [MON] * 6)
    assert set(d["banderas"]) == {"S3_desacuerdo", "S4_regla_tipos"}
    assert d["informativas"] == ["S1_confianza_baja"]
    assert d["accion"] == "sustituir" and d["bring_final"] == bueno


def test_deteccion():
    r = deteccion([True, True, False, False], [0.2, 0.0, 0.3, 0.0], 0.1)
    assert (r["vp"], r["precision"], r["recall"]) == (1, 0.5, 0.5)


def test_registro_ignora_linea_cortada(tmp_path):
    reg = Registro(tmp_path / "d.jsonl")
    reg.escribir(a=1)
    with open(reg.ruta, "a", encoding="utf-8") as f:
        f.write('{"a": 2')
    assert [x["a"] for x in reg.leer()] == [1]
