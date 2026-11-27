"""Funções e caminhos usados por todas as etapas do projeto."""
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RAIZ = Path(__file__).resolve().parent
# Cache dos modelos no mesmo disco do projeto (o C: não tem espaço); precisa vir
# antes de qualquer import do transformers, por isso os scripts importam comum primeiro.
os.environ.setdefault("HF_HOME", str(RAIZ / ".cache_hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
DADOS = RAIZ / "dados"
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
MODELO = RAIZ / "modelo"
SEMENTE = 42
CATEGORIAS = ["homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia"]
NOMES_PT = {
    "homophobia": "homofobia", "obscene": "obscenidade", "insult": "insulto",
    "racism": "racismo", "misogyny": "misoginia", "xenophobia": "xenofobia",
}

# Arquivos oficiais do ToLD-Br (CC BY-SA 4.0), com o SHA-256 conferido em 2026-11-26.
BASE_URL = "https://raw.githubusercontent.com/joaoaleite/ToLD-Br/main/"
ARQUIVOS = {
    "1annotator.zip": ("experiments/data/1annotator.zip",
                       "dd470ff58f7bfb05ad80e1c97cdaf00147b6da4684c8518b8120186bee91aa4d"),
    "ToLD-BR.csv": ("ToLD-BR.csv",
                    "a905b90d5886b9c80d737aa26c41dd29077155f23b9b857080634a78f8203c90"),
}

for pasta in (DADOS, FIGURAS, RESULTADOS):
    pasta.mkdir(exist_ok=True)


def baixar_dados() -> None:
    """Baixa os arquivos que faltam e recusa qualquer um com hash diferente."""
    for nome, (caminho, sha) in ARQUIVOS.items():
        destino = DADOS / nome
        if not destino.exists():
            print(f"baixando {nome}...")
            urllib.request.urlretrieve(BASE_URL + caminho, destino)
        obtido = hashlib.sha256(destino.read_bytes()).hexdigest()
        if obtido != sha:
            destino.unlink()
            raise RuntimeError(f"{nome}: SHA-256 diferente do esperado ({obtido})")


def carregar_divisoes() -> dict[str, pd.DataFrame]:
    """Treino, validação e teste oficiais (tóxico = marcado por pelo menos 1 anotador)."""
    baixar_dados()
    divisoes = {}
    with zipfile.ZipFile(DADOS / "1annotator.zip") as z:
        for parte, arquivo in [("treino", "train"), ("validacao", "validation"), ("teste", "test")]:
            df = pd.read_csv(z.open(f"1annotator/ptbr_{arquivo}_1annotator.csv"))
            divisoes[parte] = df.dropna(subset=["text"]).reset_index(drop=True)
    return divisoes


def carregar_votos() -> pd.DataFrame:
    """Base completa com o número de anotadores (0 a 3) que marcaram cada categoria."""
    baixar_dados()
    return pd.read_csv(DADOS / "ToLD-BR.csv")


def wilson(sucessos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confiança de Wilson para uma proporção."""
    p = sucessos / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margem = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centro - margem, centro + margem


def bootstrap_f1(y, pred_a, pred_b=None, reps: int = 2000) -> dict:
    """IC 95% do F1 macro por bootstrap; com pred_b, também da diferença A - B."""
    rng = np.random.default_rng(SEMENTE)
    y, pred_a = np.asarray(y), np.asarray(pred_a)
    n = len(y)
    va, dif = [], []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        fa = f1_score(y[i], pred_a[i], average="macro")
        va.append(fa)
        if pred_b is not None:
            dif.append(fa - f1_score(y[i], np.asarray(pred_b)[i], average="macro"))
    out = {"ic95": [float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))]}
    if pred_b is not None:
        out["dif_ic95"] = [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]
        out["p_dif_menor_igual_zero"] = float(np.mean(np.asarray(dif) <= 0))
    return out


def salvar_json(obj, nome: str) -> None:
    texto = json.dumps(obj, ensure_ascii=False, indent=2,
                       default=lambda v: v.item() if hasattr(v, "item") else str(v))
    (RESULTADOS / nome).write_text(texto, encoding="utf-8")


def ler_json(nome: str):
    return json.loads((RESULTADOS / nome).read_text(encoding="utf-8"))
