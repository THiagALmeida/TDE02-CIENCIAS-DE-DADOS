"""Etapa 5: experimentos para amadurecer o modelo (retomável: pula o que já rodou).

A. busca da taxa de aprendizado no BERTimbau base (até 4 épocas, melhor época pela validação)
B. BERTimbau large (335 M parâmetros)
C. três sementes da melhor configuração (variância e ensemble)
D. curva de aprendizado (10%, 25%, 50% e 100% do treino)
Toda escolha usa F1 macro da validação.
"""
import json
import shutil
import subprocess
import sys

from comum import MODELO, RAIZ, RESULTADOS
from treino import BASE, EXP, LARGE, treinar

SEMENTES = [42, 7, 2026]
MODELOS = RAIZ / "modelos"

busca = {lr: treinar(f"base_lr{lr:g}", BASE, lr=lr, epocas=4, salvar_em=MODELOS / f"base_lr{lr:g}")
         for lr in (1e-5, 2e-5, 3e-5, 5e-5)}
lr_base = max(busca, key=lambda k: busca[k]["f1_val"])

# O large roda em processo separado: se faltar memória no Windows (o processo
# aborta sem exceção), o experimento fica registrado como falho e o resto segue.
large, large_falhou = {}, []
for lr in (1e-5, 2e-5):
    nome = f"large_lr{lr:g}"
    cmd = (f"from treino import LARGE, treinar; from comum import RAIZ; "
           f"treinar('{nome}', LARGE, lr={lr}, epocas=3, salvar_em=RAIZ / 'modelos' / '{nome}')")
    subprocess.run([sys.executable, "-c", cmd], cwd=RAIZ)
    if (EXP / f"{nome}.json").exists():
        large[lr] = json.loads((EXP / f"{nome}.json").read_text(encoding="utf-8"))
    else:
        large_falhou.append(nome)
        print(f"[{nome}] não terminou (provável falta de memória); seguindo com o base", flush=True)
lr_large = max(large, key=lambda k: large[k]["f1_val"]) if large else None

if large and large[lr_large]["f1_val"] > busca[lr_base]["f1_val"]:
    melhor = {"modelo": LARGE, "lr": lr_large, "epocas": 3, "prefixo": "large"}
else:
    melhor = {"modelo": BASE, "lr": lr_base, "epocas": 4, "prefixo": "base"}
print("melhor configuração na validação:", melhor, flush=True)

for s in SEMENTES:
    nome = f"{melhor['prefixo']}_lr{melhor['lr']:g}" + ("" if s == 42 else f"_s{s}")
    treinar(nome, melhor["modelo"], lr=melhor["lr"], epocas=melhor["epocas"], semente=s)

# o modelo usado pelo prever.py passa a ser o vencedor da validação (semente 42)
vencedor = MODELOS / f"{melhor['prefixo']}_lr{melhor['lr']:g}"
shutil.rmtree(MODELO, ignore_errors=True)
shutil.copytree(vencedor, MODELO)

for frac in (0.1, 0.25, 0.5):
    treinar(f"curva_{int(frac * 100)}", BASE, lr=lr_base, epocas=4, fracao=frac)

(RESULTADOS / "escolha.json").write_text(json.dumps({**melhor, "lr_base": lr_base,
                                                     "sementes": SEMENTES,
                                                     "large_falhou": large_falhou}), encoding="utf-8")
print("fim dos experimentos", flush=True)
