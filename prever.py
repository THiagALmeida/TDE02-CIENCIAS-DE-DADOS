"""Classifica frases com o modelo treinado.

Uso:  python prever.py "frase 1" "frase 2"
"""
import comum  # noqa: F401  (define HF_HOME antes do transformers)
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from comum import MODELO

if not MODELO.exists():
    sys.exit("Modelo não encontrado: rode 03_bertimbau.py antes.")
frases = sys.argv[1:] or ["Bom dia, pessoal!"]
tok = AutoTokenizer.from_pretrained(MODELO)
modelo = AutoModelForSequenceClassification.from_pretrained(MODELO).eval()
with torch.no_grad():
    enc = tok(frases, truncation=True, max_length=128, padding=True, return_tensors="pt")
    prob = torch.softmax(modelo(**enc).logits, dim=-1)[:, 1]
for f, p in zip(frases, prob.tolist()):
    print(f"{'TÓXICO    ' if p >= 0.5 else 'não tóxico'}  P(tóxico) = {p:.3f}  |  {f}")
