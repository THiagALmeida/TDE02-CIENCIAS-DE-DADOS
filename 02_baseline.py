"""Etapa 2: baseline clássico, TF-IDF + regressão logística.

O hiperparâmetro C é escolhido na validação; o teste só é usado uma vez, no fim.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from comum import RESULTADOS, SEMENTE, carregar_divisoes, salvar_json

div = carregar_divisoes()
tr, va, te = div["treino"], div["validacao"], div["teste"]


def montar(c: float):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True),
        LogisticRegression(C=c, max_iter=2000, random_state=SEMENTE),
    )


busca = {}
for c in [0.25, 0.5, 1, 2, 4, 8]:
    m = montar(c).fit(tr["text"], tr["toxic"])
    busca[c] = f1_score(va["toxic"], m.predict(va["text"]), average="macro")
    print(f"C={c:<5} F1 macro validação = {busca[c]:.4f}")
melhor_c = max(busca, key=busca.get)

modelo = montar(melhor_c).fit(tr["text"], tr["toxic"])
prob = modelo.predict_proba(te["text"])[:, 1]
pd.DataFrame({"text": te["text"], "y": te["toxic"], "prob": prob, "pred": (prob >= 0.5).astype(int)}) \
    .to_csv(RESULTADOS / "pred_baseline.csv", index=False)

# Palavras com maior peso positivo e negativo: o que o modelo linear aprendeu.
vec, lr = modelo.named_steps.values()
termos = pd.Series(lr.coef_[0], index=vec.get_feature_names_out()).sort_values()
salvar_json({
    "busca_C": {str(k): v for k, v in busca.items()}, "melhor_C": melhor_c,
    "vocabulario": len(termos),
    "termos_mais_toxicos": termos.tail(15).index[::-1].tolist(),
    "termos_menos_toxicos": termos.head(15).index.tolist(),
}, "baseline.json")
print(f"melhor C = {melhor_c}; F1 macro teste = "
      f"{f1_score(te['toxic'], (prob >= 0.5).astype(int), average='macro'):.4f}")
