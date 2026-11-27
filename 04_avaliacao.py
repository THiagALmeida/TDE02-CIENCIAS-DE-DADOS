"""Etapa 4: comparar os modelos no teste com estatística (bootstrap, McNemar) e analisar os erros."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from statsmodels.stats.contingency_tables import mcnemar

from comum import (CATEGORIAS, FIGURAS, NOMES_PT, RESULTADOS, bootstrap_f1, carregar_divisoes,
                   carregar_votos, ler_json, salvar_json, wilson)

sns.set_theme(style="whitegrid", palette="deep")
ARTIGO_F1 = 0.76  # BERT monolíngue, caso binário (Leite et al., 2020, resumo do artigo)
modelos = {"TF-IDF + Reg. Logística": pd.read_csv(RESULTADOS / "pred_baseline.csv"),
           "BERTimbau (fine-tuning)": pd.read_csv(RESULTADOS / "pred_bertimbau.csv")}
y = modelos["BERTimbau (fine-tuning)"]["y"].to_numpy()
base, bert = (m["pred"].to_numpy() for m in modelos.values())
res = {"modelos": {}}

# 1. Métricas e IC 95% por bootstrap
for nome, df in modelos.items():
    p, r, f, _ = precision_recall_fscore_support(df["y"], df["pred"])
    res["modelos"][nome] = {
        "acuracia": accuracy_score(df["y"], df["pred"]),
        "precisao_toxico": p[1], "revocacao_toxico": r[1], "f1_toxico": f[1],
        "f1_nao_toxico": f[0], "f1_macro": f1_score(df["y"], df["pred"], average="macro"),
        "roc_auc": roc_auc_score(df["y"], df["prob"]), "brier": brier_score_loss(df["y"], df["prob"]),
        "f1_macro_ic95": bootstrap_f1(df["y"], df["pred"])["ic95"],
    }

# 2. A diferença é real? Bootstrap pareado da diferença e teste de McNemar
#    (só importam os tweets em que um modelo acerta e o outro erra).
res["diferenca_bert_menos_baseline"] = bootstrap_f1(y, bert, base)
acerto_b, acerto_t = bert == y, base == y
tabela = [[int(np.sum(acerto_b & acerto_t)), int(np.sum(acerto_b & ~acerto_t))],
          [int(np.sum(~acerto_b & acerto_t)), int(np.sum(~acerto_b & ~acerto_t))]]
mc = mcnemar(tabela, exact=False, correction=True)
res["mcnemar"] = {"tabela": tabela, "estatistica": float(mc.statistic), "p_valor": float(mc.pvalue)}

# 3. Sensibilidade ao vazamento: tirar do teste os textos que também estão no treino
treino = set(carregar_divisoes()["treino"]["text"])
limpo = ~modelos["BERTimbau (fine-tuning)"]["text"].isin(treino).to_numpy()
res["sem_duplicados"] = {"n": int(limpo.sum()),
                         **{n: f1_score(y[limpo], m["pred"].to_numpy()[limpo], average="macro")
                            for n, m in modelos.items()}}

# 4. Comparação com o artigo original
ic = res["modelos"]["BERTimbau (fine-tuning)"]["f1_macro_ic95"]
res["artigo"] = {"f1_macro_artigo": ARTIGO_F1, "dentro_do_ic95": ic[0] <= ARTIGO_F1 <= ic[1]}

# 5. Onde o BERTimbau erra: revocação por categoria e por força do consenso
votos = carregar_votos().drop_duplicates("text").set_index("text")
te = modelos["BERTimbau (fine-tuning)"].join(votos, on="text")
res["juncao_votos"] = float(te[CATEGORIAS].notna().all(axis=1).mean())
te["consenso"] = te[CATEGORIAS].max(axis=1)  # maior nº de anotadores numa mesma categoria
te["pred_base"] = base
linhas = []
for c in CATEGORIAS:
    sub = te[(te[c] >= 1) & (te["y"] == 1)]
    for nome, col in [("BERTimbau", "pred"), ("TF-IDF", "pred_base")]:
        k = int(sub[col].sum())
        lo, hi = wilson(k, len(sub))
        linhas.append({"grupo": NOMES_PT[c], "modelo": nome, "n": len(sub), "revocacao": k / len(sub),
                       "ic_lo": lo, "ic_hi": hi})
for v in (1, 2, 3):
    sub = te[(te["consenso"] == v) & (te["y"] == 1)]
    k = int(sub["pred"].sum())
    lo, hi = wilson(k, len(sub))
    linhas.append({"grupo": f"consenso {v}/3", "modelo": "BERTimbau", "n": len(sub),
                   "revocacao": k / len(sub), "ic_lo": lo, "ic_hi": hi})
res["revocacao_por_grupo"] = linhas

erros = te[te["pred"] != te["y"]].assign(confianca=lambda d: (d["prob"] - 0.5).abs())
erros.sort_values("confianca", ascending=False)[["text", "y", "prob"] + CATEGORIAS] \
    .head(40).to_csv(RESULTADOS / "erros_bertimbau.csv", index=False)
res["erros"] = {"falsos_positivos": int(((te["pred"] == 1) & (te["y"] == 0)).sum()),
                "falsos_negativos": int(((te["pred"] == 0) & (te["y"] == 1)).sum())}
salvar_json(res, "metricas.json")

# Figuras
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nome, df) in zip(axs, modelos.items()):
    cm = confusion_matrix(df["y"], df["pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["não tóxico", "tóxico"], yticklabels=["não tóxico", "tóxico"])
    ax.set(title=nome, xlabel="previsto", ylabel="real")
fig.tight_layout()
fig.savefig(FIGURAS / "fig04_matrizes_confusao.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 5))
for nome, df in modelos.items():
    fpr, tpr, _ = roc_curve(df["y"], df["prob"])
    ax.plot(fpr, tpr, label=f"{nome} (AUC = {res['modelos'][nome]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", c="gray")
ax.set(xlabel="taxa de falsos positivos", ylabel="taxa de verdadeiros positivos", title="Curvas ROC no teste")
ax.legend(loc="lower right")
fig.savefig(FIGURAS / "fig05_roc.png", dpi=150, bbox_inches="tight")
plt.close(fig)

hist = pd.DataFrame(ler_json("bertimbau.json")["historico"])
fig, ax1 = plt.subplots(figsize=(7, 4))
perda = hist.dropna(subset=["loss"])
ax1.plot(perda["epoch"], perda["loss"], label="perda no treino (entropia cruzada)")
aval = hist.dropna(subset=["eval_loss"])
ax1.plot(aval["epoch"], aval["eval_loss"], "o-", label="perda na validação")
ax2 = ax1.twinx()
ax2.plot(aval["epoch"], aval["eval_f1_macro"], "s--", c="green", label="F1 macro validação")
ax2.grid(False)
ax1.set(xlabel="época", ylabel="perda", title="Treino do BERTimbau")
ax2.set_ylabel("F1 macro")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
fig.savefig(FIGURAS / "fig06_treino.png", dpi=150, bbox_inches="tight")
plt.close(fig)

g = pd.DataFrame(linhas)
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=g, x="revocacao", y="grupo", hue="modelo", ax=ax)
ax.legend(title="modelo", loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set(xlim=(0, 1), xlabel="revocação (fração dos tóxicos detectados)", ylabel="",
       title="Tóxicos detectados por categoria e por consenso dos anotadores")
fig.savefig(FIGURAS / "fig07_revocacao_grupos.png", dpi=150, bbox_inches="tight")
plt.close(fig)

for nome, m in res["modelos"].items():
    print(nome, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
print("diferença:", res["diferenca_bert_menos_baseline"])
print("McNemar:", res["mcnemar"])
print("sem duplicados:", res["sem_duplicados"])
print("artigo:", res["artigo"], "junção votos:", res["juncao_votos"])
print(g.round(3).to_string(index=False))
print("erros:", res["erros"])
