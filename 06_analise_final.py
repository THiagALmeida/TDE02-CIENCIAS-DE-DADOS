"""Etapa 6: análise dos experimentos e avaliação final (o teste entra só aqui).

Sistema final = média das probabilidades das 3 sementes da melhor configuração
(ensemble), com limiar de decisão escolhido na validação.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import optimize, stats
from scipy.special import log_softmax, softmax
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from statsmodels.stats.contingency_tables import mcnemar

from comum import FIGURAS, RESULTADOS, bootstrap_f1, carregar_divisoes, salvar_json
from treino import EXP

sns.set_theme(style="whitegrid", palette="deep")
div = carregar_divisoes()
yv, yt = div["validacao"]["toxic"].to_numpy(), div["teste"]["toxic"].to_numpy()
esc = json.loads((RESULTADOS / "escolha.json").read_text(encoding="utf-8"))
exp = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in EXP.glob("*.json")}
res = {"escolha": esc}


def melhor_epoca(e):
    ev = [h for h in e["historico"] if "eval_f1_macro" in h]
    return int(max(ev, key=lambda h: h["eval_f1_macro"])["epoch"])


# A/B. Busca de hiperparâmetros (só validação)
busca = pd.DataFrame([{"modelo": "large" if k.startswith("large") else "base", "lr": e["lr"],
                       "melhor_epoca": melhor_epoca(e), "f1_val": e["f1_val"], "segundos": e["segundos"]}
                      for k, e in exp.items() if k.startswith(("base_lr", "large_lr")) and "_s" not in k])
res["busca"] = busca.sort_values(["modelo", "lr"]).to_dict("records")

# C. Variância entre sementes: média, desvio e IC t de Student (gl = n - 1)
pref = f"{esc['prefixo']}_lr{esc['lr']:g}"
nomes = [pref] + [f"{pref}_s{s}" for s in esc["sementes"] if s != 42]
sem = []
for n in nomes:
    e = exp[n]
    sem.append({"semente": e["semente"], "f1_val": e["f1_val"],
                "f1_teste": f1_score(yt, np.argmax(e["logits_teste"], 1), average="macro")})
sem = pd.DataFrame(sem)
res["sementes"] = sem.to_dict("records")
for col in ("f1_val", "f1_teste"):
    m, s, k = sem[col].mean(), sem[col].std(ddof=1), len(sem)
    h = stats.t.ppf(0.975, k - 1) * s / np.sqrt(k)
    res[f"{col}_media"] = {"media": m, "desvio": s, "ic95_t": [m - h, m + h]}

# Ensemble: média das probabilidades das sementes
pv = np.mean([softmax(np.array(exp[n]["logits_val"]), 1)[:, 1] for n in nomes], 0)
pt = np.mean([softmax(np.array(exp[n]["logits_teste"]), 1)[:, 1] for n in nomes], 0)

# Limiar escolhido na validação
grade = np.round(np.arange(0.20, 0.81, 0.01), 2)
f1s = [f1_score(yv, (pv >= t).astype(int), average="macro") for t in grade]
limiar = float(grade[int(np.argmax(f1s))])
res["limiar"] = {"escolhido": limiar, "f1_val_limiar": max(f1s),
                 "f1_val_0_5": f1_score(yv, (pv >= 0.5).astype(int), average="macro")}

# Calibração: temperature scaling no modelo da semente 42 (T ajustado na validação
# minimizando a log-verossimilhança negativa) e erro de calibração esperado (ECE)
lv, lt = np.array(exp[pref]["logits_val"]), np.array(exp[pref]["logits_teste"])


def nll(T, z, y):
    return -log_softmax(z / T, 1)[np.arange(len(y)), y].mean()


T = optimize.minimize_scalar(nll, bounds=(0.5, 5), args=(lv, yv), method="bounded").x


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


p_crua, p_cal = softmax(lt, 1)[:, 1], softmax(lt / T, 1)[:, 1]
res["calibracao"] = {"T": T, "ece_antes": ece(p_crua, yt), "ece_depois": ece(p_cal, yt),
                     "nll_teste_antes": nll(1.0, lt, yt), "nll_teste_depois": nll(T, lt, yt)}

# D. Curva de aprendizado: ajuste F1(n) = a - b * n^(-c) (lei de potência)
pts = [(exp[f"curva_{p}"]["n_treino"], exp[f"curva_{p}"]["f1_val"]) for p in (10, 25, 50)]
pts.append((exp[f"base_lr{esc['lr_base']:g}"]["n_treino"], exp[f"base_lr{esc['lr_base']:g}"]["f1_val"]))
n_, f_ = map(np.array, zip(*pts))
lei = lambda n, a, b, c: a - b * n ** (-c)
(a, b, c), _ = optimize.curve_fit(lei, n_, f_, p0=[0.8, 1, 0.5], maxfev=20000)
n_mais1 = ((a - (f_[-1] + 0.01)) / b) ** (-1 / c) if a > f_[-1] + 0.01 else float("inf")
res["curva"] = {"pontos": pts, "a_assintota": a, "b": b, "c": c,
                "f1_previsto_dobro": lei(2 * n_[-1], a, b, c), "n_para_mais_1pp": n_mais1}

# Avaliação final no teste: sistema final x versão 1 x baseline
pred_final = (pt >= limiar).astype(int)
v1 = pd.read_csv(RESULTADOS / "pred_bertimbau.csv")
base = pd.read_csv(RESULTADOS / "pred_baseline.csv")
pr, rc, f, _ = precision_recall_fscore_support(yt, pred_final)
res["final"] = {"f1_macro": f1_score(yt, pred_final, average="macro"),
                "acuracia": float((pred_final == yt).mean()), "precisao_toxico": pr[1],
                "revocacao_toxico": rc[1], "roc_auc": roc_auc_score(yt, pt),
                **bootstrap_f1(yt, pred_final)}
for nome, ref in [("v1", v1["pred"].to_numpy()), ("baseline", base["pred"].to_numpy())]:
    a_, b_ = pred_final == yt, ref == yt
    tab = [[int(np.sum(a_ & b_)), int(np.sum(a_ & ~b_))], [int(np.sum(~a_ & b_)), int(np.sum(~a_ & ~b_))]]
    mc = mcnemar(tab, exact=False, correction=True)
    res[f"final_vs_{nome}"] = {**bootstrap_f1(yt, pred_final, ref),
                               "mcnemar_b_c": [tab[0][1], tab[1][0]], "mcnemar_p": float(mc.pvalue)}
pd.DataFrame({"text": div["teste"]["text"], "y": yt, "prob": pt, "pred": pred_final}) \
    .to_csv(RESULTADOS / "pred_final.csv", index=False)
salvar_json(res, "final.json")

# Figuras
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(data=busca, x="lr", y="f1_val", hue="modelo", ax=axs[0])
axs[0].set(ylim=(0.70, 0.80), xlabel="taxa de aprendizado", ylabel="F1 macro (validação)",
           title="Busca de hiperparâmetros")
sm = sem.assign(semente=sem["semente"].astype(str)).melt("semente", var_name="conjunto", value_name="F1 macro")
sns.pointplot(data=sm, x="conjunto", y="F1 macro", hue="semente", palette="deep", dodge=0.3, ax=axs[1])
axs[1].set(ylim=(0.70, 0.80), xlabel="", title="Variação entre sementes (melhor configuração)")
fig.tight_layout()
fig.savefig(FIGURAS / "fig08_busca_sementes.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
xs = np.linspace(n_.min(), 2 * n_.max(), 200)  # extrapola só até o dobro
ax.plot(n_, f_, "o", ms=8, label="medido (validação)")
ax.plot(xs, lei(xs, a, b, c), "--", label=f"ajuste: {a:.3f} − {b:.2f}·n^(−{c:.2f})")
ax.axvline(n_.max(), c="gray", ls=":", label="tamanho atual do treino")
ax.set(xlabel="tweets de treino", ylabel="F1 macro", title="Curva de aprendizado do BERTimbau")
ax.legend()
fig.savefig(FIGURAS / "fig09_curva_aprendizado.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 5))
for p, rot in [(p_crua, f"sem ajuste (ECE {res['calibracao']['ece_antes']:.3f})"),
               (p_cal, f"T = {T:.2f} (ECE {res['calibracao']['ece_depois']:.3f})")]:
    idx = np.minimum((p * 10).astype(int), 9)
    xb = [p[idx == k].mean() for k in range(10) if (idx == k).any()]
    yb = [yt[idx == k].mean() for k in range(10) if (idx == k).any()]
    ax.plot(xb, yb, "o-", label=rot)
ax.plot([0, 1], [0, 1], "--", c="gray")
ax.set(xlabel="probabilidade prevista de tóxico", ylabel="fração real de tóxicos",
       title="Calibração no teste")
ax.legend()
fig.savefig(FIGURAS / "fig10_calibracao.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Figura 12: o sistema final ao lado da v1 e do baseline
comp = {"TF-IDF": (base["prob"].to_numpy(), base["pred"].to_numpy()),
        "BERTimbau v1": (v1["prob"].to_numpy(), v1["pred"].to_numpy()),
        "Ensemble v2": (pt, pred_final)}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
cm = confusion_matrix(yt, pred_final)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axs[0],
            xticklabels=["não tóxico", "tóxico"], yticklabels=["não tóxico", "tóxico"])
axs[0].set(xlabel="previsto", ylabel="real", title=f"Ensemble v2 (limiar {limiar:.2f})".replace(".", ","))
for nome, (prob, _) in comp.items():
    fpr, tpr, _ = roc_curve(yt, prob)
    axs[1].plot(fpr, tpr, label=f"{nome} (AUC {roc_auc_score(yt, prob):.3f})".replace(".", ","))
axs[1].plot([0, 1], [0, 1], "--", c="gray")
axs[1].set(xlabel="taxa de falsos positivos", ylabel="taxa de verdadeiros positivos", title="Curvas ROC no teste")
axs[1].legend(loc="lower right", fontsize=9)
ics = {"TF-IDF": bootstrap_f1(yt, base["pred"].to_numpy())["ic95"],
       "BERTimbau v1": bootstrap_f1(yt, v1["pred"].to_numpy())["ic95"],
       "Ensemble v2": res["final"]["ic95"]}
f1m = [f1_score(yt, comp[n][1], average="macro") for n in comp]
erro = np.array([[f - ics[n][0], ics[n][1] - f] for n, f in zip(comp, f1m)]).T
axs[2].bar(list(comp), f1m, color=sns.color_palette()[:3])
axs[2].errorbar(list(comp), f1m, yerr=erro, fmt="none", ecolor="black", capsize=6)
axs[2].axhline(0.76, ls=":", c="gray")
axs[2].text(-0.38, 0.762, "artigo: 0,76", ha="left", fontsize=9, color="0.35")
axs[2].set(ylim=(0.65, 0.82), ylabel="F1 macro (IC 95% bootstrap)", title="F1 macro no teste")
fig.tight_layout()
fig.savefig(FIGURAS / "fig12_sistema_final.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(busca.sort_values("f1_val", ascending=False).round(4).to_string(index=False))
print(sem.round(4).to_string(index=False))
for k in ("f1_val_media", "f1_teste_media", "limiar", "calibracao", "curva", "final",
          "final_vs_v1", "final_vs_baseline"):
    print(k, json.dumps(res[k], default=float)[:400])
