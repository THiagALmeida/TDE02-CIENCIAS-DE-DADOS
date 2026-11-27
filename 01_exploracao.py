"""Etapa 1: entender os dados com estatística e probabilidade antes de treinar."""
import comum  # noqa: F401  (define HF_HOME antes do transformers)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.inter_rater import fleiss_kappa
from transformers import AutoTokenizer

from comum import (CATEGORIAS, FIGURAS, NOMES_PT, carregar_divisoes, carregar_votos,
                   salvar_json, wilson)

sns.set_theme(style="whitegrid", palette="deep")
div = carregar_divisoes()
votos = carregar_votos()
res = {}

# 1. Proporção de tóxicos em cada divisão, com IC de Wilson, e teste qui-quadrado
#    de homogeneidade: as três divisões vêm da mesma distribuição?
linhas = []
for parte, df in div.items():
    n, k = len(df), int(df["toxic"].sum())
    lo, hi = wilson(k, n)
    linhas.append({"divisao": parte, "n": n, "toxicos": k, "proporcao": k / n, "ic95": [lo, hi]})
tabela = np.array([[l["toxicos"], l["n"] - l["toxicos"]] for l in linhas])
chi2, p, gl, _ = stats.chi2_contingency(tabela)
res["classes"] = {"divisoes": linhas, "qui2": chi2, "gl": gl, "p_valor": p}

fig, ax = plt.subplots(figsize=(6, 4))
props = pd.DataFrame(linhas)
rotulos = props["divisao"].map({"treino": "treino", "validacao": "validação", "teste": "teste"})
ax.bar(rotulos, props["proporcao"], color=sns.color_palette()[3])
erros = np.array([[r["proporcao"] - r["ic95"][0], r["ic95"][1] - r["proporcao"]] for r in linhas]).T
ax.errorbar(rotulos, props["proporcao"], yerr=erros, fmt="none", ecolor="black", capsize=6)
ax.set(ylabel="proporção de tweets tóxicos", ylim=(0, 0.6),
       title=f"Tweets tóxicos por divisão (IC 95% de Wilson); qui² p = {p:.3f}".replace(".", ","))
fig.savefig(FIGURAS / "fig01_classes.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 2. Vazamento: o mesmo texto aparece em mais de uma divisão?
treino = set(div["treino"]["text"])
res["vazamento"] = {
    "treino_teste": len(treino & set(div["teste"]["text"])),
    "treino_validacao": len(treino & set(div["validacao"]["text"])),
}

# 3. Tamanho do texto: tóxicos e não tóxicos têm comprimentos diferentes?
#    Mann-Whitney U, porque o comprimento não segue distribuição normal.
tr = div["treino"].assign(palavras=lambda d: d["text"].str.split().str.len(),
                          classe=lambda d: d["toxic"].map({0: "não tóxico", 1: "tóxico"}))
a = tr.loc[tr["toxic"] == 1, "palavras"]
b = tr.loc[tr["toxic"] == 0, "palavras"]
u, p_u = stats.mannwhitneyu(a, b)
res["comprimento"] = {
    "mediana_toxico": float(a.median()), "mediana_nao_toxico": float(b.median()),
    "media_toxico": float(a.mean()), "media_nao_toxico": float(b.mean()),
    "U": float(u), "p_valor": float(p_u),
    "efeito_r_rank_biserial": float(1 - 2 * u / (len(a) * len(b))),
}
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=tr, x="palavras", hue="classe", stat="density", common_norm=False,
             bins=40, element="step", ax=ax)
ax.set(xlabel="palavras por tweet", ylabel="densidade",
       title="Comprimento dos tweets no treino por classe")
ax.text(0.97, 0.55, f"mediana: {a.median():.0f} palavras nas duas classes\n"
        f"Mann-Whitney p = {p_u:.2f}; efeito r = {res['comprimento']['efeito_r_rank_biserial']:.3f}".replace(".", ","),
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec="0.7"))
fig.savefig(FIGURAS / "fig02_comprimento.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 4. Tokens do BERTimbau: justifica o max_length usado no treino.
tok = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")
ntok = np.array([len(t) for t in tok(list(div["treino"]["text"]))["input_ids"]])
res["tokens"] = {f"p{q}": float(np.percentile(ntok, q)) for q in (50, 95, 99)}
res["tokens"]["fracao_acima_128"] = float((ntok > 128).mean())

# 5. Categorias e concordância entre os 3 anotadores (kappa de Fleiss).
#    Cada célula de ToLD-BR.csv é quantos dos 3 anotadores marcaram a categoria.
#    Também comparamos os votos com uma Binomial(3, p): se os anotadores
#    marcassem de forma independente, P(k votos) = C(3,k) p^k (1-p)^(3-k).
cat = []
for c in CATEGORIAS:
    v = votos[c].fillna(0).astype(int).clip(0, 3)
    obs = np.bincount(v, minlength=4)
    p_marca = v.sum() / (3 * len(v))
    esp = stats.binom.pmf(range(4), 3, p_marca) * len(v)
    kappa = fleiss_kappa(np.column_stack([v, 3 - v]))
    cat.append({"categoria": NOMES_PT[c], "com_voto": int((v > 0).sum()),
                "unanimes_3": int(obs[3]), "unanimes_esperado_indep": float(esp[3]),
                "kappa_fleiss": float(kappa)})
res["categorias"] = cat

dfc = pd.DataFrame(cat).sort_values("com_voto", ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(data=dfc, x="com_voto", y="categoria", ax=axs[0], color=sns.color_palette()[0])
axs[0].set(xlabel="tweets com pelo menos 1 voto", ylabel="", title="Frequência das categorias")
sns.barplot(data=dfc, x="kappa_fleiss", y="categoria", ax=axs[1], color=sns.color_palette()[2])
axs[1].axvline(0.4, ls="--", c="gray")
axs[1].text(0.405, 5.45, "fraca | moderada\n(Landis e Koch)", fontsize=8, color="0.35", va="bottom")
axs[1].set(xlabel="kappa de Fleiss (3 anotadores)", ylabel="",
           title="Concordância entre anotadores")
fig.tight_layout()
fig.savefig(FIGURAS / "fig03_categorias_concordancia.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Figura 11: se os 3 anotadores marcassem cada um ao acaso (independentes), a
#    unanimidade esperada seria N p^3. O observado fica muito acima: o rótulo tem sinal.
fig, ax = plt.subplots(figsize=(8, 4))
dfu = pd.DataFrame(cat).melt("categoria", ["unanimes_3", "unanimes_esperado_indep"],
                             var_name="tipo", value_name="tweets")
dfu["tipo"] = dfu["tipo"].map({"unanimes_3": "observado na base",
                               "unanimes_esperado_indep": "esperado se marcassem ao acaso (N·p³)"})
sns.barplot(data=dfu, x="categoria", y="tweets", hue="tipo", ax=ax)
ax.set_yscale("log")
ax.set(xlabel="", ylabel="tweets unânimes (3 de 3), escala log",
       title="Unanimidade dos anotadores: observada x modelo binomial")
ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
fig.savefig(FIGURAS / "fig11_unanimidade_binomial.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 6. Por que esta base: margem de erro de uma métrica perto de 0,76 com o
#    tamanho do teste de cada candidata (20% de cada base, quando não há divisão oficial).
p0 = 0.76
res["planejamento"] = {
    nome: {"n_teste": n, "margem_95": float(1.96 * np.sqrt(p0 * (1 - p0) / n))}
    for nome, n in [("ToLD-Br", 2100), ("Fake.br", 1440), ("HateBR", 1400)]
}

salvar_json(res, "exploracao.json")
print(pd.DataFrame(linhas).to_string(index=False))
print(f"qui² = {chi2:.3f}, p = {p:.3f}")
print("vazamento:", res["vazamento"])
print("comprimento:", {k: round(v, 4) for k, v in res["comprimento"].items()})
print("tokens:", res["tokens"])
print(dfc.to_string(index=False))
print("planejamento:", res["planejamento"])
