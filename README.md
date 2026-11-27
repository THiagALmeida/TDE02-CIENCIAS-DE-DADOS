# Detecção de toxicidade em tweets em português

TDE02 de Fundamentos de Ciência de Dados (ADS, UniFacema). Treinamos uma rede neural profunda, o Transformer **BERTimbau**, para reconhecer comentários tóxicos em tweets em português. Comparamos o resultado com um modelo clássico (TF-IDF com regressão logística) e com o resultado publicado pelos autores da base.

**Resultado principal:** o sistema final, que junta 3 BERTimbau treinados com sementes diferentes, chegou a **F1 macro de 0,773** no teste (IC 95% de 0,755 a 0,790). O modelo clássico ficou em 0,717, e a diferença é estatisticamente significativa. O valor do artigo original (0,76) está dentro do nosso intervalo.

> A problematização e todos os cálculos, passo a passo, estão em **[PROBLEMATIZACAO.md](PROBLEMATIZACAO.md)**: por que o problema é difícil, por que escolhemos esta base, a estatística dos dados, a matemática dos modelos, os testes de significância, a calibração e a curva de aprendizado.
>
> A comparação entre os testes estatísticos (por que cada um foi escolhido, que alternativa daria resultado errado e como cada parâmetro foi resolvido) está em **[TESTES.md](TESTES.md)**.

## O problema em uma frase

Moderar comentários tóxicos à mão é inviável no volume das redes, e em português há poucos modelos para isso. Perguntamos se um Transformer pré-treinado em português reconhece toxicidade melhor que um modelo que só conta palavras, e onde ele ainda falha.

## Dados

- **Base:** ToLD-Br (Leite et al., 2020), com 21.000 tweets em português e licença CC BY-SA 4.0. Os arquivos são baixados do repositório oficial e conferidos por SHA-256.
- **Rótulo:** um tweet é tóxico quando pelo menos 1 dos 3 anotadores o marcou em alguma categoria (insulto, obscenidade, homofobia, racismo, misoginia, xenofobia).
- **Divisão oficial:** 16.800 tweets de treino, 2.100 de validação e 2.100 de teste. Cerca de 44% dos tweets são tóxicos.

## Modelos

| | Baseline | Rede neural profunda |
|---|---|---|
| Modelo | TF-IDF (palavras e pares de palavras) + regressão logística | BERTimbau base (`neuralmind/bert-base-portuguese-cased`, cerca de 110 milhões de parâmetros) com *fine-tuning* |
| O que enxerga | quais palavras aparecem | o contexto de cada palavra na frase (atenção) |
| Ajuste | C = 4, escolhido na validação | taxa 2 × 10⁻⁵, lote 16, até 4 épocas, 3 sementes, ensemble |

## Resultados no teste (2.100 tweets, avaliados uma única vez)

| Métrica | TF-IDF | BERTimbau (v1) | Ensemble (v2, final) |
|---|---|---|---|
| F1 macro | 0,717 | 0,766 | **0,773** |
| IC 95% (bootstrap) | 0,697 a 0,735 | 0,749 a 0,784 | 0,755 a 0,790 |
| Precisão (tóxico) | 0,715 | 0,732 | **0,738** |
| Revocação (tóxico) | 0,657 | 0,783 | **0,790** |
| ROC-AUC | 0,807 | 0,858 | **0,861** |

- **BERTimbau contra TF-IDF:** McNemar com p = 2,2 × 10⁻⁶ (v1) e p = 8,7 × 10⁻⁸ (ensemble). A diferença é real.
- **Ensemble contra v1:** p = 0,34. A diferença não é significativa: a v2 confirma a v1, mas não é comprovadamente melhor.

![sistema final](figuras/fig12_sistema_final.png)

**Onde o modelo erra.** A revocação vai de 70% nos tweets que só 1 anotador marcou a 96% nos que os 3 marcaram. Racismo (0,47, n = 17) e xenofobia (0,37, n = 19) são mal detectados. Os 40 erros mais confiantes estão em `resultados/erros_bertimbau.csv`.

![grupos](figuras/fig07_revocacao_grupos.png)

## Conclusões

1. O BERTimbau superou o modelo clássico em 5 a 6 pontos de F1 macro, com significância estatística. O ganho maior foi na revocação: o modelo encontrou 79% dos tweets tóxicos, contra 66% do TF-IDF. O contexto da frase importa, e não só as palavras soltas.
2. O resultado é estável e reproduzível: ele se repete com 3 sementes (0,771 ± 0,011), quase não depende da taxa de aprendizado e reproduz o artigo original (0,76).
3. O limite vem do próprio rótulo. A concordância entre anotadores é de fraca a moderada (kappa de 0,25 a 0,54), e dobrar a base renderia só cerca de 1 ponto. Para melhorar, o caminho são rótulos mais consistentes e exemplos dirigidos das categorias raras.
4. Depois da calibração, as probabilidades significam o que dizem (o ECE cai de 0,113 para 0,043) e podem servir de fila de prioridade na moderação.
5. **Limitações:**
   - racismo e xenofobia são mal detectados;
   - os tweets são de 2019, e a linguagem muda;
   - o `@user` esconde menções, mas o texto ainda pode ser achado numa busca;
   - o BERTimbau Large não coube na memória do computador usado;
   - o modelo serve para triagem com revisão humana, e não para remover conteúdo sozinho.

## Como rodar

```powershell
uv sync                                     # instala as versões exatas (Python 3.12, PyTorch 2.15 + CUDA 13.2)
.venv\Scripts\python 01_exploracao.py       # estatística dos dados -> figuras 1 a 3 e 11
.venv\Scripts\python 02_baseline.py         # TF-IDF + regressão logística
.venv\Scripts\python 03_bertimbau.py        # fine-tuning (cerca de 5 min numa RTX 3060)
.venv\Scripts\python 04_avaliacao.py        # comparação estatística -> figuras 4 a 7
.venv\Scripts\python 05_experimentos.py     # busca de lr, 3 sementes, curva de aprendizado (cerca de 45 min)
.venv\Scripts\python 06_analise_final.py    # ensemble, limiar, calibração, testes -> figuras 8 a 10 e 12
.venv\Scripts\python prever.py "uma frase"  # classifica frases com o modelo treinado
```

Os números de cada etapa ficam em `resultados/*.json`. Os pesos (`modelo/` e `modelos/`) não vão para o repositório. O `05_experimentos.py` é retomável: pula o que já tem resultado em `resultados/exp/` e, no fim, copia para `modelo/` o vencedor da validação, que é o modelo usado pelo `prever.py`.

## Referências

DEVLIN, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In: NAACL, 2019.

LEITE, J. A. et al. Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis. In: AACL-IJCNLP, 2020. p. 914-924. Disponível em: https://aclanthology.org/2020.aacl-main.91.

SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: BRACIS, 2020.

VASWANI, A. et al. Attention is all you need. In: NeurIPS, 2017.

As referências estatísticas (Wilson, Fleiss, McNemar, bootstrap, calibração) estão em [PROBLEMATIZACAO.md](PROBLEMATIZACAO.md).

Base de dados: ToLD-Br, licença CC BY-SA 4.0 (https://github.com/joaoaleite/ToLD-Br). Os modelos derivados da base seguem a mesma licença (CC BY-SA 4.0).
