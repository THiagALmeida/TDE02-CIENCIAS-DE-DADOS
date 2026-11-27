# Problematização e cálculos

Este documento explica o problema que o trabalho ataca e mostra, conta por conta, como cada cálculo ajudou a entendê-lo e a resolvê-lo. O [README](README.md) traz só o resumo dos resultados e as instruções para rodar o projeto. Todos os números daqui saem dos arquivos em `resultados/` e podem ser conferidos rodando os scripts.

## 1. A problematização

### 1.1 O problema na sociedade

Insultos, obscenidades, homofobia, racismo, misoginia e xenofobia aparecem todos os dias nas redes sociais. Esses comentários afastam pessoas do debate público e atingem com mais força os grupos que já são alvo de discriminação. No Brasil, injúria racial e discriminação por raça, cor, etnia, religião ou procedência são crimes (Lei 7.716/1989, alterada pela Lei 14.532/2023).

O volume torna a moderação só por pessoas inviável: uma rede grande recebe milhões de publicações por dia. Por isso as plataformas usam classificadores automáticos para fazer a **triagem**, ou seja, decidir o que um moderador humano precisa olhar primeiro. Em inglês há muitos modelos e bases para isso. Em português há bem menos, e um modelo treinado em inglês não entende gírias, palavrões e contextos brasileiros.

### 1.2 Por que é difícil para uma máquina

1. **O palavrão nem sempre é ofensa.** "Que golaço do caralho" é elogio. "Seu jogo foi uma merda" critica o jogo, não a pessoa. Um modelo que só conta palavras confunde os dois casos.
2. **A ofensa nem sempre tem palavrão.** Ironia, estereótipo e comparação ("volta pro teu país") ferem sem usar nenhuma palavra proibida.
3. **Nem as pessoas concordam.** O que é tóxico depende de quem lê. Se três anotadores discordam, o rótulo "correto" já tem ruído, e nenhum modelo pode ser melhor que o próprio rótulo.
4. **As formas mais graves são as mais raras.** Racismo e xenofobia aparecem em menos de 1% dos tweets da base. Com poucos exemplos, o modelo aprende pouco sobre eles.
5. **Os dois tipos de erro custam caro.** Um falso positivo marca como tóxico um comentário legítimo, o que pode virar censura. Um falso negativo deixa passar uma ofensa real. Por isso medimos precisão e revocação separadamente, e não só a acurácia.

### 1.3 A pergunta e as hipóteses

**Pergunta principal:** um Transformer pré-treinado em português (BERTimbau), ajustado com cerca de 17 mil tweets rotulados, reconhece toxicidade melhor que um modelo clássico que só conta palavras (TF-IDF com regressão logística)? E onde ele ainda falha?

- **H₀ (hipótese nula):** os dois modelos têm o mesmo desempenho, e a diferença observada é acaso da amostra de teste.
- **H₁:** o BERTimbau é melhor, porque usa o contexto da frase inteira.

Cada dificuldade da seção 1.2 virou uma pergunta menor, e cada pergunta foi respondida com um cálculo:

| Pergunta | Cálculo usado | Seção |
|---|---|---|
| Qual base dá uma conclusão mais confiável? | margem de erro de uma proporção | 2 |
| As divisões treino, validação e teste são comparáveis? | IC de Wilson e qui-quadrado | 3.1 |
| O modelo pode "colar" pelo tamanho do texto? | Mann-Whitney e tamanho de efeito | 3.2 |
| Quanto ruído tem o rótulo? | kappa de Fleiss e modelo binomial | 3.3 |
| Como cada modelo decide? | TF-IDF, sigmoide, atenção, entropia cruzada | 4 |
| Qual é melhor, e por quanto? | matriz de confusão, F1 macro, ROC-AUC | 5 |
| A diferença é real ou é sorte? | bootstrap pareado e McNemar | 6 |
| Em quais casos ele falha? | revocação por grupo com IC de Wilson | 7 |
| O resultado se repete? | sementes, IC t, ensemble | 8.1 e 8.2 |
| Dá para confiar na probabilidade? | ECE e *temperature scaling* | 8.4 |
| Anotar mais tweets resolveria? | curva de aprendizado (lei de potência) | 8.5 |

## 2. Escolher a base: a margem de erro

Toda métrica medida no teste é uma estimativa e tem uma margem de erro. Para uma proporção p medida em n exemplos, com 95% de confiança (z = 1,96):

$$E = z_{0,975}\sqrt{\frac{p(1-p)}{n}}$$

Usamos p = 0,76, o F1 publicado para o ToLD-Br, e o tamanho do teste de cada base candidata. Nas bases sem divisão oficial, contamos 20% delas como teste.

$$E_{\text{ToLD-Br}} = 1{,}96\sqrt{\frac{0{,}76 \times 0{,}24}{2100}} = 1{,}96 \times 0{,}00932 = 0{,}0183$$

| Base | Tamanho | Licença | Divisão oficial | Teste (n) | Margem de erro (95%) |
|---|---|---|---|---|---|
| **ToLD-Br** (Leite et al., 2020) | 21.000 tweets | CC BY-SA 4.0 | sim | 2.100 | **±1,83 pp** |
| Fake.br (Santos et al., 2018) | 7.200 notícias | não localizada | não | 1.440 | ±2,21 pp |
| HateBR (Vargas et al., 2022) | 7.000 comentários | só uso acadêmico | não | 1.400 | ±2,24 pp |

O ToLD-Br ganhou por três motivos: tem a menor margem, tem licença aberta, e já vem com a divisão oficial. Essa divisão impede que alguém escolha o teste depois de ver o resultado.

## 3. Entender os dados antes de treinar

### 3.1 As divisões são comparáveis? (Wilson e qui-quadrado)

Um tweet conta como **tóxico** quando pelo menos 1 dos 3 anotadores o marcou em alguma categoria.

Para a proporção de tóxicos usamos o intervalo de Wilson. Ele funciona melhor que o intervalo normal quando p está longe de 0,5 ou quando n é pequeno:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

**Exemplo com o teste.** São 972 tóxicos em 2.100 tweets, então p̂ = 0,4629.

- Centro: (0,4629 + 1,96²/4200) / (1 + 1,96²/2100) = 0,4638 / 1,00183 = 0,4629.
- Meia-largura: 1,96 · √(0,4629 · 0,5371/2100 + 1,96²/(4 · 2100²)) / 1,00183 = 0,0213.
- Resultado: **[0,442; 0,484]**.

| Divisão | n | Tóxicos | Proporção | IC 95% |
|---|---|---|---|---|
| treino | 16.800 | 7.375 | 43,9% | 43,1% a 44,7% |
| validação | 2.100 | 908 | 43,2% | 41,1% a 45,4% |
| teste | 2.100 | 972 | 46,3% | 44,2% a 48,4% |

**Qui-quadrado de homogeneidade.** H₀ diz que as três divisões têm a mesma proporção de tóxicos. Somando as três, a proporção global é 9.255/21.000 = 0,4407. Se H₀ for verdade, cada divisão teria n · 0,4407 tóxicos: 7.404 no treino e 925,5 na validação e no teste. A estatística soma o desvio relativo de cada célula:

$$\chi^2 = \sum \frac{(O - E)^2}{E} = \frac{29^2}{7404} + \frac{29^2}{9396} + \frac{17{,}5^2}{925{,}5} + \frac{17{,}5^2}{1174{,}5} + \frac{46{,}5^2}{925{,}5} + \frac{46{,}5^2}{1174{,}5} = 4{,}97$$

Com (3 − 1)(2 − 1) = 2 graus de liberdade, **p = 0,083**. Como p > 0,05, não rejeitamos H₀: as divisões são comparáveis.

As classes estão quase equilibradas (44% contra 56%). Mesmo assim, usamos o **F1 macro**, que dá peso igual às duas classes, para que um modelo não seja premiado por favorecer a classe maior.

![classes](figuras/fig01_classes.png)

### 3.2 O tamanho do texto denuncia a classe? (Mann-Whitney)

Se os tweets tóxicos fossem bem mais curtos ou mais longos, o modelo poderia acertar por esse atalho sem entender nada. O número de palavras não segue uma distribuição normal, então usamos o teste de Mann-Whitney, que compara as ordens (*ranks*) dos valores e não as médias.

- Tóxicos: n₁ = 7.375, mediana de 12 palavras.
- Não tóxicos: n₂ = 9.425, mediana de 12 palavras.
- U = 34.274.472,5 e **p = 0,12**.

O tamanho de efeito (correlação rank-bisserial) mostra quão grande é a diferença, e não só se ela existe:

$$r = 1 - \frac{2U}{n_1 n_2} = 1 - \frac{68{.}548{.}945}{69{.}509{.}375} = 0{,}014$$

O efeito é praticamente zero: o comprimento não denuncia a classe, e o modelo precisa olhar o conteúdo.

![comprimento](figuras/fig02_comprimento.png)

### 3.3 Quanto ruído tem o rótulo? (kappa de Fleiss e binomial)

Esta é a conta mais importante da problematização, porque mede a dificuldade 3 da seção 1.2. O kappa de Fleiss compara a concordância observada entre os anotadores (P̄) com a que se esperaria se eles marcassem ao acaso (P̄ₑ):

$$\kappa = \frac{\bar P - \bar P_e}{1 - \bar P_e}$$

O κ vale 1 quando todos concordam sempre e 0 quando concordam só por acaso. Na escala de Landis e Koch, 0,21 a 0,40 é concordância fraca e 0,41 a 0,60 é moderada.

| Categoria | Tweets com voto | Unânimes (3 de 3) | Esperado se independentes | κ |
|---|---|---|---|---|
| obscenidade | 6.652 | 612 | 75,9 | 0,26 |
| insulto | 4.385 | 517 | 26,1 | 0,36 |
| misoginia | 463 | 29 | 0,02 | 0,30 |
| homofobia | 344 | 74 | 0,02 | 0,54 |
| xenofobia | 151 | 15 | 0,001 | 0,34 |
| racismo | 138 | 6 | 0,0005 | 0,25 |

**Os anotadores marcam ao acaso?** Se cada um marcasse de forma independente com probabilidade p, o número de votos k por tweet seguiria uma Binomial(3, p):

$$P(k) = \binom{3}{k} p^k (1-p)^{3-k}, \qquad P(3) = p^3$$

Em "insulto", a proporção de votos é p = 0,107. A unanimidade esperada seria 21.000 · 0,107³ = **26 tweets**, mas a base tem **517**, quase 20 vezes mais. Os anotadores não marcam ao acaso: o rótulo carrega sinal. Ao mesmo tempo, o κ entre 0,25 e 0,54 mostra que há muito desacordo.

A figura abaixo mostra essa conta para as seis categorias. Ela usa escala logarítmica porque, nas categorias raras, o esperado ao acaso fica abaixo de 1 tweet, enquanto o observado passa de dezenas.

![unanimidade](figuras/fig11_unanimidade_binomial.png)

**O que isso significa para o problema:** o rótulo tem ruído, e esse ruído **limita o F1 máximo que qualquer modelo pode atingir**. A seção 7 confirma isso com os erros do modelo.

![categorias](figuras/fig03_categorias_concordancia.png)

### 3.4 Tamanho máximo e vazamento

- **Tokens.** O tokenizador do BERTimbau divide cada tweet em *tokens*: o percentil 95 é 74 e o percentil 99 é 100. Um máximo de 128 tokens cobre 99,8% dos tweets sem cortar texto.
- **Vazamento.** 30 textos do teste também aparecem no treino (tweets idênticos). A seção 6 refaz a conta sem eles.

## 4. Como cada modelo decide

### 4.1 Baseline: TF-IDF e regressão logística

Cada tweet vira um vetor de pesos de palavras e de pares de palavras. O peso de um termo t no documento d é:

$$\text{tfidf}(t,d) = (1 + \ln \text{tf}_{t,d}) \cdot \left(\ln\frac{1+N}{1+\text{df}_t} + 1\right)$$

- tf é quantas vezes o termo aparece no tweet; o logaritmo (*sublinear*) evita que uma palavra repetida domine.
- df é em quantos tweets o termo aparece; termos que aparecem em quase todos os tweets ("de", "que") recebem peso baixo.
- N é o total de tweets de treino.

A regressão logística transforma a soma ponderada em probabilidade com a sigmoide:

$$P(\text{tóxico}\mid x) = \sigma(w^\top x + b) = \frac{1}{1+e^{-(w^\top x+b)}}$$

O parâmetro de regularização C foi escolhido na validação, entre 0,25 e 8: o melhor foi C = 4 (F1 de 0,736), com um vocabulário de 31.999 termos.

**Limite do modelo:** a ordem e o contexto das palavras se perdem. "Merda" pesa igual em "o jogo foi uma merda" e em "você é uma merda". Esse é o problema 1 da seção 1.2.

### 4.2 Rede neural profunda: BERTimbau

O BERTimbau (`neuralmind/bert-base-portuguese-cased`, cerca de 110 milhões de parâmetros) é um modelo de linguagem Transformer pré-treinado com textos em português. Treinar um modelo assim do zero seria inviável em 4 dias numa RTX 3060. Por isso fizemos *fine-tuning*: o modelo recebe uma camada de classificação no topo, e todos os pesos são ajustados com os tweets rotulados.

O centro do Transformer é a **atenção**. Cada palavra é comparada com todas as outras, e o resultado diz quanto cada uma deve pesar:

$$\text{Atenção}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- Q (consulta), K (chave) e V (valor) são projeções lineares dos vetores das palavras.
- O produto QKᵀ mede a afinidade entre cada par de palavras.
- A divisão por √dₖ (dₖ = 64) evita que o softmax sature.
- O softmax transforma as afinidades em pesos que somam 1.

É assim que "merda" ganha um sentido diferente ao lado de "jogo" ou ao lado de "você". O vetor do token especial `[CLS]` resume a frase, passa por uma camada linear e por um softmax, e o resultado é a probabilidade das duas classes.

O treino minimiza a entropia cruzada com o otimizador AdamW:

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \ln \hat p_i + (1-y_i)\ln(1-\hat p_i)\right]$$

A perda pune muito quem erra com confiança. Se o tweet é tóxico (y = 1) e o modelo diz p̂ = 0,1, a perda é −ln 0,1 = 2,30. Se o modelo diz p̂ = 0,9, a perda é só −ln 0,9 = 0,105.

**Hiperparâmetros da versão 1:** taxa de aprendizado de 2 × 10⁻⁵, lote de 16, 3 épocas, aquecimento em 10% dos passos, máximo de 128 tokens, fp16 e semente 42. A melhor época, escolhida pela validação, foi a 2ª (F1 de 0,771). Na 3ª, a perda de validação subiu de 0,486 para 0,532, sinal de sobreajuste (o modelo começa a decorar o treino).

![treino](figuras/fig06_treino.png)

## 5. Medir: da matriz de confusão ao F1 macro

A matriz de confusão do BERTimbau (v1) no teste, com 972 tóxicos e 1.128 não tóxicos:

| | previsto tóxico | previsto não tóxico |
|---|---|---|
| **tóxico** | VP = 761 | FN = 211 |
| **não tóxico** | FP = 279 | VN = 849 |

Para a classe tóxica:

- Precisão: P = VP/(VP + FP) = 761/1.040 = **0,732**. De cada 100 tweets marcados, 73 eram tóxicos.
- Revocação: R = VP/(VP + FN) = 761/972 = **0,783**. O modelo encontrou 78% dos tóxicos.
- F1 = 2PR/(P + R) = 2 · 0,732 · 0,783 / 1,515 = **0,756**.

Para a classe não tóxica, a precisão é 849/1.060 = 0,801 e a revocação é 849/1.128 = 0,753, o que dá F1 = 0,776.

$$F_1^{\text{macro}} = \frac{0{,}756 + 0{,}776}{2} = 0{,}766$$

Outras duas medidas aparecem nas tabelas de resultados:

- **ROC-AUC:** a chance de um tweet tóxico sorteado receber probabilidade maior que um não tóxico sorteado. Vale 0,5 para um sorteio e 1 para um modelo perfeito. O BERTimbau teve 0,858 e o TF-IDF teve 0,807.
- **Brier:** o erro quadrático médio da probabilidade, (1/n)·Σ(p̂ᵢ − yᵢ)². Quanto menor, melhor. O BERTimbau teve 0,159 e o TF-IDF teve 0,180.

![matrizes](figuras/fig04_matrizes_confusao.png) ![roc](figuras/fig05_roc.png)

## 6. A diferença é real? Testando H₀

### 6.1 Bootstrap pareado

O teste tem só 2.100 tweets: outra amostra de 2.100 daria números um pouco diferentes. O bootstrap simula essas outras amostras sem precisar de dados novos:

1. Sorteie, com reposição, 2.100 índices do teste.
2. Calcule o F1 macro dos dois modelos **nos mesmos tweets sorteados** (por isso o bootstrap é "pareado") e guarde a diferença.
3. Repita 2.000 vezes.
4. O IC 95% vai do percentil 2,5 ao percentil 97,5 das diferenças.

Resultado: a diferença BERTimbau − TF-IDF ficou entre **+0,031 e +0,069**, e em nenhuma das 2.000 repetições ela foi menor ou igual a zero.

### 6.2 Teste de McNemar

Os dois modelos classificam os mesmos tweets. O McNemar olha só os casos em que eles discordam:

- b = 259 tweets em que o BERTimbau acerta e o TF-IDF erra;
- c = 161 tweets em que acontece o contrário.

Se H₀ for verdade, b e c deveriam ser parecidos. Com a correção de continuidade:

$$\chi^2 = \frac{(|b-c|-1)^2}{b+c} = \frac{(259-161-1)^2}{259+161} = \frac{97^2}{420} = 22{,}4$$

Com 1 grau de liberdade, **p = 2,2 × 10⁻⁶**. Rejeitamos H₀: o BERTimbau é melhor e a diferença não é acaso.

### 6.3 Checagens

- **Sem os 30 tweets duplicados** (n = 2.070), o F1 macro foi de 0,768 para o BERTimbau e 0,717 para o TF-IDF. A conclusão não muda.
- **Comparação com o artigo.** Leite et al. (2020) relatam 0,76 de F1 macro com BERT monolíngue. Esse valor cai dentro do nosso IC (0,749 a 0,784), então o pipeline reproduz o resultado publicado.

## 7. Onde o modelo falha: revocação por grupo

Calculamos a revocação separadamente para cada grupo de tweets tóxicos do teste, com o IC de Wilson:

| Grupo de tweets tóxicos no teste | n | Revocação | IC 95% |
|---|---|---|---|
| marcado por 1 dos 3 anotadores | 547 | 0,70 | 0,66 a 0,74 |
| marcado por 2 dos 3 | 297 | 0,86 | 0,82 a 0,90 |
| marcado pelos 3 | 127 | **0,96** | 0,91 a 0,98 |
| obscenidade | 697 | 0,84 | |
| insulto | 444 | 0,81 | |
| misoginia | 44 | 0,82 | |
| homofobia | 35 | 0,74 | |
| racismo | 17 | 0,47 | 0,26 a 0,69 |
| xenofobia | 19 | 0,37 | 0,19 a 0,59 |

**Exemplo com racismo:** o modelo encontrou 8 dos 17 tweets, ou seja, p̂ = 0,47. Com n = 17, o termo z²/n = 0,226 pesa muito, e o intervalo de Wilson vai de 0,26 a 0,69. Com tão poucos casos, não dá nem para afirmar se o modelo acerta mais ou menos da metade.

![grupos](figuras/fig07_revocacao_grupos.png)

As contas confirmam duas dificuldades da seção 1.2:

- **Dificuldade 3 (o rótulo tem ruído).** A revocação sobe de 70% para 96% conforme cresce o consenso dos anotadores. Os erros se concentram nos casos ambíguos, em que só 1 anotador viu toxicidade, e não nos casos claros.
- **Dificuldade 4 (as formas graves são raras).** Racismo e xenofobia têm 138 e 151 tweets na base inteira, e o modelo detecta menos da metade deles.

## 8. O resultado se sustenta? (versão 2)

### 8.1 Busca da taxa de aprendizado

Treinamos com 4 taxas, até 4 épocas cada, e guardamos a melhor época pela validação:

| Taxa | 1 × 10⁻⁵ | 2 × 10⁻⁵ | 3 × 10⁻⁵ | 5 × 10⁻⁵ |
|---|---|---|---|---|
| F1 macro na validação | 0,770 | **0,772** | 0,771 | 0,771 |

A diferença entre a melhor e a pior taxa é de 0,002, então o resultado não depende de um ajuste fino. O BERTimbau Large (335 milhões de parâmetros) também foi tentado, mas o treino não coube na memória do computador e ficou de fora.

### 8.2 Sementes e intervalo t

A semente controla a inicialização da camada final e a ordem dos lotes. Repetimos a melhor configuração com 3 sementes:

| Semente | F1 validação | F1 teste |
|---|---|---|
| 42 | 0,772 | 0,758 |
| 7 | 0,771 | 0,779 |
| 2026 | 0,767 | 0,776 |
| **média ± desvio** | 0,770 ± 0,002 | 0,771 ± 0,011 |

Com só 3 valores, o intervalo da média usa a distribuição t de Student com n − 1 = 2 graus de liberdade, cujo valor crítico é t = 4,30, bem maior que o 1,96 da normal:

$$\bar x \pm t_{0,975;\,2}\,\frac{s}{\sqrt{n}} = 0{,}771 \pm 4{,}30 \cdot \frac{0{,}011}{\sqrt 3} = 0{,}771 \pm 0{,}027 = [0{,}744;\ 0{,}798]$$

**Leitura:** só a troca de semente move o F1 de teste em 2 pontos. Um único treino pode, por sorte, parecer melhor ou pior do que é.

### 8.3 Ensemble e limiar

O sistema final faz a média das probabilidades dos três modelos:

$$\bar p(x) = \frac{1}{3}\sum_{s \in \{42,\,7,\,2026\}} p_s(x)$$

Os erros que dependem da semente tendem a se compensar.

**Limiar.** Testamos limiares de 0,20 a 0,80 na validação. O melhor foi 0,56 (F1 de 0,779, contra 0,771 com 0,5). No teste, porém, o limiar 0,5 teria dado 0,775, e o 0,56 deu 0,773. O ganho da validação não se repetiu: era ruído da amostra.

![busca e sementes](figuras/fig08_busca_sementes.png)

### 8.4 Calibração: dá para confiar na probabilidade?

Para a triagem, a probabilidade importa: um moderador quer saber se "0,8" quer dizer de fato 80% de chance. O erro de calibração esperado (ECE) separa as previsões em 10 faixas Bₖ e compara a confiança média com o acerto real em cada uma:

$$\text{ECE} = \sum_{k=1}^{10}\frac{|B_k|}{n}\,\left|\,\text{acerto}(B_k) - \text{confiança}(B_k)\right|$$

O BERTimbau saiu confiante demais: ECE = 0,113. O *temperature scaling* divide os logits z por uma temperatura T antes do softmax:

$$p = \text{softmax}(z / T)$$

O valor de T foi escolhido na validação minimizando a log-verossimilhança negativa, −(1/n)·Σ ln p(yᵢ). Com **T = 1,96**, o ECE no teste caiu para **0,043**, e a log-perda caiu de 0,582 para 0,478. Como T > 1, as probabilidades ficam menos extremas, mas a ordem entre elas não muda, e as decisões no limiar 0,5 continuam as mesmas.

![calibração](figuras/fig10_calibracao.png)

### 8.5 Curva de aprendizado: anotar mais tweets resolveria?

Treinamos com 10%, 25%, 50% e 100% do treino, em amostras estratificadas, e ajustamos uma lei de potência por mínimos quadrados (`scipy.optimize.curve_fit`):

$$F_1(n) = a - b\,n^{-c} \quad\Rightarrow\quad F_1(n) = 0{,}911 - 0{,}35\,n^{-0{,}095}$$

| Tweets de treino | 1.680 | 4.200 | 8.400 | 16.800 |
|---|---|---|---|---|
| F1 na validação | 0,739 | 0,751 | 0,766 | 0,772 |

Com o dobro de dados: F₁(33.600) = 0,911 − 0,35 · 33.600^(−0,095) = **0,781**, só +1 ponto. O expoente c = 0,095 é pequeno, então cada tweet a mais rende cada vez menos. A assíntota a = 0,911 é uma extrapolação feita com 4 pontos e não deve ser lida como o teto real.

![curva](figuras/fig09_curva_aprendizado.png)

### 8.6 O sistema final contra os outros

Pelo mesmo bootstrap e o mesmo McNemar da seção 6:

- **Ensemble contra o TF-IDF:** diferença de +0,037 a +0,076. O McNemar fica (|271 − 159| − 1)²/430 = 111²/430 = 28,7, com **p = 8,7 × 10⁻⁸**. A diferença é significativa.
- **Ensemble contra a v1:** diferença de −0,006 a +0,019. O McNemar fica (|98 − 84| − 1)²/182 = 13²/182 = 0,93, com **p = 0,34**. A diferença não é significativa.

Na figura, os intervalos da v1 e do ensemble se sobrepõem quase inteiros, e os dois ficam separados do TF-IDF. As curvas ROC dos dois BERTimbau praticamente coincidem. A linha pontilhada marca o 0,76 do artigo.

![sistema final](figuras/fig12_sistema_final.png)

## 9. O que as contas respondem

Voltando à pergunta da seção 1.3:

1. **H₀ é rejeitada.** O BERTimbau é melhor que o modelo que conta palavras: 0,766 contra 0,717 de F1 macro, com p = 2,2 × 10⁻⁶. O maior ganho está na revocação (78% contra 66%), o que confirma que o contexto da frase resolve parte do problema 1 (o palavrão que não é ofensa) e do problema 2 (a ofensa sem palavrão).
2. **O resultado é estável.** Ele se repete entre sementes (0,771 ± 0,011), não depende da taxa de aprendizado e reproduz o artigo (0,76). O ensemble chega a 0,773, mas não é comprovadamente melhor que a v1.
3. **O limite está no rótulo, não na quantidade de dados.** O κ fica entre 0,25 e 0,54, a revocação vai de 70% a 96% conforme o consenso, e dobrar a base renderia só cerca de 1 ponto.

### Como isso ajuda a resolver o problema na prática

- **Usar o modelo para triagem, não para remoção automática.** Com precisão de 0,74, cerca de 1 em cada 4 tweets marcados é falso positivo. Removê-los sem revisão seria censura.
- **Usar a probabilidade calibrada como fila de prioridade.** Depois do *temperature scaling*, o moderador pode revisar primeiro o que tem probabilidade alta, sabendo que o número significa o que diz.
- **Investir em rótulos, não em volume.** O ganho maior viria de diretrizes de anotação mais claras e de mais anotadores por tweet, o que reduz o ruído medido pelo κ.
- **Anotar de propósito as formas raras.** Racismo e xenofobia precisam de exemplos dirigidos. Mais tweets aleatórios não resolvem, porque eles continuariam raros na amostra.

## Referências

AGRESTI, A.; COULL, B. A. Approximate is better than "exact" for interval estimation of binomial proportions. The American Statistician, v. 52, n. 2, p. 119-126, 1998.

BRASIL. Lei nº 14.532, de 11 de janeiro de 2023. Altera a Lei nº 7.716/1989 para tipificar como crime de racismo a injúria racial. Diário Oficial da União, Brasília, 2023.

EFRON, B.; TIBSHIRANI, R. J. An Introduction to the Bootstrap. New York: Chapman & Hall, 1993.

FLEISS, J. L. Measuring nominal scale agreement among many raters. Psychological Bulletin, v. 76, n. 5, p. 378-382, 1971.

GUO, C. et al. On calibration of modern neural networks. In: ICML, 2017.

LANDIS, J. R.; KOCH, G. G. The measurement of observer agreement for categorical data. Biometrics, v. 33, n. 1, p. 159-174, 1977.

LEITE, J. A. et al. Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis. In: AACL-IJCNLP, 2020. p. 914-924.

McNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, v. 12, n. 2, p. 153-157, 1947.

SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: BRACIS, 2020.

VASWANI, A. et al. Attention is all you need. In: NeurIPS, 2017.
