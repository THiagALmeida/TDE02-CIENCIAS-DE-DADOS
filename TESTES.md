# Testes estatísticos: comparação e solução

Este documento compara os testes estatísticos usados no trabalho. Para cada um ele mostra:

- qual pergunta o teste responde;
- quais parâmetros matemáticos entram na conta;
- qual foi o resultado;
- por que escolhemos esse teste e não outro.

Para tornar a comparação concreta, rodamos também os testes alternativos (os que **não** usamos) sobre os mesmos dados. Assim dá para ver o que mudaria com a escolha errada.

A problematização e o passo a passo completo de cada conta estão em [PROBLEMATIZACAO.md](PROBLEMATIZACAO.md). Todos os números saem de `resultados/` e dos scripts do projeto.

## 1. Visão geral

| # | Teste | Pergunta | Tipo de dado | Hipótese nula (H₀) | Parâmetros | Resultado | Decisão |
|---|---|---|---|---|---|---|---|
| 2 | Intervalo de Wilson | Qual a faixa plausível de uma proporção? | contagem (k de n) | não testa H₀; é um intervalo | k, n, z = 1,96 | teste: 0,442 a 0,484 | intervalo usado em todas as proporções |
| 3 | Qui-quadrado de homogeneidade | As 3 divisões têm a mesma proporção de tóxicos? | tabela 3 × 2 de contagens | as proporções são iguais | O, E, gl = 2 | χ² = 4,97; p = 0,083 | não rejeita H₀ |
| 4 | Mann-Whitney U | Tóxicos e não tóxicos têm o mesmo tamanho? | numérico, assimétrico, 2 grupos independentes | as distribuições são iguais | U, n₁, n₂, r | p = 0,12; r = 0,014 | não rejeita H₀; efeito nulo |
| 5 | Kappa de Fleiss + Binomial | Os anotadores concordam além do acaso? | votos de 3 anotadores | concordância só por acaso | P̄, P̄ₑ, p, N | κ = 0,25 a 0,54; 517 unânimes contra 26 | há sinal, mas com muito ruído |
| 6 | Bootstrap pareado | Qual a incerteza do F1 e da diferença de F1? | previsões dos 2 modelos nos mesmos tweets | diferença ≤ 0 | B = 2.000, n = 2.100, percentis | +0,031 a +0,069 | BERTimbau é melhor |
| 7 | McNemar | Os dois modelos erram na mesma proporção? | acerto ou erro pareado | b = c | b, c, gl = 1 | χ² = 22,4; p = 2,2 × 10⁻⁶ | rejeita H₀ |
| 8 | Intervalo t de Student | Qual a média do F1 entre sementes? | 3 medidas contínuas | não testa H₀; é um intervalo | x̄, s, n = 3, t = 4,30 | 0,744 a 0,798 | a semente move o F1 em 2 pontos |
| 9 | ECE + *temperature scaling* | A probabilidade prevista é confiável? | probabilidade e rótulo | não é teste de hipótese | 10 faixas, T | ECE de 0,113 para 0,043 | calibração corrigida com T = 1,96 |
| 10 | Lei de potência | Mais dados melhorariam o modelo? | F1 por tamanho de treino | não é teste de hipótese | a, b, c | +1 ponto ao dobrar a base | o limite está no rótulo |

## 2. Intervalo de Wilson contra o intervalo de Wald

**Pergunta:** dada uma proporção observada, por exemplo a revocação de racismo de 8/17, onde está o valor verdadeiro?

**Parâmetros:** k (sucessos), n (tamanho), p̂ = k/n e z = 1,96 (95% de confiança).

| | Wald (o "de livro") | Wilson (o que usamos) |
|---|---|---|
| Fórmula | p̂ ± z·√(p̂(1−p̂)/n) | (p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n) |
| Ideia | supõe que p̂ segue uma normal centrada nele mesmo | inverte o teste z: inclui todo p que não seria rejeitado |
| Quando falha | n pequeno, ou p perto de 0 ou de 1 | funciona bem nos dois casos |

**Comparação nos nossos dados:**

| Grupo | k/n | Wald | Wilson |
|---|---|---|---|
| tóxicos no teste | 972/2100 | 0,442 a 0,484 | 0,442 a 0,484 |
| racismo (revocação) | 8/17 | 0,233 a 0,708 | 0,262 a 0,690 |
| xenofobia (revocação) | 7/19 | 0,152 a 0,585 | 0,191 a 0,590 |
| consenso 3/3 (revocação) | 122/127 | 0,927 a 0,994 | 0,911 a 0,983 |

**Como foi solucionado:**

- Com n = 2.100, os dois intervalos coincidem, porque o termo de correção z²/n = 0,0018 quase não pesa.
- Com n = 17, o termo z²/n = 0,226 puxa o centro para 0,5 e corrige a assimetria.
- Perto de 1 (122/127), o Wald fica estreito demais e otimista: dá uma confiança que os dados não sustentam.

Por isso usamos Wilson em todas as proporções. Ele dá a resposta certa tanto nos grupos grandes quanto nos pequenos.

## 3. Qui-quadrado de homogeneidade

**Pergunta:** as divisões de treino, validação e teste vêm da mesma população, ou o teste é mais "fácil" ou mais "difícil"?

**Parâmetros:**

- O são as contagens observadas e E as esperadas sob H₀, com E = n · p̂_global e p̂_global = 9.255/21.000 = 0,4407.
- Graus de liberdade: gl = (linhas − 1)(colunas − 1) = (3 − 1)(2 − 1) = 2.

$$\chi^2 = \sum \frac{(O-E)^2}{E} = 4{,}97 \quad\Rightarrow\quad p = 0{,}083$$

| Alternativa | Quando serve | Por que não aqui |
|---|---|---|
| Teste exato de Fisher | tabela pequena, E < 5 em alguma célula | todas as células têm E > 900; o qui-quadrado já é exato o bastante |
| Teste z de duas proporções | só 2 grupos | temos 3 divisões; vários testes z inflariam o erro tipo I |
| Qui-quadrado (escolhido) | tabela r × c, contagens grandes | atende |

**Como foi solucionado:** p = 0,083 > 0,05, então não rejeitamos H₀. O tamanho do efeito confirma: V de Cramér = √(χ²/N) = √(4,97/21.000) = **0,015**, praticamente zero. O teste tem 46,3% de tóxicos contra 43,9% no treino, uma diferença pequena e compatível com o acaso. Mesmo assim, usamos o **F1 macro** para não depender da proporção exata das classes.

## 4. Mann-Whitney U contra o teste t

**Pergunta:** os tweets tóxicos são mais curtos ou mais longos? Se forem, o modelo poderia acertar só pelo tamanho.

**Parâmetros:**

- n₁ = 7.375 (tóxicos) e n₂ = 9.425 (não tóxicos).
- U é o número de pares (tóxico, não tóxico) em que o tóxico é maior.
- Tamanho de efeito: r = 1 − 2U/(n₁n₂).

| | Teste t de Welch | Mann-Whitney U (escolhido) |
|---|---|---|
| Compara | médias | ordens (*ranks*); na prática, se um grupo tende a ter valores maiores |
| Supõe | média com distribuição aproximadamente normal; é sensível a caudas longas | só que as observações são independentes |
| Médias e medianas | 15,4 contra 15,8 palavras | mediana de 12 contra 12 |
| p-valor | **0,046** | **0,12** |
| Tamanho de efeito | d de Cohen = −0,031 | r = 0,014 |

**Por que os dois discordam:** o número de palavras é muito assimétrico (assimetria = 1,44; o teste de normalidade dá p < 10⁻¹⁰⁰). Poucos tweets muito longos puxam a média, e com n = 16.800 qualquer diferença de 0,36 palavra vira "significativa" no teste t.

**Como foi solucionado:** usamos Mann-Whitney porque os dados não são normais, e olhamos o **tamanho de efeito**, não só o p-valor. Os dois tamanhos de efeito (d = −0,03 e r = 0,014) dizem a mesma coisa: a diferença é desprezível. Esta é uma lição do trabalho: com amostra grande, p < 0,05 não significa diferença importante.

## 5. Kappa de Fleiss e o modelo binomial

**Pergunta:** o rótulo é confiável? Quanto os 3 anotadores concordam além do que concordariam por sorte?

**Parâmetros:**

- P̄ é a concordância média observada (proporção de pares de anotadores que concordam em cada tweet).
- P̄ₑ é a concordância esperada ao acaso, calculada a partir da frequência geral de cada voto.
- No modelo binomial, p é a taxa de marcação de cada anotador e N = 21.000 tweets.

$$\kappa = \frac{\bar P - \bar P_e}{1 - \bar P_e} \qquad\qquad P(\text{3 votos}) = p^3$$

| Medida | O que mede | Limitação |
|---|---|---|
| Concordância percentual | quantas vezes concordam | infla quando uma classe domina: concordar em "não é racismo" é fácil |
| Kappa de Cohen | concordância além do acaso | só para 2 anotadores |
| **Kappa de Fleiss** (escolhido) | concordância além do acaso | funciona com 3 ou mais anotadores |
| **Binomial(3, p)** (complemento) | quantos unânimes haveria se cada um votasse ao acaso | supõe independência, que é justamente o que se quer refutar |

**Como foi solucionado:**

- O κ ficou entre 0,25 (racismo) e 0,54 (homofobia): concordância de fraca a moderada.
- A binomial mostra que, mesmo assim, o rótulo tem sinal. Em insulto, p = 0,107 e N·p³ = 21.000 × 0,107³ = 26 unânimes esperados; observamos **517**.
- As duas medidas juntas dizem: o rótulo não é aleatório, mas tem muito ruído, e esse ruído impõe um teto ao F1.

A seção 7 da problematização confirma isso: a revocação vai de 0,70 com 1 voto para 0,96 com 3 votos.

## 6. Bootstrap pareado contra a aproximação normal

**Pergunta:** o F1 do teste foi 0,766. Com outra amostra de 2.100 tweets, quanto ele poderia variar? E a diferença entre os modelos?

**Parâmetros:** B = 2.000 reamostragens, n = 2.100 tweets por reamostragem (com reposição), percentis 2,5 e 97,5, e semente 42.

| | Aproximação normal | Bootstrap pareado (escolhido) |
|---|---|---|
| Fórmula | F1 ± 1,96·√(F1(1−F1)/n) | percentis da distribuição de F1 reamostrado |
| Supõe | F1 é uma proporção simples | só que os tweets do teste são uma amostra da população |
| IC do F1 da v1 | 0,748 a 0,784 | 0,749 a 0,784 |
| Diferença entre modelos | exige a covariância entre os dois F1, que não tem fórmula simples | sai direto: em cada reamostragem calcula os dois F1 **nos mesmos tweets** |

**Como foi solucionado:**

- Neste caso os ICs quase coincidem, mas a aproximação normal só funcionou por sorte: o F1 macro é uma média harmônica de duas classes, não uma proporção simples.
- O ponto forte do bootstrap é a **diferença**. Como os dois modelos são avaliados nos mesmos tweets reamostrados, a dificuldade de cada tweet se cancela.
- Resultado: diferença de +0,031 a +0,069, e nenhuma das 2.000 reamostragens deu diferença ≤ 0 (p bootstrap < 0,0005).

## 7. McNemar contra o qui-quadrado comum

**Pergunta:** os dois modelos classificaram os mesmos 2.100 tweets. Um erra significativamente menos que o outro?

**Tabela de acertos** (v1 contra TF-IDF):

| | TF-IDF acerta | TF-IDF erra |
|---|---|---|
| **BERTimbau acerta** | 1.351 | b = 259 |
| **BERTimbau erra** | c = 161 | 329 |

**Parâmetros:** só b e c importam, porque os 1.351 + 329 tweets em que os modelos concordam não dizem nada sobre qual é melhor. Graus de liberdade: 1.

$$\chi^2 = \frac{(|b-c|-1)^2}{b+c} = \frac{97^2}{420} = 22{,}4$$

| Teste | Supõe | p-valor nos nossos dados | Está certo? |
|---|---|---|---|
| Qui-quadrado de independência (acertos × modelo) | amostras **independentes** | 6,1 × 10⁻⁴ | **não**: os tweets são os mesmos, as amostras são pareadas |
| McNemar sem correção | pareado, aproximação χ² | 1,7 × 10⁻⁶ | sim, um pouco otimista |
| **McNemar com correção** (escolhido) | pareado, correção de continuidade | **2,2 × 10⁻⁶** | sim, conservador |
| McNemar exato (binomial em b de b + c) | pareado, sem aproximação | 2,0 × 10⁻⁶ | sim; útil quando b + c < 25 |

**Como foi solucionado:**

- O qui-quadrado comum trata as duas colunas como pessoas diferentes e ignora o pareamento. Aqui ele subestimou a evidência em cerca de 300 vezes (6 × 10⁻⁴ contra 2 × 10⁻⁶).
- As três versões do McNemar concordam, o que mostra que a conclusão não depende de uma aproximação.
- Comparando o ensemble com a v1, o mesmo teste deu b = 98, c = 84 e p = 0,34. Aqui o teste serviu para **impedir** uma conclusão errada: a v2 não é comprovadamente melhor.

## 8. Intervalo t contra o intervalo z

**Pergunta:** treinamos o mesmo modelo com 3 sementes. Qual é o F1 médio "verdadeiro" dessa configuração?

**Parâmetros:** os F1 de teste foram 0,758, 0,779 e 0,776. Daí x̄ = 0,771, s = 0,011 e n = 3, com gl = n − 1 = 2.

| | Intervalo z | Intervalo t (escolhido) |
|---|---|---|
| Fórmula | x̄ ± 1,96 · s/√n | x̄ ± t₀,₉₇₅;gl · s/√n |
| Supõe | desvio padrão **conhecido** | desvio padrão **estimado** da própria amostra |
| Valor crítico | 1,96 | 4,30 (gl = 2) |
| Intervalo | 0,759 a 0,783 | **0,744 a 0,798** |

**Como foi solucionado:**

- Com só 3 medidas, o próprio s é muito incerto, e a distribuição t compensa isso com caudas mais pesadas.
- O intervalo z seria 2,2 vezes mais estreito e daria uma falsa precisão.
- A conclusão honesta: a configuração vale algo entre 0,744 e 0,798, e uma diferença de 1 ou 2 pontos entre dois treinos isolados pode ser só a semente.

## 9. Calibração: ECE e *temperature scaling*

Esta etapa não é um teste de hipótese. É uma **medida de qualidade da probabilidade** e uma correção.

**Pergunta:** quando o modelo diz "80% de chance de ser tóxico", acerta 80% das vezes?

**Parâmetros:**

- 10 faixas de probabilidade Bₖ, com o acerto e a confiança média de cada faixa.
- A temperatura T, ajustada na validação.

$$\text{ECE} = \sum_{k=1}^{10} \frac{|B_k|}{n}\,|\text{acerto}(B_k) - \text{confiança}(B_k)| \qquad p = \text{softmax}(z/T)$$

| Medida | O que avalia | Valor (antes → depois) |
|---|---|---|
| Acurácia ou F1 | só a decisão no limiar | não muda |
| Brier | erro quadrático da probabilidade (mistura calibração e discriminação) | v1: 0,159 |
| Log-perda (NLL) | pune probabilidade confiante e errada | 0,582 → **0,478** |
| **ECE** | só a calibração | 0,113 → **0,043** |

**Como foi solucionado:** o valor T = 1,96 foi escolhido na **validação** minimizando a NLL, e o efeito foi medido no **teste**. Com T > 1, as probabilidades ficam menos extremas. Como dividir por T não muda a ordem entre as probabilidades, as decisões continuam as mesmas: a correção afeta só a confiança. Isso resolve um problema prático da triagem: o moderador passa a poder confiar no número.

## 10. Escolhas na validação: limiar e lei de potência

Estas duas etapas também não são testes de hipótese, mas usam o mesmo cuidado: **ajustar na validação e conferir no teste**.

| Etapa | Parâmetro ajustado | Resultado na validação | Resultado no teste | Conclusão |
|---|---|---|---|---|
| Limiar de decisão | limiar entre 0,20 e 0,80 | 0,56 deu F1 0,779 (0,5 dava 0,771) | 0,56 deu 0,773 (0,5 daria 0,775) | o ganho era ruído; não se transfere |
| Lei de potência F1(n) = a − b·n⁻ᶜ | a = 0,911, b = 0,35, c = 0,095 | ajuste em 4 pontos (1.680 a 16.800 tweets) | previsão de 0,781 com o dobro de dados | +1 ponto apenas; o limite está no rótulo |

**Como foi solucionado:**

- No limiar, comparar validação e teste revelou um **sobreajuste à validação**. Esse erro passaria despercebido se a gente olhasse só a validação.
- Na lei de potência, o expoente c = 0,095 é pequeno, o que indica retorno decrescente. Por isso não extrapolamos além do dobro dos dados: a assíntota de 0,911 vem de só 4 pontos e não é um teto confiável.

## 11. Resumo: qual teste para qual situação

| Situação | Teste certo | Teste que parece certo, mas erra | O que muda nos nossos dados |
|---|---|---|---|
| proporção com n pequeno ou p extremo | Wilson | Wald | racismo: Wald vai até 0,23; Wilson, até 0,26 |
| comparar proporções de 3 ou mais grupos | qui-quadrado de homogeneidade | vários testes z | evita inflar o erro tipo I |
| comparar 2 grupos com dados assimétricos | Mann-Whitney + tamanho de efeito | teste t (só o p-valor) | t daria p = 0,046 para uma diferença desprezível |
| concordância de 3 ou mais anotadores | kappa de Fleiss | concordância percentual | o percentual esconde a concordância ao acaso |
| incerteza de F1 e diferença de F1 | bootstrap pareado | aproximação normal | a diferença pareada não tem fórmula simples |
| 2 classificadores nos mesmos dados | McNemar | qui-quadrado de independência | o qui-quadrado subestima a evidência cerca de 300 vezes |
| média de poucas repetições | intervalo t | intervalo z | o z seria 2,2 vezes mais estreito, com falsa precisão |
| qualidade da probabilidade | ECE + *temperature scaling* | só acurácia | a acurácia não vê o excesso de confiança |

**Regra geral que guiou todas as escolhas:** primeiro ver a forma dos dados (pareados ou independentes, normais ou assimétricos, n grande ou pequeno), depois escolher o teste cujas suposições batem com essa forma. E sempre reportar o tamanho do efeito e o intervalo de confiança, não só o p-valor.

## Referências

AGRESTI, A.; COULL, B. A. Approximate is better than "exact" for interval estimation of binomial proportions. The American Statistician, v. 52, n. 2, p. 119-126, 1998.

COHEN, J. Statistical Power Analysis for the Behavioral Sciences. 2. ed. Hillsdale: Lawrence Erlbaum, 1988.

DIETTERICH, T. G. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation, v. 10, n. 7, p. 1895-1923, 1998.

EFRON, B.; TIBSHIRANI, R. J. An Introduction to the Bootstrap. New York: Chapman & Hall, 1993.

FLEISS, J. L. Measuring nominal scale agreement among many raters. Psychological Bulletin, v. 76, n. 5, p. 378-382, 1971.

GUO, C. et al. On calibration of modern neural networks. In: ICML, 2017.

MANN, H. B.; WHITNEY, D. R. On a test of whether one of two random variables is stochastically larger than the other. Annals of Mathematical Statistics, v. 18, n. 1, p. 50-60, 1947.

McNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, v. 12, n. 2, p. 153-157, 1947.
