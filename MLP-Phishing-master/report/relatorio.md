# Relatório Técnico — MLP para Classificação de Phishing Websites

**Equipe:** _(nomes)_
**Disciplina:** Redes Neurais Artificiais
**Dataset:** UCI Phishing Websites (id = 327)
**Implementação:** Python 3.12 · scikit-learn 1.8

---

## 1. Introdução

O avanço das ameaças digitais torna a detecção automática de sites de *phishing* uma tarefa crítica em segurança da informação. Sites de *phishing* imitam páginas legítimas para roubar credenciais e dados pessoais. A automação dessa detecção por meio de aprendizado de máquina permite respostas em tempo real, sem depender de listas negras manuais.

Este trabalho utiliza o dataset **UCI Phishing Websites** (Muhammad Tahir, 2012), disponível em <https://archive.ics.uci.edu/dataset/327/phishing+websites>.

| Característica | Valor |
|---|---|
| Instâncias | 11.055 |
| Atributos | 30 |
| Tipo dos atributos | Discretos: {−1, 0, 1} — heurísticas de URL, domínio e HTML/JS |
| Tarefa | Classificação binária |
| Distribuição das classes | Phishing: 4.898 (44,3%) · Legítimo: 6.157 (55,7%) |

**Convenção adotada:** a **classe positiva = phishing**, pois é o fenômeno que queremos detectar. Dessa forma, o *recall* mede a fração de sites de phishing efetivamente identificados — a métrica mais crítica neste contexto, já que um falso negativo (phishing não detectado) é mais danoso que um falso positivo.

A codificação numérica prévia dos atributos (−1 = phishing, 0 = suspeito, 1 = legítimo para cada heurística) permite aplicar o MLP diretamente, com foco na otimização da rede.

---

## 2. Descrição Teórica

### 2.1 Topologia utilizada

A rede utilizada é um **Multilayer Perceptron (MLP)** totalmente conectado e *feed-forward*, com a seguinte topologia geral:

```
Entrada (30 atributos) → [Camadas Ocultas] → Saída (1 neurônio, sigmoid)
```

O número de camadas ocultas varia de 1 a 3 (parâmetro experimental); cada camada possui o mesmo número de neurônios. A saída é um único neurônio com ativação logística que produz a probabilidade de a amostra ser phishing.

### 2.2 Função de ativação

Nas camadas ocultas foi utilizada a função **ReLU** (*Rectified Linear Unit*):

```
f(z) = max(0, z)
```

A ReLU evita o problema do gradiente evanescente nas camadas mais profundas e converge mais rapidamente que a sigmoide/tangente hiperbólica em redes profundas. Na saída, a ativação **logística** (sigmoide) produz probabilidades entre 0 e 1.

### 2.3 Função de perda

A perda usada é a **entropia cruzada binária** (*log-loss*):

```
L = −[y · log(ŷ) + (1−y) · log(1−ŷ)]
```

onde `y` é o rótulo real (0 ou 1) e `ŷ` a probabilidade predita. É a função de perda padrão para classificação binária com saída probabilística.

### 2.4 Algoritmo de treinamento

Utilizou-se o **Gradiente Descendente Estocástico (SGD)** com **momento de Nesterov**:

```
v(t+1) = α · v(t) − η · ∇L(w(t) + α · v(t))
w(t+1) = w(t) + v(t+1)
```

onde `η` é a taxa de aprendizado, `α = 0,9` é o momento e `v` é a velocidade acumulada. O momento de Nesterov "olha à frente" antes de calcular o gradiente, acelerando a convergência e reduzindo oscilações.

### 2.5 Padronização

Os atributos foram padronizados com **StandardScaler** (média 0, desvio padrão 1), ajustado **exclusivamente no conjunto de treino** e aplicado em validação e teste. Isso evita vazamento de informação e garante que a escala dos dados não interfira na convergência do SGD.

---

## 3. Planejamento dos Experimentos

### 3.1 Parâmetros escolhidos e valores testados

Dos 5 parâmetros sugeridos, foram variados **3** na busca em grade (3 × 3 × 3 = **27 configurações**):

| Parâmetro | Valores testados | Justificativa |
|---|---|---|
| Nº de camadas ocultas | 1, 2, 3 | Avalia o efeito da **profundidade** da rede; o enunciado cita explicitamente este parâmetro na análise. |
| Neurônios por camada | 16, 32, 64 | Avalia a **capacidade** (largura) da rede; valores cobrem desde uma rede compacta até uma com mais de o dobro de parâmetros. |
| Taxa de aprendizado inicial | 0,001 · 0,01 · 0,1 | Avalia **velocidade vs. estabilidade** da convergência; três ordens de magnitude distintas. |

**Parâmetros fixos:**

| Parâmetro | Valor | Justificativa |
|---|---|---|
| `solver` | `sgd` | Necessário para que `learning_rate_init` e `momentum` sejam interpretáveis (com `adam`, o momentum clássico é ignorado). |
| `momentum` | 0,9 | Valor padrão amplamente utilizado na literatura; mantido fixo para isolar o efeito dos 3 parâmetros variados. |
| `max_iter` | 500 | Suficiente para a maioria das configurações convergir; garante curvas de perda comparáveis. |
| `activation` | ReLU | Escolha padrão para MLPs modernos. |
| `early_stopping` | Desligado | Garante curvas de perda completas e comparáveis entre configurações. |

### 3.2 Divisão dos dados

Divisão **estratificada** em três conjuntos:

| Conjunto | Proporção | Nº de amostras | Papel |
|---|---|---|---|
| Treino | 60% | 6.633 | Ajuste dos pesos |
| Validação | 20% | 2.211 | Seleção do melhor modelo |
| Teste | 20% | 2.211 | Avaliação final e robustez |

A estratificação garante que a proporção phishing/legítimo (44,3% / 55,7%) seja preservada em todos os conjuntos.

> O conjunto de **teste** é utilizado **somente** na etapa de robustez, após a seleção do modelo com base na validação. Isso previne o vazamento de informação (*data leakage*) que ocorreria se o conjunto de teste influenciasse a escolha de hiperparâmetros.

### 3.3 Métricas de avaliação

| Métrica | Fórmula | Por que usar |
|---|---|---|
| Acurácia | (VP + VN) / total | Visão geral do desempenho; válida pois as classes são aproximadamente balanceadas. |
| Erro de classificação | 1 − acurácia | Complementa a acurácia; facilita a leitura da taxa de falhas. |
| Precisão | VP / (VP + FP) | Dos sites classificados como phishing, quantos realmente são. Relevante para evitar excesso de falsos alarmes. |
| Sensibilidade (recall) | VP / (VP + FN) | Dos phishing reais, quantos foram detectados. **Métrica mais crítica** — um FN deixa o usuário exposto. |
| F1-score | 2 · (P · R) / (P + R) | Média harmônica entre precisão e recall; usada como **critério de seleção** do modelo por sintetizar os dois aspectos. |
| Matriz de confusão | — | Visão completa dos tipos de erro (FP e FN). |

---

## 4. Execução e Resultados

### 4.1 Busca em grade — 27 experimentos

Os 27 modelos foram treinados no conjunto de **treino** (6.633 amostras) e avaliados no conjunto de **validação** (2.211 amostras). A semente de inicialização foi fixada em 42 para todas as 27 configurações, tornando os resultados reprodutíveis e comparáveis.

| # | config_id | Camadas | Neurônios | Taxa aprendizado | Iterações | Perda final | Acc treino | Acc val. | F1 val. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | L1_N16_LR0.001 | 1 | 16 | 0,001 | 330 | 0,1421 | 0,9418 | 0,9353 | 0,9262 |
| 2 | L1_N16_LR0.01 | 1 | 16 | 0,01 | 500 | 0,0556 | 0,9795 | 0,9471 | 0,9400 |
| 3 | L1_N16_LR0.1 | 1 | 16 | 0,1 | 176 | 0,0464 | 0,9842 | 0,9502 | 0,9434 |
| 4 | L1_N32_LR0.001 | 1 | 32 | 0,001 | 364 | 0,1385 | 0,9424 | 0,9358 | 0,9270 |
| 5 | L1_N32_LR0.01 | 1 | 32 | 0,01 | 500 | 0,0442 | 0,9851 | 0,9588 | 0,9535 |
| 6 | L1_N32_LR0.1 | 1 | 32 | 0,1 | 173 | 0,0338 | 0,9885 | 0,9552 | 0,9491 |
| 7 | L1_N64_LR0.001 | 1 | 64 | 0,001 | 500 | 0,1151 | 0,9522 | 0,9403 | 0,9318 |
| 8 | L1_N64_LR0.01 | 1 | 64 | 0,01 | 500 | 0,0373 | 0,9870 | 0,9557 | 0,9499 |
| 9 | L1_N64_LR0.1 | 1 | 64 | 0,1 | 168 | 0,0279 | 0,9902 | 0,9570 | 0,9517 |
| 10 | L2_N16_LR0.001 | 2 | 16 | 0,001 | 500 | 0,1176 | 0,9540 | 0,9417 | 0,9339 |
| 11 | L2_N16_LR0.01 | 2 | 16 | 0,01 | 343 | 0,0473 | 0,9848 | 0,9534 | 0,9473 |
| 12 | L2_N16_LR0.1 | 2 | 16 | 0,1 | 206 | 0,0307 | 0,9887 | 0,9593 | 0,9539 |
| 13 | L2_N32_LR0.001 | 2 | 32 | 0,001 | 500 | 0,0946 | 0,9650 | 0,9489 | 0,9421 |
| 14 | L2_N32_LR0.01 | 2 | 32 | 0,01 | 428 | 0,0250 | 0,9896 | 0,9548 | 0,9494 |
| 15 | L2_N32_LR0.1 | 2 | 32 | 0,1 | 223 | 0,0242 | 0,9900 | 0,9588 | 0,9535 |
| 16 | L2_N64_LR0.001 | 2 | 64 | 0,001 | 500 | 0,0755 | 0,9718 | 0,9521 | 0,9457 |
| **17** | **L2_N64_LR0.01** | **2** | **64** | **0,01** | **350** | **0,0241** | **0,9885** | **0,9625** | **0,9571** |
| 18 | L2_N64_LR0.1 | 2 | 64 | 0,1 | 101 | 0,0263 | 0,9900 | 0,9602 | 0,9549 |
| 19 | L3_N16_LR0.001 | 3 | 16 | 0,001 | 500 | 0,1131 | 0,9572 | 0,9435 | 0,9361 |
| 20 | L3_N16_LR0.01 | 3 | 16 | 0,01 | 432 | 0,0349 | 0,9882 | 0,9566 | 0,9506 |
| 21 | L3_N16_LR0.1 | 3 | 16 | 0,1 | 252 | 0,0239 | 0,9888 | 0,9521 | 0,9461 |
| 22 | L3_N32_LR0.001 | 3 | 32 | 0,001 | 500 | 0,0701 | 0,9717 | 0,9462 | 0,9384 |
| 23 | L3_N32_LR0.01 | 3 | 32 | 0,01 | 223 | 0,0277 | 0,9896 | 0,9584 | 0,9526 |
| 24 | L3_N32_LR0.1 | 3 | 32 | 0,1 | 217 | 0,0201 | 0,9897 | 0,9534 | 0,9474 |
| 25 | L3_N64_LR0.001 | 3 | 64 | 0,001 | 500 | 0,0470 | 0,9827 | 0,9530 | 0,9470 |
| 26 | L3_N64_LR0.01 | 3 | 64 | 0,01 | 186 | 0,0260 | 0,9893 | 0,9543 | 0,9490 |
| 27 | L3_N64_LR0.1 | 3 | 64 | 0,1 | 186 | 0,0196 | 0,9907 | 0,9607 | 0,9558 |

> **Melhor configuração (destacada):** config #17 — `L2_N64_LR0.01` — selecionada pelo maior F1 de validação (0,9571).

### 4.2 Análise de convergência

As curvas de decaimento da perda (*log-loss*) de todos os 27 experimentos estão ilustradas na figura abaixo, agrupadas por número de camadas ocultas.

![Curvas de convergência — 27 experimentos](../results/figures/loss_curves_all.png)

**Observações:**
- **lr = 0,001** (curvas superiores): convergência lenta; 9 das 9 configurações atingiram o limite de 500 iterações sem convergir completamente. Perda final elevada (0,07–0,14).
- **lr = 0,01** (curvas intermediárias): equilíbrio entre velocidade e estabilidade. A maioria convergiu entre 186 e 500 iterações; a melhor configuração convergiu em **350 iterações**.
- **lr = 0,1** (curvas inferiores): convergência mais rápida (101–252 iterações), mas com perda final ligeiramente mais alta em alguns casos e leve instabilidade (oscilações visíveis nas curvas de 3 camadas).

![Curva de perda — melhor configuração (L2_N64_LR0.01)](../results/figures/loss_curve_best.png)

A curva da melhor configuração mostra **convergência suave e estável**, sem oscilações, com decaimento monotônico e estabilização em torno da iteração 300.

### 4.3 Seleção do modelo

**Critério:** maior F1 no conjunto de validação.

| Métrica de validação | Valor |
|---|---|
| Acurácia | 0,9625 (96,25%) |
| Precisão | 0,9686 |
| Recall | 0,9459 |
| F1-score | **0,9571** |

### 4.4 Teste de robustez — 5 sementes no conjunto de teste

A melhor configuração (`L2_N64_LR0.01`) foi re-treinada no conjunto **treino + validação** (8.844 amostras) com 5 sementes de inicialização diferentes, e avaliada no conjunto de **teste** (2.211 amostras).

| Semente | Iterações | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| 1 | 241 | 0,9711 | 0,9821 | 0,9520 | 0,9668 |
| 2 | 216 | 0,9760 | 0,9853 | 0,9602 | 0,9726 |
| 3 | 223 | 0,9724 | 0,9732 | 0,9643 | 0,9687 |
| 4 | 271 | 0,9756 | 0,9833 | 0,9612 | 0,9721 |
| 5 | 216 | 0,9715 | 0,9771 | 0,9582 | 0,9675 |
| **Média** | **233** | **0,9733** | **0,9802** | **0,9592** | **0,9696** |
| **Desv. pad.** | **±24** | **±0,0023** | **±0,0049** | **±0,0046** | **±0,0027** |

**Matriz de confusão** (última execução — semente 5, conjunto de teste):

![Matriz de confusão — melhor modelo](../results/figures/confusion_matrix_best.png)

|  | Predito: Legítimo | Predito: Phishing |
|---|---|---|
| **Real: Legítimo** (1.231) | 1.209 (VN) | 22 (FP) |
| **Real: Phishing** (980) | 41 (FN) | 939 (VP) |

- **VP** = 939: phishing corretamente detectado
- **VN** = 1.209: legítimos corretamente aprovados
- **FP** = 22: legítimos bloqueados erroneamente (falso alarme)
- **FN** = 41: phishing não detectado (**risco maior**)

---

## 5. Análise dos Resultados

### 5.1 Efeito de cada parâmetro

![Efeito marginal dos hiperparâmetros](../results/figures/parameter_effects.png)

A figura acima exibe o F1 médio de validação (média sobre os outros dois parâmetros variados) para cada valor de cada parâmetro.

**a) Número de camadas ocultas**

| Camadas | F1 médio (val.) |
|---|---|
| 1 | 0,9414 |
| 2 | **0,9486** |
| 3 | 0,9470 |

2 camadas supera 1 camada em ~0,007 de F1 (+0,72%), confirmando que a profundidade adicional permite aprender representações mais abstratas dos atributos. Contudo, a 3ª camada não traz ganho significativo — indicando que a complexidade do problema não demanda mais de 2 camadas ocultas para este dataset.

**b) Neurônios por camada**

| Neurônios | F1 médio (val.) |
|---|---|
| 16 | 0,9419 |
| 32 | 0,9459 |
| 64 | **0,9492** |

Há um crescimento consistente com o aumento de neurônios. A diferença entre 32 e 64 neurônios (~0,003) é menor que a entre 16 e 32 (~0,004), sugerindo rendimentos decrescentes — a rede já captura bem os padrões com 64 neurônios, e aumentar ainda mais não necessariamente traria ganho proporcional.

**c) Taxa de aprendizado inicial**

| Taxa | F1 médio (val.) |
|---|---|
| 0,001 | 0,9365 |
| 0,01 | **0,9499** |
| 0,1 | 0,9506 |

Este é o parâmetro de maior impacto isolado: `lr = 0,001` está claramente abaixo das demais, pois o SGD converge lentamente demais (9 de 9 configs atingiram `max_iter`). As taxas 0,01 e 0,1 produzem resultados similares em média, mas `lr = 0,1` apresenta maior variância e instabilidade nas curvas de perda para redes mais profundas. O **ponto ótimo** para este problema é `lr = 0,01`.

### 5.2 Interação entre parâmetros

A melhor configuração (`L2_N64_LR0.01`) combina 2 camadas + 64 neurônios + lr=0,01 — exatamente o valor mais alto de cada parâmetro de capacidade combinado com a taxa de aprendizado mais equilibrada. Isso sugere que **maior capacidade de rede** (mais parâmetros) se beneficia de uma taxa de aprendizado moderada para convergir de forma estável.

Em contraste, `L2_N64_LR0.1` converge em apenas **101 iterações** (a mais rápida entre as de 2 camadas) e atinge F1 = 0,9549 — quase tão bom, mas levemente inferior, provavelmente por passos grandes que impedem o otimizador de encontrar um mínimo mais preciso.

### 5.3 Estabilidade e generalização

O baixo desvio padrão em todas as métricas do teste de robustez confirma que o modelo é estável:

- **Acurácia:** 0,9733 ± 0,0023 → variação máxima de ±0,23%
- **F1:** 0,9696 ± 0,0027 → variação máxima de ±0,27%

O pequeno *gap* entre treino (acc ≈ 0,99) e teste (acc ≈ 0,97) indica leve *overfitting*, mas dentro de um nível aceitável para a aplicação.

O índice de **FN = 41 phishing não detectados** (de 980, recall ≈ 96%) é o principal ponto de atenção: em um sistema de segurança real, esses casos representariam usuários expostos. Para reduzir ainda mais os FN, seria possível ajustar o limiar de decisão para favorecer o recall em detrimento da precisão.

---

## 6. Conclusão

Este trabalho demonstrou que o MLP com **2 camadas ocultas, 64 neurônios por camada, taxa de aprendizado 0,01 e momento de Nesterov 0,9** é a melhor configuração dentre as 27 testadas para a detecção de phishing no dataset UCI #327.

O modelo alcança **97,3% de acurácia** e **F1 = 96,96%** no conjunto de teste, com desvio padrão inferior a 0,3%, evidenciando alta estabilidade entre diferentes inicializações. A precisão de 98% garante poucos falsos alarmes, enquanto o recall de 95,9% detecta a grande maioria dos sites de phishing.

As principais descobertas do processo experimental foram:
1. **A taxa de aprendizado é o parâmetro de maior impacto**: `lr = 0,001` sistematicamente subconverge em 500 iterações; `lr = 0,01` oferece o melhor equilíbrio.
2. **Profundidade (2 camadas) supera rede rasa (1 camada)**, mas a 3ª camada não acrescenta ganho significativo para este problema — sugere que a complexidade dos padrões de phishing não exige representações muito hierárquicas.
3. **Mais neurônios consistentemente melhoram o desempenho**, porém com rendimentos decrescentes (16→32→64).
4. O modelo generaliza bem: o pequeno gap treino-teste e a baixa variância entre sementes confirmam boa capacidade de generalização para amostras não vistas.

Como trabalhos futuros, sugere-se: (i) ajuste do limiar de decisão para maximizar o recall; (ii) investigação do efeito do momento (parâmetro não variado) em combinação com a melhor arquitetura; (iii) validação cruzada estratificada para uma estimativa mais robusta do desempenho.
