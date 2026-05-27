# MLP para Classificacao de Phishing Websites (UCI #327)

Trabalho de Redes Neurais Artificiais: simulacao e otimizacao de um
**Multilayer Perceptron (MLP)** para um problema de **classificacao binaria**
(site *phishing* vs. *legitimo*), usando o dataset
[UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites)
(11.055 instancias, 30 atributos).

## Parametros variados na busca em grade (3 de 5)

| Parametro | Valores testados |
|-----------|------------------|
| Numero de camadas escondidas | 1, 2, 3 |
| Neuronios por camada | 16, 32, 64 |
| Taxa de aprendizado inicial | 0,001 / 0,01 / 0,1 |

Total: **3 x 3 x 3 = 27 experimentos**. Parametros fixos: `solver='sgd'`,
`momentum=0.9`, `max_iter=500`, `activation='relu'`.

## Estrutura

```
.
├── main.py                  # pipeline completo (grade -> selecao -> robustez -> figuras)
├── requirements.txt
├── src/
│   ├── config.py            # caminhos, grade de hiperparametros, constantes
│   ├── data.py              # download, pre-processamento e divisao dos dados
│   ├── evaluation.py        # metricas (acuracia, precisao, recall, F1, matriz de confusao)
│   ├── visualization.py     # curvas de perda, matriz de confusao, efeito dos parametros
│   └── experiments.py       # busca em grade + teste de robustez
├── data/                    # cache do dataset (gerado na 1a execucao)
├── results/
│   ├── tables/              # CSV/JSON com resultados dos 27 experimentos e robustez
│   └── figures/             # PNGs para o relatorio
└── report/
    └── relatorio.md         # modelo do relatorio tecnico (preencher)
```

## Como executar (Windows / PowerShell)

```powershell
# 1. Instalar dependencias (uma vez)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Rodar o pipeline completo
.\.venv\Scripts\python.exe main.py

# Opcional: escolher o melhor modelo pela acuracia em vez do F1
.\.venv\Scripts\python.exe main.py --select-metric val_accuracy
```

Saidas geradas:
- `results/tables/grid_results.csv` — metricas dos 27 experimentos
- `results/tables/loss_curves.json` — curvas de perda de cada experimento
- `results/tables/robustness_per_seed.csv` — 5 execucoes da melhor config
- `results/tables/robustness_summary.json` — media e desvio padrao no teste
- `results/figures/*.png` — graficos para o relatorio

## Metodologia

1. **Divisao dos dados** (estratificada): 60% treino / 20% validacao / 20% teste.
2. **Padronizacao**: `StandardScaler` ajustado **apenas no treino**.
3. **Busca em grade**: 27 MLPs treinados; selecao pela metrica de validacao.
4. **Robustez**: melhor configuracao re-treinada em treino+validacao com 5
   sementes; reporta media e desvio padrao das metricas no conjunto de teste.

> Convencao de rotulos: a classe **positiva = phishing**. Assim, *recall* mede
> a fracao de sites de phishing efetivamente detectados.
