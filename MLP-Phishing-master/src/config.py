"""Configuracoes centrais do projeto: caminhos, grade de hiperparametros e
constantes de treinamento do MLP.

Os tres parametros variados na busca em grade (3 x 3 x 3 = 27 experimentos) sao:
  1. Numero de camadas escondidas
  2. Numero de neuronios por camada
  3. Taxa de aprendizado inicial

Os demais parametros (max_iter, momentum) ficam FIXOS, conforme o enunciado
permite variar apenas 3 dos 5 parametros.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

for _d in (DATA_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset (UCI Phishing Websites, id = 327)
# ---------------------------------------------------------------------------
UCI_DATASET_ID = 327
# Fallback caso o pacote ucimlrepo nao esteja disponivel/online.
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip"
ARFF_FILENAME = "Training Dataset.arff"

# A coluna alvo no dataset original chama-se "Result" com valores {-1, 1}.
# Convencao adotada: classe POSITIVA = phishing (o que queremos detectar).
#   -1 (phishing)   -> 1  (positivo)
#    1 (legitimo)   -> 0  (negativo)
TARGET_COLUMN = "Result"
POSITIVE_LABEL_NAME = "phishing"
NEGATIVE_LABEL_NAME = "legitimo"

# ---------------------------------------------------------------------------
# Divisao dos dados (estratificada)
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20       # 20% para teste final
VAL_SIZE = 0.20        # 20% para validacao (selecao de modelo)
# -> sobra 60% para treino. random_state abaixo garante reprodutibilidade.
SPLIT_RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Grade de hiperparametros (3 x 3 x 3 = 27)
# ---------------------------------------------------------------------------
HIDDEN_LAYERS = [1, 2, 3]            # numero de camadas escondidas
NEURONS_PER_LAYER = [16, 32, 64]     # neuronios por camada escondida
LEARNING_RATES = [0.001, 0.01, 0.1]  # taxa de aprendizado inicial

# ---------------------------------------------------------------------------
# Parametros FIXOS do MLP
# ---------------------------------------------------------------------------
# solver='sgd' torna learning_rate_init e momentum interpretaveis (com 'adam'
# o momentum classico e ignorado). Mantemos momentum fixo pois nao e um dos
# 3 parametros variados.
MLP_FIXED_PARAMS = dict(
    solver="sgd",
    activation="relu",
    momentum=0.9,
    nesterovs_momentum=True,
    max_iter=500,          # numero maximo de iteracoes (epocas) - FIXO
    early_stopping=False,  # desligado para obter curvas de perda limpas
    tol=1e-4,
    n_iter_no_change=20,
    shuffle=True,
    verbose=False,
)

# Sementes usadas no teste de robustez (melhor configuracao, 5 execucoes).
ROBUSTNESS_SEEDS = [1, 2, 3, 4, 5]

# Semente padrao usada durante a busca em grade (mantida fixa para que a
# comparacao entre configuracoes seja justa).
GRID_RANDOM_STATE = 42


def hidden_layer_sizes(n_layers: int, neurons: int) -> tuple[int, ...]:
    """Converte (n_camadas, neuronios) na tupla aceita pelo MLPClassifier."""
    return tuple([neurons] * n_layers)
