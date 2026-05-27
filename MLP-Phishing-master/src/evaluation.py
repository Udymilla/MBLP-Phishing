"""Calculo de metricas de classificacao para o problema de phishing.

Metricas adotadas (classe positiva = phishing):
  - Acuracia: proporcao geral de acertos.
  - Erro de classificacao: 1 - acuracia.
  - Precisao: dos classificados como phishing, quantos eram de fato phishing.
  - Sensibilidade (recall): dos phishing reais, quantos foram detectados.
  - F1-score: media harmonica entre precisao e recall.
  - Matriz de confusao.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class Metrics:
    accuracy: float
    error_rate: float
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"acc={self.accuracy:.4f}  err={self.error_rate:.4f}  "
            f"prec={self.precision:.4f}  rec={self.recall:.4f}  f1={self.f1:.4f}"
        )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    """Calcula as metricas com a classe positiva = 1 (phishing)."""
    acc = accuracy_score(y_true, y_pred)
    return Metrics(
        accuracy=acc,
        error_rate=1.0 - acc,
        precision=precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        recall=recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        f1=f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    )


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriz de confusao com rotulos ordenados [0=legitimo, 1=phishing]."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def aggregate(metrics_list: list[Metrics]) -> dict[str, dict[str, float]]:
    """Media e desvio padrao de uma lista de Metrics (teste de robustez)."""
    keys = ["accuracy", "error_rate", "precision", "recall", "f1"]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([getattr(m, k) for m in metrics_list], dtype=float)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
    return out
