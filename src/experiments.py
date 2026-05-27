"""Busca em grade (27 experimentos) e teste de robustez do MLP.

Fluxo:
  1. run_grid_search: treina 27 MLPs (3 camadas x 3 neuronios x 3 taxas),
     avalia cada um no conjunto de VALIDACAO e guarda a curva de perda.
  2. select_best: escolhe a melhor configuracao pela metrica de validacao.
  3. run_robustness: re-treina a melhor configuracao em treino+validacao com
     5 sementes diferentes e avalia no TESTE (media e desvio padrao).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from . import config, evaluation
from .data import Dataset


def _build_mlp(n_layers: int, neurons: int, learning_rate: float,
               random_state: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=config.hidden_layer_sizes(n_layers, neurons),
        learning_rate_init=learning_rate,
        random_state=random_state,
        **config.MLP_FIXED_PARAMS,
    )


# ---------------------------------------------------------------------------
# 1) Busca em grade
# ---------------------------------------------------------------------------
def run_grid_search(ds: Dataset) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    rows: list[dict] = []
    loss_curves: dict[str, list[float]] = {}

    total = len(config.HIDDEN_LAYERS) * len(config.NEURONS_PER_LAYER) * len(config.LEARNING_RATES)
    i = 0
    for n_layers in config.HIDDEN_LAYERS:
        for neurons in config.NEURONS_PER_LAYER:
            for lr in config.LEARNING_RATES:
                i += 1
                config_id = f"L{n_layers}_N{neurons}_LR{lr}"
                clf = _build_mlp(n_layers, neurons, lr, config.GRID_RANDOM_STATE)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    clf.fit(ds.X_train, ds.y_train)

                train_m = evaluation.compute_metrics(ds.y_train, clf.predict(ds.X_train))
                val_m = evaluation.compute_metrics(ds.y_val, clf.predict(ds.X_val))

                loss_curves[config_id] = list(map(float, clf.loss_curve_))
                rows.append({
                    "config_id": config_id,
                    "n_layers": n_layers,
                    "neurons": neurons,
                    "learning_rate": lr,
                    "n_iter": int(clf.n_iter_),
                    "final_loss": float(clf.loss_curve_[-1]),
                    "train_accuracy": train_m.accuracy,
                    "val_accuracy": val_m.accuracy,
                    "val_precision": val_m.precision,
                    "val_recall": val_m.recall,
                    "val_f1": val_m.f1,
                })
                print(f"  [{i:2d}/{total}] {config_id:18s} -> "
                      f"val_acc={val_m.accuracy:.4f}  val_f1={val_m.f1:.4f}  "
                      f"iters={clf.n_iter_}")

    results = pd.DataFrame(rows)
    return results, loss_curves


def select_best(results: pd.DataFrame, metric: str = "val_f1") -> pd.Series:
    """Seleciona a melhor configuracao pela metrica de validacao informada."""
    best = results.sort_values(metric, ascending=False).iloc[0]
    return best


# ---------------------------------------------------------------------------
# 2) Teste de robustez
# ---------------------------------------------------------------------------
@dataclass
class RobustnessResult:
    config_id: str
    per_seed: pd.DataFrame
    aggregate: dict
    confusion_last: np.ndarray
    loss_curve_last: list[float]


def run_robustness(ds: Dataset, best: pd.Series) -> RobustnessResult:
    n_layers = int(best["n_layers"])
    neurons = int(best["neurons"])
    lr = float(best["learning_rate"])

    # Re-treina em treino + validacao; avalia no conjunto de teste.
    X_fit = np.vstack([ds.X_train, ds.X_val])
    y_fit = np.concatenate([ds.y_train, ds.y_val])

    per_seed_rows = []
    metrics_list = []
    confusion_last = None
    loss_curve_last: list[float] = []

    for seed in config.ROBUSTNESS_SEEDS:
        clf = _build_mlp(n_layers, neurons, lr, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_fit, y_fit)
        y_pred = clf.predict(ds.X_test)
        m = evaluation.compute_metrics(ds.y_test, y_pred)
        metrics_list.append(m)
        per_seed_rows.append({"seed": seed, **m.as_dict(), "n_iter": int(clf.n_iter_)})
        confusion_last = evaluation.confusion(ds.y_test, y_pred)
        loss_curve_last = list(map(float, clf.loss_curve_))
        print(f"  seed={seed}: {m}")

    return RobustnessResult(
        config_id=str(best["config_id"]),
        per_seed=pd.DataFrame(per_seed_rows),
        aggregate=evaluation.aggregate(metrics_list),
        confusion_last=confusion_last,
        loss_curve_last=loss_curve_last,
    )


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def save_grid_results(results: pd.DataFrame, loss_curves: dict[str, list[float]]) -> None:
    results.to_csv(config.TABLES_DIR / "grid_results.csv", index=False)
    with open(config.TABLES_DIR / "loss_curves.json", "w", encoding="utf-8") as fh:
        json.dump(loss_curves, fh)
    print(f"[exp] resultados da grade salvos em {config.TABLES_DIR}")


def save_robustness(rob: RobustnessResult) -> None:
    rob.per_seed.to_csv(config.TABLES_DIR / "robustness_per_seed.csv", index=False)
    payload = {
        "config_id": rob.config_id,
        "aggregate": rob.aggregate,
        "confusion_last": rob.confusion_last.tolist(),
    }
    with open(config.TABLES_DIR / "robustness_summary.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[exp] resultados de robustez salvos em {config.TABLES_DIR}")
