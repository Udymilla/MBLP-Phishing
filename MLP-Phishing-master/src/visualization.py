"""Geracao de figuras para o relatorio.

Usa matplotlib com backend 'Agg' (sem janela) para salvar PNGs em
results/figures/. Nenhuma figura depende de seaborn.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

_LABELS = [config.NEGATIVE_LABEL_NAME, config.POSITIVE_LABEL_NAME]


def plot_all_loss_curves(results: pd.DataFrame, loss_curves: dict[str, list[float]]) -> None:
    """Curvas de perda dos 27 experimentos, agrupadas por nº de camadas."""
    layer_values = sorted(results["n_layers"].unique())
    fig, axes = plt.subplots(1, len(layer_values), figsize=(5 * len(layer_values), 4),
                             sharey=True)
    if len(layer_values) == 1:
        axes = [axes]

    for ax, n_layers in zip(axes, layer_values):
        subset = results[results["n_layers"] == n_layers]
        for _, row in subset.iterrows():
            curve = loss_curves[row["config_id"]]
            label = f"{row['neurons']}n, lr={row['learning_rate']}"
            ax.plot(range(1, len(curve) + 1), curve, label=label, alpha=0.8)
        ax.set_title(f"{n_layers} camada(s) escondida(s)")
        ax.set_xlabel("Iteracao (epoca)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Perda (log-loss)")
    fig.suptitle("Curvas de convergencia (perda) - 27 experimentos")
    fig.tight_layout()
    out = config.FIGURES_DIR / "loss_curves_all.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[viz] {out}")


def plot_best_loss_curve(config_id: str, curve: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(curve) + 1), curve, color="#1f77b4", linewidth=2)
    ax.set_title(f"Curva de perda - melhor configuracao ({config_id})")
    ax.set_xlabel("Iteracao (epoca)")
    ax.set_ylabel("Perda (log-loss)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = config.FIGURES_DIR / "loss_curve_best.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[viz] {out}")


def plot_confusion_matrix(cm: np.ndarray, title: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], _LABELS)
    ax.set_yticks([0, 1], _LABELS)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = config.FIGURES_DIR / filename
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[viz] {out}")


def plot_parameter_effects(results: pd.DataFrame, metric: str = "val_accuracy") -> None:
    """Como cada um dos 3 parametros afeta a metrica de validacao (media)."""
    params = [
        ("n_layers", "Numero de camadas escondidas"),
        ("neurons", "Neuronios por camada"),
        ("learning_rate", "Taxa de aprendizado inicial"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, title) in zip(axes, params):
        grouped = results.groupby(col)[metric].agg(["mean", "std"])
        x = np.arange(len(grouped))
        ax.bar(x, grouped["mean"], yerr=grouped["std"], capsize=4,
               color="#4c72b0", alpha=0.85)
        ax.set_xticks(x, [str(v) for v in grouped.index])
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylim(grouped["mean"].min() - 0.05, 1.0)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel(f"{metric} (media +/- dp)")
    fig.suptitle("Efeito marginal de cada hiperparametro")
    fig.tight_layout()
    out = config.FIGURES_DIR / "parameter_effects.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[viz] {out}")
