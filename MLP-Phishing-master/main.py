"""Pipeline completo do trabalho de MLP - classificacao de phishing (UCI 327).

Executa, em ordem:
  1. Carrega e divide o dataset (treino/validacao/teste, estratificado).
  2. Busca em grade: 27 experimentos (3 camadas x 3 neuronios x 3 taxas).
  3. Seleciona a melhor configuracao pela metrica de validacao.
  4. Teste de robustez: 5 sementes na melhor configuracao (media +/- dp).
  5. Gera todas as figuras e tabelas em results/.

Uso:
    .venv\\Scripts\\python.exe main.py
    .venv\\Scripts\\python.exe main.py --select-metric val_accuracy
"""
from __future__ import annotations

import argparse

from src import config, experiments, visualization
from src.data import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP phishing - pipeline completo")
    parser.add_argument("--select-metric", default="val_f1",
                        choices=["val_f1", "val_accuracy"],
                        help="Metrica de validacao usada para escolher o melhor modelo.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Forca novo download do dataset (ignora cache em data/).")
    args = parser.parse_args()

    print("=" * 70)
    print("1) CARREGANDO E DIVIDINDO O DATASET")
    print("=" * 70)
    ds = build_dataset(cache=not args.no_cache)
    print(ds.summary())

    print("\n" + "=" * 70)
    print("2) BUSCA EM GRADE - 27 EXPERIMENTOS")
    print("=" * 70)
    results, loss_curves = experiments.run_grid_search(ds)
    experiments.save_grid_results(results, loss_curves)

    print("\n" + "=" * 70)
    print(f"3) SELECAO DO MELHOR MODELO (criterio: {args.select_metric})")
    print("=" * 70)
    best = experiments.select_best(results, metric=args.select_metric)
    print("Melhor configuracao:")
    print(f"  config_id      : {best['config_id']}")
    print(f"  camadas        : {best['n_layers']}")
    print(f"  neuronios/cam. : {best['neurons']}")
    print(f"  taxa aprend.   : {best['learning_rate']}")
    print(f"  val_accuracy   : {best['val_accuracy']:.4f}")
    print(f"  val_f1         : {best['val_f1']:.4f}")

    print("\n" + "=" * 70)
    print("4) TESTE DE ROBUSTEZ - 5 SEMENTES NO CONJUNTO DE TESTE")
    print("=" * 70)
    rob = experiments.run_robustness(ds, best)
    experiments.save_robustness(rob)
    print("\nResumo (media +/- desvio padrao) no conjunto de teste:")
    for metric, stats in rob.aggregate.items():
        print(f"  {metric:12s}: {stats['mean']:.4f} +/- {stats['std']:.4f}")

    print("\n" + "=" * 70)
    print("5) GERANDO FIGURAS")
    print("=" * 70)
    visualization.plot_all_loss_curves(results, loss_curves)
    visualization.plot_best_loss_curve(best["config_id"], loss_curves[best["config_id"]])
    visualization.plot_parameter_effects(results, metric=args.select_metric)
    visualization.plot_confusion_matrix(
        rob.confusion_last,
        title=f"Matriz de confusao - teste ({rob.config_id}, ultima semente)",
        filename="confusion_matrix_best.png",
    )

    print("\nConcluido. Veja results/tables/ e results/figures/.")


if __name__ == "__main__":
    main()
