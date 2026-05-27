"""Carregamento, pre-processamento e divisao do dataset UCI Phishing Websites.

Estrategia de carregamento (em ordem de preferencia):
  1. Pacote `ucimlrepo` (fetch_ucirepo id=327) -> mais simples e robusto.
  2. Download do .zip oficial + parsing do .arff via scipy.

Retorna conjuntos de treino/validacao/teste ja padronizados (StandardScaler),
prontos para o MLPClassifier.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class Dataset:
    """Conjunto de dados ja dividido e padronizado."""
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    scaler: StandardScaler

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    def summary(self) -> str:
        def dist(y):
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            return f"phishing={n_pos} ({n_pos/len(y):.1%}), legitimo={n_neg} ({n_neg/len(y):.1%})"

        return (
            f"Atributos: {self.n_features}\n"
            f"Treino:    {len(self.y_train):>6} amostras | {dist(self.y_train)}\n"
            f"Validacao: {len(self.y_val):>6} amostras | {dist(self.y_val)}\n"
            f"Teste:     {len(self.y_test):>6} amostras | {dist(self.y_test)}"
        )


# ---------------------------------------------------------------------------
# Carregamento bruto
# ---------------------------------------------------------------------------
def _load_via_ucimlrepo() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=config.UCI_DATASET_ID)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    # y pode vir como DataFrame de uma coluna.
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    df = X.copy()
    df[config.TARGET_COLUMN] = y.values
    return df


def _load_via_zip() -> pd.DataFrame:
    import requests
    from scipy.io import arff

    resp = requests.get(config.UCI_ZIP_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        arff_name = next(
            (n for n in zf.namelist() if n.lower().endswith(".arff")),
            config.ARFF_FILENAME,
        )
        with zf.open(arff_name) as fh:
            raw = fh.read().decode("utf-8", errors="ignore")
    data, _meta = arff.loadarff(io.StringIO(raw))
    df = pd.DataFrame(data)
    # Valores ARFF nominais vem como bytes -> converter para int.
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.decode() if isinstance(v, (bytes, bytearray)) else v
            )
    df = df.apply(pd.to_numeric)
    # A coluna alvo costuma vir como "Result" ou ser a ultima coluna.
    if config.TARGET_COLUMN not in df.columns:
        df = df.rename(columns={df.columns[-1]: config.TARGET_COLUMN})
    return df


def load_raw_dataframe(cache: bool = True) -> pd.DataFrame:
    """Carrega o dataset bruto como DataFrame, com cache local em CSV."""
    cache_path = config.DATA_DIR / "phishing_raw.csv"
    if cache and cache_path.exists():
        return pd.read_csv(cache_path)

    try:
        df = _load_via_ucimlrepo()
    except Exception as exc_uci:  # noqa: BLE001
        print(f"[data] ucimlrepo falhou ({exc_uci}); tentando download direto do zip...")
        df = _load_via_zip()

    if cache:
        df.to_csv(cache_path, index=False)
        print(f"[data] dataset bruto salvo em {cache_path}")
    return df


# ---------------------------------------------------------------------------
# Pre-processamento + divisao
# ---------------------------------------------------------------------------
def _remap_target(y_raw: pd.Series) -> np.ndarray:
    """Mapeia {-1 phishing, 1 legitimo} -> {1 phishing(positivo), 0 legitimo}."""
    y = y_raw.astype(int).to_numpy()
    uniques = set(np.unique(y).tolist())
    if uniques <= {-1, 1}:
        return np.where(y == -1, 1, 0)
    if uniques <= {0, 1}:
        # Caso ja venha 0/1: assumimos 1 = phishing.
        return y
    raise ValueError(f"Valores inesperados na coluna alvo: {sorted(uniques)}")


def build_dataset(cache: bool = True) -> Dataset:
    """Pipeline completo: carrega -> remapeia alvo -> divide -> padroniza."""
    df = load_raw_dataframe(cache=cache)

    y = _remap_target(df[config.TARGET_COLUMN])
    X = df.drop(columns=[config.TARGET_COLUMN])
    feature_names = list(X.columns)
    X = X.to_numpy(dtype=float)

    # Primeira divisao: separa o teste (20%).
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.SPLIT_RANDOM_STATE,
    )
    # Segunda divisao: do restante, separa validacao.
    # val_relative garante que a validacao seja VAL_SIZE do total original.
    val_relative = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_relative,
        stratify=y_temp,
        random_state=config.SPLIT_RANDOM_STATE,
    )

    # Padronizacao: fit APENAS no treino, transform nos demais (evita vazamento).
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return Dataset(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        feature_names=feature_names, scaler=scaler,
    )


if __name__ == "__main__":
    ds = build_dataset()
    print(ds.summary())
