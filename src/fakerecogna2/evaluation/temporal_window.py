"""Controle de janela temporal.

Pergunta: a associação entre ano e rótulo explica parte do desempenho?
No FakeRecogna 2.0 as duas classes coexistem em volume apenas em 2020–2021
(`25_class_by_year_full.csv`); os demais anos têm uma classe só e 31% do
corpus não tem data. Este módulo monta quatro condições comparáveis:

  window_unbalanced   notícias datadas na janela, proporção original (3,3:1)
  window_balanced     idem, classe majoritária subamostrada à minoritária
  control_unbalanced  sorteio do corpus inteiro com o MESMO N e a MESMA
                      proporção de classes de `window_unbalanced`
  control_balanced    idem para `window_balanced`

Os controles separam o efeito da janela (remoção da associação ano×classe)
do efeito da redução de amostras: se a queda em `window_*` for igual à de
`control_*`, é tamanho; se for maior, é a janela.

Funções puras sobre DataFrames; o treino fica no script 23.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from ..utils.logging_utils import get_logger

log = get_logger()


def select_window(
    df: pd.DataFrame,
    years: tuple[int, ...] = (2020, 2021),
    date_col: str = "date_parsed",
) -> pd.DataFrame:
    """Linhas datadas cujo ano está em `years` (sem data fica de fora)."""
    y = pd.to_datetime(df[date_col], errors="coerce").dt.year
    out = df[y.isin(years)].copy()
    out["ano"] = y[out.index].astype(int)
    return out


def subsample_balanced(
    df: pd.DataFrame, label_col: str = "label_enc", seed: int = 42
) -> pd.DataFrame:
    """Subamostra cada classe ao tamanho da menor (sem reposição)."""
    n_min = int(df[label_col].value_counts().min())
    parts = [
        g.sample(n=n_min, random_state=seed) for _, g in df.groupby(label_col)
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def random_control(
    df_full: pd.DataFrame,
    counts: dict[int, int],
    label_col: str = "label_enc",
    seed: int = 42,
    exclude_index: pd.Index | None = None,
) -> pd.DataFrame:
    """Sorteio do corpus inteiro com contagem por classe igual a `counts`.

    `exclude_index` permite excluir linhas (não usado por padrão: o controle
    deve ser um sorteio do corpus como ele é, janela incluída).
    """
    pool = df_full if exclude_index is None else df_full.drop(index=exclude_index)
    parts = []
    for lab, n in counts.items():
        g = pool[pool[label_col] == lab]
        if len(g) < n:
            raise ValueError(f"classe {lab}: pedido {n}, disponível {len(g)}")
        parts.append(g.sample(n=n, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def build_conditions(
    df: pd.DataFrame,
    years: tuple[int, ...] = (2020, 2021),
    label_col: str = "label_enc",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Monta as quatro condições; cada DataFrame carrega `pos_full` (posição em `df`)."""
    base = df.copy()
    base["pos_full"] = np.arange(len(base))
    win = select_window(base, years)
    win_bal = subsample_balanced(win, label_col, seed)
    counts_u = win[label_col].value_counts().to_dict()
    counts_b = win_bal[label_col].value_counts().to_dict()
    conds = {
        "window_unbalanced": win,
        "window_balanced": win_bal,
        "control_unbalanced": random_control(base, counts_u, label_col, seed),
        "control_balanced": random_control(base, counts_b, label_col, seed),
    }
    for name, d in conds.items():
        vc = d[label_col].value_counts().to_dict()
        log.info(f"[janela] {name}: N={len(d)} classes={vc}")
    return {k: v.reset_index(drop=True) for k, v in conds.items()}


def describe_condition(
    df: pd.DataFrame, name: str, label_col: str = "label_enc", fake_label: int = 1
) -> dict:
    vc = df[label_col].value_counts()
    return {
        "condicao": name,
        "N": int(len(df)),
        "N_real": int(vc.get(1 - fake_label, 0)),
        "N_fake": int(vc.get(fake_label, 0)),
        "razao_real_fake": round(vc.get(1 - fake_label, 0) / max(vc.get(fake_label, 1), 1), 2),
    }


def tfidf_logreg_eval(
    X_tr: list[str], y_tr: np.ndarray, X_te: list[str], y_te: np.ndarray,
    seed: int = 42, tfidf_kwargs: dict | None = None,
) -> dict:
    """Baseline TF-IDF + regressão logística (mesmos defaults do experimento)."""
    from ..features.vectorization import fit_tfidf

    vec = fit_tfidf(X_tr, **(tfidf_kwargs or {}))
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(vec.transform(X_tr), y_tr)
    Xte = vec.transform(X_te)
    yp = clf.predict(Xte)
    # Probabilidade da classe falsa (rótulo 1), para o registro por notícia.
    classes = list(clf.classes_)
    proba = clf.predict_proba(Xte)
    y_prob = proba[:, classes.index(1)] if 1 in classes else np.full(len(yp), np.nan)
    return {
        "Accuracy": float(accuracy_score(y_te, yp)),
        "F1": float(f1_score(y_te, yp, average="macro", zero_division=0)),
        "y_pred": yp,
        "y_prob": y_prob,
    }


__all__ = [
    "select_window",
    "subsample_balanced",
    "random_control",
    "build_conditions",
    "describe_condition",
    "tfidf_logreg_eval",
]
