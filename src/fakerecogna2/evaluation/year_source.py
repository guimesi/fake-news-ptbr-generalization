"""Desempenho por ano de publicação e por fonte nas execuções por semente.

Refaz, com as predições gravadas de cada execução, as tabelas de erros por
ano e por fonte do teste principal, que antes vinham de uma execução só
(`error_analysis.error_distribution_full`). As definições são as dessa
função:

- só entra o ano ou a fonte com pelo menos `min_n` notícias no teste;
- o F1 macro é o do scikit-learn sobre as classes que aparecem no grupo, nos
  rótulos ou nas predições. Num grupo com notícias de uma classe só, ele vale
  1 quando não há erro e fica perto de 0,5 quando há algum, porque a classe
  ausente entra na média com F1 zero.

Nada aqui treina classificador: as funções recebem os rótulos e as predições.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..statistics.multirun import summarize_runs

MEASURES: tuple[str, ...] = ("erros", "taxa_de_erro", "acuracia", "F1_macro")
COUNTS: tuple[str, ...] = ("N", "N_verdadeiras", "N_falsas")


def year_groups(years, min_n: int = 10,
                merge: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    """Máscaras das notícias de cada ano com pelo menos `min_n` notícias.

    Args:
        years: ano de cada notícia (NaN onde a data não foi lida).
        min_n: mínimo de notícias para o ano entrar.
        merge: `(a, b)` junta num grupo só os anos de `a` a `b` que entraram.
            O nome do grupo usa o primeiro e o último ano que entraram.
    """
    y = pd.to_numeric(pd.Series(np.asarray(years, dtype=object)), errors="coerce").to_numpy(dtype=float)
    kept = [int(v) for v in sorted(np.unique(y[~np.isnan(y)])) if int((y == v).sum()) >= min_n]
    groups: dict[str, np.ndarray] = {}
    merged = [v for v in kept if merge is not None and merge[0] <= v <= merge[1]]
    if len(merged) > 1:
        groups[f"{merged[0]} a {merged[-1]}"] = np.isin(y, merged)
    else:
        merged = []
    for v in kept:
        if v not in merged:
            groups[str(v)] = y == v
    return dict(sorted(groups.items(), key=lambda kv: int(kv[0].split(" ")[0])))


def has_source(sources) -> np.ndarray:
    """Máscara das notícias com fonte identificada."""
    s = pd.Series(np.asarray(sources, dtype=object))
    return (s.notna() & ~s.astype(str).str.strip().str.lower().isin(["", "nan", "none", "<na>"])).to_numpy()


def source_groups(sources, min_n: int = 10) -> dict[str, np.ndarray]:
    """Máscaras das notícias de cada fonte com pelo menos `min_n` notícias."""
    s = pd.Series(np.asarray(sources, dtype=object))
    valid = pd.Series(has_source(sources))
    groups: dict[str, np.ndarray] = {}
    for val, n in s[valid].astype(str).value_counts().items():
        if n >= min_n:
            groups[val] = (valid & (s.astype(str) == val)).to_numpy()
    return groups


def group_rows(y_true, y_pred, groups: Mapping[str, np.ndarray]) -> list[dict]:
    """Uma linha por grupo: notícias, classes, erros, taxa de erro, acurácia e F1 macro."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    rows = []
    for name, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        n = int(mask.sum())
        if n == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        err = int((yt != yp).sum())
        rows.append({
            "grupo": name,
            "N": n,
            "N_verdadeiras": int((yt == 0).sum()),
            "N_falsas": int((yt == 1).sum()),
            "erros": err,
            "taxa_de_erro": err / n,
            "acuracia": 1.0 - err / n,
            "F1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        })
    return rows


def by_seed_table(y_true, preds_by_seed: Mapping[int, Mapping[str, np.ndarray]],
                  groups: Mapping[str, np.ndarray],
                  classifiers: Sequence[str] | None = None) -> pd.DataFrame:
    """Linhas de `group_rows` para cada execução e cada classificador."""
    rows = []
    for seed, preds in preds_by_seed.items():
        for clf, yp in preds.items():
            if classifiers is not None and clf not in classifiers:
                continue
            rows += [{"semente": int(seed), "classificador": clf, **r}
                     for r in group_rows(y_true, yp, groups)]
    return pd.DataFrame(rows)


def summary_table(by_seed: pd.DataFrame) -> pd.DataFrame:
    """Média, desvio-padrão, mínimo e máximo entre as execuções, por classificador e grupo.

    As contagens de notícias do grupo não dependem da execução e são conferidas.
    """
    rows = []
    for (clf, grupo), g in by_seed.groupby(["classificador", "grupo"], sort=False):
        for c in COUNTS:
            if g[c].nunique() != 1:
                raise ValueError(f"{clf}, {grupo}: {c} muda entre as execuções")
        row = {"classificador": clf, "grupo": grupo, "n_execucoes": int(g["semente"].nunique()),
               **{c: int(g[c].iloc[0]) for c in COUNTS}}
        for m in MEASURES:
            s = summarize_runs(g[m].to_numpy())
            row[f"{m}_media"], row[f"{m}_dp"] = s["media"], s["dp"]
            row[f"{m}_min"], row[f"{m}_max"] = s["min"], s["max"]
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_row(name: str, y_true, has_value, groups: Mapping[str, np.ndarray]) -> dict:
    """Quantas notícias do teste têm o dado (ano ou fonte) e quantas entram nos grupos."""
    y_true = np.asarray(y_true).astype(int)
    has_value = np.asarray(has_value, dtype=bool)
    inside = np.zeros(len(y_true), dtype=bool)
    for mask in groups.values():
        mask = np.asarray(mask, dtype=bool)
        if (inside & mask).any():
            raise ValueError(f"{name}: uma notícia aparece em dois grupos")
        inside |= mask
    if (inside & ~has_value).any():
        raise ValueError(f"{name}: notícia sem o dado dentro de um grupo")
    return {
        "dimensao": name,
        "N_teste": int(len(y_true)),
        "com_o_dado": int(has_value.sum()),
        "sem_o_dado": int((~has_value).sum()),
        "grupos": int(len(groups)),
        "nos_grupos": int(inside.sum()),
        "nos_grupos_verdadeiras": int((inside & (y_true == 0)).sum()),
        "nos_grupos_falsas": int((inside & (y_true == 1)).sum()),
        "com_o_dado_fora_dos_grupos": int((has_value & ~inside).sum()),
    }
