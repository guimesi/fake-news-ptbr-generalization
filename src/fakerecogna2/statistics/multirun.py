"""Estatística de várias execuções do mesmo experimento (sementes diferentes).

Regras fixadas no plano das cinco execuções (dezembro de 2026), antes de
qualquer execução:

- cada valor: média e desvio-padrão amostral (n − 1) entre as execuções, e
  intervalo de confiança de 95% por *bootstrap* no conjunto de teste, em que
  cada reamostragem das notícias calcula o F1 macro de todas as execuções e
  tira a média;
- cada diferença: os valores pareados por semente, a média, o desvio-padrão,
  o intervalo de confiança de 95% pela distribuição t (n − 1 graus de
  liberdade), o valor de p do teste t pareado bilateral, com correção de
  Holm dentro de cada tabela, e o sinal de cada diferença;
- McNemar com correção de Holm aplicado a cada execução, com a contagem das
  execuções em que cada par difere.

Funções puras, sem leitura de arquivos e sem GPU. O *bootstrap* é feito por
contagem de padrões: cada notícia tem um padrão (rótulo e predição em cada
execução), e reamostrar as notícias com reposição equivale a sortear as
contagens dos padrões de uma multinomial. É exato e não depende do número de
notícias.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import BOOTSTRAP_ITERS, SEED

HALF_POINT = 0.005  # meio ponto de F1 macro (regra das hipóteses H3a e H3b)


# -- Métricas a partir de contagens ---------------------------------------------
def _f1_macro_from_counts(tp, fp, fn, tn):
    """F1 macro binário a partir das quatro contagens (vetorizado; 0/0 = 0)."""
    tp, fp, fn, tn = (np.asarray(a, dtype=float) for a in (tp, fp, fn, tn))
    d1 = 2 * tp + fp + fn
    d0 = 2 * tn + fn + fp
    f1_1 = np.divide(2 * tp, d1, out=np.zeros_like(d1), where=d1 > 0)
    f1_0 = np.divide(2 * tn, d0, out=np.zeros_like(d0), where=d0 > 0)
    return (f1_1 + f1_0) / 2.0


def _accuracy_from_counts(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(a, dtype=float) for a in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    return np.divide(tp + tn, n, out=np.zeros_like(n), where=n > 0)


_METRICS = {"f1_macro": _f1_macro_from_counts, "accuracy": _accuracy_from_counts}


def binary_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    """(TP, FP, FN, TN) com a classe 1 (falsa) como positiva."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    return (
        int(((y == 1) & (p == 1)).sum()),
        int(((y == 0) & (p == 1)).sum()),
        int(((y == 1) & (p == 0)).sum()),
        int(((y == 0) & (p == 0)).sum()),
    )


def f1_macro(y_true, y_pred) -> float:
    """F1 macro binário (igual a `sklearn.metrics.f1_score(average="macro")`)."""
    return float(_f1_macro_from_counts(*binary_counts(y_true, y_pred)))


def accuracy(y_true, y_pred) -> float:
    return float(_accuracy_from_counts(*binary_counts(y_true, y_pred)))


def per_class_metrics(y_true, y_pred) -> dict[str, float]:
    """Revocação e precisão por classe (0 = verdadeira, 1 = falsa)."""
    tp, fp, fn, tn = binary_counts(y_true, y_pred)

    def _div(a, b):
        return float(a / b) if b > 0 else 0.0

    return {
        "revocacao_verdadeira": _div(tn, tn + fp),
        "revocacao_falsa": _div(tp, tp + fn),
        "precisao_verdadeira": _div(tn, tn + fn),
        "precisao_falsa": _div(tp, tp + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


# -- Resumo entre execuções -----------------------------------------------------
def summarize_runs(values: Sequence[float]) -> dict[str, float]:
    """Média, desvio-padrão amostral (n − 1), mínimo e máximo."""
    v = np.asarray(list(values), dtype=float)
    n = int(v.size)
    return {
        "n": n,
        "media": float(v.mean()) if n else float("nan"),
        "dp": float(v.std(ddof=1)) if n > 1 else float("nan"),
        "min": float(v.min()) if n else float("nan"),
        "max": float(v.max()) if n else float("nan"),
    }


def paired_t(diffs: Sequence[float], confidence: float = 0.95) -> dict[str, float]:
    """Teste t pareado bilateral sobre as diferenças (uma por semente).

    Devolve média, desvio-padrão, intervalo de confiança da média (t, n − 1
    graus de liberdade), estatística t, valor de p e a contagem de sinais.
    Com desvio-padrão zero (todas as diferenças iguais), t e p ficam
    indefinidos (NaN) e o intervalo se reduz à própria média.
    """
    from scipy import stats

    d = np.asarray(list(diffs), dtype=float)
    n = int(d.size)
    out = {
        "n": n,
        "media": float(d.mean()) if n else float("nan"),
        "dp": float(d.std(ddof=1)) if n > 1 else float("nan"),
        "ic_lo": float("nan"), "ic_hi": float("nan"),
        "t": float("nan"), "p": float("nan"),
        "n_negativas": int((d < 0).sum()),
        "n_positivas": int((d > 0).sum()),
        "n_zero": int((d == 0).sum()),
    }
    if n < 2:
        return out
    sd = out["dp"]
    if sd == 0 or not np.isfinite(sd):
        out["ic_lo"] = out["ic_hi"] = out["media"]
        return out
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    out["ic_lo"] = out["media"] - tcrit * se
    out["ic_hi"] = out["media"] + tcrit * se
    out["t"] = out["media"] / se
    out["p"] = float(2.0 * stats.t.sf(abs(out["t"]), df=n - 1))
    return out


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Correção de Holm (descendente, com monotonicidade). NaN fica NaN e não conta."""
    p = np.asarray(list(pvalues), dtype=float)
    adj = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return adj
    order = ok[np.argsort(p[ok], kind="stable")]
    m = order.size
    vals = (m - np.arange(m)) * p[order]
    adj[order] = np.minimum(np.maximum.accumulate(vals), 1.0)
    return adj


# -- Bootstrap por contagem de padrões ------------------------------------------
def _as_matrix(preds) -> np.ndarray:
    """Predições de K execuções como matriz [K, N] de inteiros."""
    if isinstance(preds, Mapping):
        preds = [preds[k] for k in preds]
    m = np.asarray([np.asarray(p).astype(int) for p in preds])
    if m.ndim == 1:
        m = m[None, :]
    return m


def _patterns(y_true, mat: np.ndarray):
    """Padrões distintos de (rótulo, predições) e a frequência de cada um."""
    y = np.asarray(y_true).astype(int)
    if mat.shape[1] != y.shape[0]:
        raise ValueError(f"predições com {mat.shape[1]} notícias; rótulos com {y.shape[0]}")
    rows = np.column_stack([y, mat.T])
    uniq, counts = np.unique(rows, axis=0, return_counts=True)
    return uniq[:, 0], uniq[:, 1:].T, counts  # y_u [U], preds_u [K, U], counts [U]


def _metric_by_run(y_u, preds_u, weights, metric: str) -> np.ndarray:
    """Métrica de cada execução dada a contagem de cada padrão.

    weights: [B, U] (contagens por reamostragem). Devolve [B, K].
    """
    fn_metric = _METRICS[metric]
    w = np.asarray(weights, dtype=float)
    pos = (y_u == 1).astype(float)
    neg = 1.0 - pos
    out = np.empty((w.shape[0], preds_u.shape[0]))
    for k in range(preds_u.shape[0]):
        p1 = (preds_u[k] == 1).astype(float)
        p0 = 1.0 - p1
        tp = w @ (pos * p1)
        fp = w @ (neg * p1)
        fn = w @ (pos * p0)
        tn = w @ (neg * p0)
        out[:, k] = fn_metric(tp, fp, fn, tn)
    return out


def _resampled_run_means(y_true, preds, n_boot: int, rng, metric: str) -> np.ndarray:
    """Média entre execuções da métrica, em cada reamostragem das notícias. [B]"""
    mat = _as_matrix(preds)
    y_u, preds_u, counts = _patterns(y_true, mat)
    n = int(counts.sum())
    w = rng.multinomial(n, counts / n, size=n_boot)
    return _metric_by_run(y_u, preds_u, w, metric).mean(axis=1)


def bootstrap_mean_ci(
    y_true,
    preds,
    metric: str = "f1_macro",
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
    percentile: tuple[float, float] = (2.5, 97.5),
) -> tuple[float, float]:
    """IC por *bootstrap* da média da métrica entre execuções.

    Cada reamostragem das notícias (com reposição) calcula a métrica de cada
    execução e tira a média. Com uma execução só, é o *bootstrap* usual.

    Args:
        preds: sequência (ou dicionário) com as predições de cada execução,
            todas nas mesmas notícias e na mesma ordem de `y_true`.
    """
    rng = np.random.default_rng(seed)
    means = _resampled_run_means(y_true, preds, n_boot, rng, metric)
    return float(np.percentile(means, percentile[0])), float(np.percentile(means, percentile[1]))


def bootstrap_diff_ci(
    y_true_a,
    preds_a,
    y_true_b,
    preds_b,
    paired_examples: bool,
    metric: str = "f1_macro",
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
    percentile: tuple[float, float] = (2.5, 97.5),
) -> tuple[float, float]:
    """IC por *bootstrap* da diferença A − B entre as médias das execuções.

    paired_examples=True: A e B estão nas MESMAS notícias, na mesma ordem
    (ex.: texto original e texto mascarado do mesmo teste), e cada
    reamostragem usa as mesmas notícias nos dois lados.
    paired_examples=False: conjuntos de teste diferentes (ex.: teste em
    distribuição e outro corpus), reamostrados de forma independente.
    """
    rng = np.random.default_rng(seed)
    ma, mb = _as_matrix(preds_a), _as_matrix(preds_b)
    if paired_examples:
        ya, yb = np.asarray(y_true_a).astype(int), np.asarray(y_true_b).astype(int)
        if ya.shape != yb.shape:
            raise ValueError("pareamento por notícia exige o mesmo número de notícias")
        rows = np.column_stack([ya, ma.T, yb, mb.T])
        uniq, counts = np.unique(rows, axis=0, return_counts=True)
        ka = ma.shape[0]
        n = int(counts.sum())
        w = rng.multinomial(n, counts / n, size=n_boot)
        va = _metric_by_run(uniq[:, 0], uniq[:, 1:1 + ka].T, w, metric).mean(axis=1)
        vb = _metric_by_run(uniq[:, 1 + ka], uniq[:, 2 + ka:].T, w, metric).mean(axis=1)
    else:
        va = _resampled_run_means(y_true_a, ma, n_boot, rng, metric)
        vb = _resampled_run_means(y_true_b, mb, n_boot, rng, metric)
    d = va - vb
    return float(np.percentile(d, percentile[0])), float(np.percentile(d, percentile[1]))


# -- Leitura da regra de meio ponto ---------------------------------------------
def half_point_reading(mean_diff: float, ci_lo: float, ci_hi: float,
                       threshold: float = HALF_POINT) -> str:
    """Leitura de uma diferença (em F1, não em pontos) pela regra de meio ponto.

    - "queda acima de meio ponto": a média fica abaixo de −limiar;
    - "dentro de meio ponto": a média fica em −limiar ou acima;
    - acrescenta ", no limite" quando o intervalo de confiança cruza −limiar.
    """
    if not np.isfinite(mean_diff):
        return "sem valor"
    base = "queda acima de meio ponto" if mean_diff < -threshold else "dentro de meio ponto"
    if np.isfinite(ci_lo) and np.isfinite(ci_hi) and ci_lo < -threshold < ci_hi:
        base += ", no limite"
    return base


# -- McNemar por execução -------------------------------------------------------
def mcnemar_by_run(
    y_true,
    predictions_by_run: Mapping[int, Mapping[str, Iterable[int]]],
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """McNemar com Holm em cada execução e o resumo por par.

    Args:
        predictions_by_run: {semente: {classificador: predições}}; os mesmos
            classificadores em todas as execuções.

    Returns:
        (por_execucao, resumo). `por_execucao` tem uma linha por semente e
        par (contagens discordantes, p, p de Holm). `resumo` tem uma linha por
        par, com o número de execuções em que o par difere (p de Holm < alpha),
        o menor e o maior p de Holm e as contagens médias.
    """
    from .significance_tests import mcnemar_pair

    y = np.asarray(y_true)
    rows = []
    for run, preds in predictions_by_run.items():
        names = list(preds)
        run_rows = []
        for a, b in combinations(names, 2):
            p, a_only, b_only = mcnemar_pair(y, np.asarray(preds[a]), np.asarray(preds[b]))
            run_rows.append({"semente": run, "A": a, "B": b,
                             "so_A_acerta": a_only, "so_B_acerta": b_only, "p": float(p)})
        adj = holm([r["p"] for r in run_rows])
        for r, pa in zip(run_rows, adj):
            r["p_holm"] = float(pa)
            r["difere"] = bool(pa < alpha)
        rows.extend(run_rows)
    por_execucao = pd.DataFrame(rows)
    if por_execucao.empty:
        return por_execucao, pd.DataFrame()
    g = por_execucao.groupby(["A", "B"], sort=False)
    resumo = g.agg(
        execucoes=("semente", "count"),
        execucoes_em_que_difere=("difere", "sum"),
        p_holm_min=("p_holm", "min"),
        p_holm_max=("p_holm", "max"),
        so_A_acerta_media=("so_A_acerta", "mean"),
        so_B_acerta_media=("so_B_acerta", "mean"),
    ).reset_index()
    resumo["execucoes_em_que_difere"] = resumo["execucoes_em_que_difere"].astype(int)
    return por_execucao, resumo


__all__ = [
    "HALF_POINT",
    "binary_counts",
    "f1_macro",
    "accuracy",
    "per_class_metrics",
    "summarize_runs",
    "paired_t",
    "holm",
    "bootstrap_mean_ci",
    "bootstrap_diff_ci",
    "half_point_reading",
    "mcnemar_by_run",
]
