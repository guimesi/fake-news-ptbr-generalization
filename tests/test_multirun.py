"""Estatística das execuções por semente (`statistics/multirun.py`), com dados sintéticos."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from fakerecogna2.statistics import multirun as mr


def _synthetic(n=600, k=5, acc=0.9, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    preds = []
    for _ in range(k):
        flip = rng.rand(n) > acc
        preds.append(np.where(flip, 1 - y, y))
    return y, preds


def test_f1_macro_and_accuracy_match_sklearn():
    y, preds = _synthetic()
    for p in preds:
        assert mr.f1_macro(y, p) == pytest.approx(
            f1_score(y, p, average="macro", zero_division=0), abs=1e-12)
        assert mr.accuracy(y, p) == pytest.approx(accuracy_score(y, p), abs=1e-12)


def test_f1_macro_zero_division_is_zero():
    y = np.array([0, 0, 0, 0])
    p = np.array([0, 0, 0, 0])
    # Classe 1 sem exemplos e sem predições: F1 dela conta como 0, como no sklearn.
    assert mr.f1_macro(y, p) == pytest.approx(
        f1_score(y, p, average="macro", zero_division=0, labels=[0, 1]))


def test_per_class_metrics():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    p = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    m = mr.per_class_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 1, 3)
    assert m["revocacao_verdadeira"] == pytest.approx(0.75)
    assert m["revocacao_falsa"] == pytest.approx(0.75)
    assert m["precisao_falsa"] == pytest.approx(0.75)


def test_summarize_runs_uses_sample_sd():
    s = mr.summarize_runs([0.96, 0.95, 0.97, 0.96, 0.96])
    assert s["n"] == 5
    assert s["media"] == pytest.approx(0.96)
    assert s["dp"] == pytest.approx(np.std([0.96, 0.95, 0.97, 0.96, 0.96], ddof=1))


def test_paired_t_matches_scipy():
    from scipy import stats

    d = [-0.004, -0.006, -0.003, -0.005, -0.007]
    r = mr.paired_t(d)
    ref = stats.ttest_1samp(d, 0.0)
    assert r["p"] == pytest.approx(ref.pvalue)
    assert r["t"] == pytest.approx(ref.statistic)
    lo, hi = stats.t.interval(0.95, df=4, loc=np.mean(d), scale=stats.sem(d))
    assert (r["ic_lo"], r["ic_hi"]) == pytest.approx((lo, hi))
    assert (r["n_negativas"], r["n_positivas"], r["n_zero"]) == (5, 0, 0)


def test_paired_t_constant_differences():
    r = mr.paired_t([0.001] * 5)
    assert np.isnan(r["p"]) and np.isnan(r["t"])
    assert r["ic_lo"] == r["ic_hi"] == pytest.approx(0.001)


def test_five_runs_cannot_reach_005_with_exact_sign_test():
    """Registro do motivo do teste t: com cinco pares, o menor p exato é 0,0625."""
    from scipy import stats

    assert stats.wilcoxon([1, 2, 3, 4, 5]).pvalue == pytest.approx(0.0625)


def test_holm_matches_statsmodels_and_keeps_nan():
    from statsmodels.stats.multitest import multipletests

    p = [0.01, 0.04, 0.03, 0.20, 0.005]
    ref = multipletests(p, method="holm")[1]
    assert mr.holm(p) == pytest.approx(ref)
    adj = mr.holm([0.01, np.nan, 0.03])
    assert np.isnan(adj[1])
    assert adj[[0, 2]] == pytest.approx(multipletests([0.01, 0.03], method="holm")[1])


def test_bootstrap_single_run_close_to_index_resampling():
    y, preds = _synthetic(n=800, k=1, acc=0.9, seed=1)
    lo, hi = mr.bootstrap_mean_ci(y, preds, n_boot=4000, seed=42)
    rng = np.random.RandomState(7)
    ref = []
    for _ in range(4000):
        idx = rng.randint(0, len(y), len(y))
        ref.append(f1_score(y[idx], preds[0][idx], average="macro", zero_division=0))
    rlo, rhi = np.percentile(ref, [2.5, 97.5])
    assert lo == pytest.approx(rlo, abs=0.006)
    assert hi == pytest.approx(rhi, abs=0.006)
    point = mr.f1_macro(y, preds[0])
    assert lo < point < hi


def test_bootstrap_mean_of_runs_contains_mean_and_is_deterministic():
    y, preds = _synthetic(n=700, k=5, acc=0.92, seed=2)
    mean = float(np.mean([mr.f1_macro(y, p) for p in preds]))
    a = mr.bootstrap_mean_ci(y, preds, n_boot=2000, seed=42)
    b = mr.bootstrap_mean_ci(y, {s: p for s, p in zip((42, 7, 2024, 123, 999), preds)},
                             n_boot=2000, seed=42)
    assert a == b
    assert a[0] < mean < a[1]


def test_bootstrap_diff_paired_is_narrower_than_independent():
    y, a = _synthetic(n=900, k=5, acc=0.93, seed=3)
    rng = np.random.RandomState(4)
    # B = A com poucas notícias trocadas: pareado por notícia, a diferença varia pouco.
    b = []
    for p in a:
        q = p.copy()
        idx = rng.choice(len(y), 15, replace=False)
        q[idx] = 1 - q[idx]
        b.append(q)
    lo_p, hi_p = mr.bootstrap_diff_ci(y, a, y, b, paired_examples=True, n_boot=2000)
    lo_i, hi_i = mr.bootstrap_diff_ci(y, a, y, b, paired_examples=False, n_boot=2000)
    assert (hi_p - lo_p) < (hi_i - lo_i)
    d = float(np.mean([mr.f1_macro(y, p) for p in a]) - np.mean([mr.f1_macro(y, p) for p in b]))
    assert lo_p <= d <= hi_p


def test_bootstrap_rejects_misaligned_predictions():
    y, preds = _synthetic(n=50, k=2)
    with pytest.raises(ValueError):
        mr.bootstrap_mean_ci(y, [p[:40] for p in preds], n_boot=10)


def test_half_point_reading():
    assert mr.half_point_reading(-0.0100, -0.0120, -0.0080) == "queda acima de meio ponto"
    assert mr.half_point_reading(-0.0020, -0.0030, -0.0010) == "dentro de meio ponto"
    assert mr.half_point_reading(-0.0047, -0.0060, -0.0034) == "dentro de meio ponto, no limite"
    assert mr.half_point_reading(-0.0055, -0.0070, -0.0040) == "queda acima de meio ponto, no limite"
    assert mr.half_point_reading(0.0020, 0.0010, 0.0030) == "dentro de meio ponto"


def test_mcnemar_by_run_counts_runs_that_differ():
    rng = np.random.RandomState(5)
    n = 2000
    y = rng.randint(0, 2, n)

    def model(acc):
        return np.where(rng.rand(n) > acc, 1 - y, y)

    runs = {s: {"forte": model(0.96), "forte2": model(0.96), "fraco": model(0.85)}
            for s in (42, 7, 2024)}
    por_exec, resumo = mr.mcnemar_by_run(y, runs)
    assert len(por_exec) == 3 * 3
    assert set(resumo.columns) >= {"A", "B", "execucoes", "execucoes_em_que_difere"}
    r = resumo.set_index(["A", "B"])
    assert r.loc[("forte", "fraco"), "execucoes_em_que_difere"] == 3
    assert r.loc[("forte", "forte2"), "execucoes_em_que_difere"] == 0
    assert (resumo["execucoes"] == 3).all()
