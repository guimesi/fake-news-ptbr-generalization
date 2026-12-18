"""Testes do desempenho por ano e por fonte nas execuções por semente (dados sintéticos, CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from fakerecogna2.evaluation import year_source as ys


def test_year_groups_min_n_and_merge():
    years = np.array([2014] * 3 + [2015] * 12 + [2016] * 10 + [2019] * 11 + [2020] * 9 + [np.nan] * 5)
    g = ys.year_groups(years, min_n=10, merge=(2014, 2018))
    # 2014 e 2020 ficam de fora (menos de dez); 2015 e 2016 formam um grupo só
    assert list(g) == ["2015 a 2016", "2019"]
    assert int(g["2015 a 2016"].sum()) == 22 and int(g["2019"].sum()) == 11
    assert not g["2015 a 2016"][-5:].any()          # data não lida não entra
    single = ys.year_groups(years, min_n=10, merge=None)
    assert list(single) == ["2015", "2016", "2019"]
    # um ano só no intervalo: fica com o próprio nome
    assert list(ys.year_groups(years, min_n=12, merge=(2014, 2018))) == ["2015"]


def test_source_groups_ignores_missing_and_small():
    sources = np.array(["a.com"] * 12 + ["b.org"] * 10 + ["c.net"] * 9 + [None, np.nan, "nan", ""], dtype=object)
    g = ys.source_groups(sources, min_n=10)
    assert set(g) == {"a.com", "b.org"}
    assert int(g["a.com"].sum()) == 12 and int(g["b.org"].sum()) == 10
    assert ys.has_source(sources).tolist() == [True] * 31 + [False] * 4


def test_group_rows_f1_macro_is_sklearn_on_present_classes():
    y_true = np.array([1] * 10 + [0] * 6 + [1] * 6)
    y_pred = y_true.copy()
    y_pred[0] = 0            # um erro no grupo só de falsas
    y_pred[12] = 1           # um erro no grupo misto
    groups = {"so_falsas_com_erro": np.arange(22) < 10,
              "misto": np.arange(22) >= 10,
              "so_falsas_sem_erro": (np.arange(22) >= 1) & (np.arange(22) < 10)}
    rows = {r["grupo"]: r for r in ys.group_rows(y_true, y_pred, groups)}
    a = rows["so_falsas_com_erro"]
    assert (a["N"], a["N_verdadeiras"], a["N_falsas"], a["erros"]) == (10, 0, 10, 1)
    assert a["acuracia"] == pytest.approx(0.9) and a["taxa_de_erro"] == pytest.approx(0.1)
    assert a["F1_macro"] == pytest.approx((2 * 9 / 19) / 2)     # classe ausente entra com F1 zero
    assert rows["so_falsas_sem_erro"]["F1_macro"] == pytest.approx(1.0)
    m = groups["misto"]
    assert rows["misto"]["F1_macro"] == pytest.approx(f1_score(y_true[m], y_pred[m], average="macro"))
    assert (rows["misto"]["N_verdadeiras"], rows["misto"]["N_falsas"]) == (6, 6)


def test_summary_table_mean_sd_min_max():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 3)
    groups = {"g": np.ones(24, dtype=bool), "metade": np.arange(24) < 12}
    preds = {}
    for seed, n_err in ((42, 0), (7, 2), (2024, 4)):
        yp = y_true.copy()
        yp[:n_err] = 1 - yp[:n_err]
        preds[seed] = {"ens3": yp, "outro": y_true.copy()}
    by_seed = ys.by_seed_table(y_true, preds, groups, classifiers=["ens3"])
    assert set(by_seed["classificador"]) == {"ens3"} and len(by_seed) == 6
    s = ys.summary_table(by_seed).set_index("grupo")
    assert s.loc["g", "n_execucoes"] == 3 and s.loc["g", "N"] == 24
    assert s.loc["g", "erros_media"] == pytest.approx(2.0)
    assert s.loc["g", "erros_dp"] == pytest.approx(2.0)          # desvio-padrão amostral de 0, 2, 4
    assert (s.loc["g", "erros_min"], s.loc["g", "erros_max"]) == (0, 4)
    assert s.loc["g", "acuracia_media"] == pytest.approx(1 - 2 / 24)
    assert (s.loc["metade", "N_verdadeiras"], s.loc["metade", "N_falsas"]) == (8, 4)
    broken = by_seed.copy()
    broken.loc[broken.index[0], "N"] = 99
    with pytest.raises(ValueError):
        ys.summary_table(broken)


def test_coverage_row_counts_and_overlap():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    has = np.array([True, True, True, True, False, False])
    groups = {"a": np.array([True, True, False, False, False, False]),
              "b": np.array([False, False, True, False, False, False])}
    c = ys.coverage_row("fonte", y_true, has, groups)
    assert (c["N_teste"], c["com_o_dado"], c["sem_o_dado"]) == (6, 4, 2)
    assert (c["nos_grupos"], c["nos_grupos_verdadeiras"], c["nos_grupos_falsas"]) == (3, 2, 1)
    assert c["com_o_dado_fora_dos_grupos"] == 1 and c["grupos"] == 2
    with pytest.raises(ValueError):
        ys.coverage_row("fonte", y_true, has, {**groups, "c": np.array([True] + [False] * 5)})
    with pytest.raises(ValueError):
        ys.coverage_row("fonte", y_true, has, {"d": np.array([False] * 5 + [True])})


def test_by_seed_table_is_one_row_per_seed_classifier_group():
    y_true = np.array([0, 1] * 10)
    groups = {"x": np.arange(20) < 10, "y": np.arange(20) >= 10}
    preds = {s: {"ens3": y_true.copy(), "bert_ft": 1 - y_true} for s in (42, 7)}
    t = ys.by_seed_table(y_true, preds, groups)
    assert len(t) == 2 * 2 * 2
    assert t[t["classificador"] == "bert_ft"]["acuracia"].eq(0.0).all()
    assert isinstance(t, pd.DataFrame) and set(t["semente"]) == {42, 7}
