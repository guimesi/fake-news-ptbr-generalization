"""Testes dos controles temporais: janela e mascaramento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fakerecogna2.evaluation.temporal_window import (
    build_conditions,
    describe_condition,
    random_control,
    select_window,
    subsample_balanced,
    tfidf_logreg_eval,
)
from fakerecogna2.preprocessing.temporal_masking import mask_corpus, mask_temporal_cues
from fakerecogna2.preprocessing.text_cleaning import preprocess_base


@pytest.fixture
def corpus() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    years = rng.choice([2018, 2019, 2020, 2021, 2022, None], size=n, p=[.1, .1, .3, .3, .1, .1])
    label = np.where(pd.isna(years), rng.integers(0, 2, n),
                     np.where(np.isin(years.astype(float), [2020.0, 2021.0]), rng.choice([0, 0, 0, 1], n), 1))
    return pd.DataFrame({
        "text_proc": [f"noticia numero {i} palavras {'fake' if l else 'real'} exemplo texto" for i, l in enumerate(label)],
        "label_enc": label.astype(int),
        "date_parsed": pd.to_datetime([None if y is None else f"{int(y)}-06-01" for y in years]),
    })


def test_select_window_keeps_only_dated_rows_in_years(corpus):
    w = select_window(corpus, (2020, 2021))
    assert set(w["ano"]) <= {2020, 2021}
    assert w["date_parsed"].notna().all()
    assert len(w) < len(corpus)


def test_subsample_balanced_equalizes_classes(corpus):
    w = select_window(corpus, (2020, 2021))
    b = subsample_balanced(w, seed=1)
    vc = b["label_enc"].value_counts()
    assert vc[0] == vc[1] == w["label_enc"].value_counts().min()


def test_random_control_matches_counts_and_raises_when_short(corpus):
    c = random_control(corpus, {0: 30, 1: 20}, seed=3)
    assert c["label_enc"].value_counts().to_dict() == {0: 30, 1: 20}
    with pytest.raises(ValueError):
        random_control(corpus, {0: 10_000}, seed=3)


def test_build_conditions_sizes_and_pos_full(corpus):
    conds = build_conditions(corpus, (2020, 2021), seed=5)
    assert set(conds) == {"window_unbalanced", "window_balanced", "control_unbalanced", "control_balanced"}
    wu, cu = conds["window_unbalanced"], conds["control_unbalanced"]
    assert len(wu) == len(cu)
    assert wu["label_enc"].value_counts().to_dict() == cu["label_enc"].value_counts().to_dict()
    assert len(conds["window_balanced"]) == len(conds["control_balanced"])
    for d in conds.values():
        assert "pos_full" in d.columns and d["pos_full"].between(0, len(corpus) - 1).all()
        assert d.index.equals(pd.RangeIndex(len(d)))
    desc = describe_condition(wu, "window_unbalanced")
    assert desc["N"] == desc["N_real"] + desc["N_fake"]


def test_tfidf_logreg_eval_returns_predictions(corpus):
    X = corpus["text_proc"].tolist(); y = corpus["label_enc"].to_numpy()
    r = tfidf_logreg_eval(X[:300], y[:300], X[300:], y[300:], tfidf_kwargs={"max_features": 100})
    assert len(r["y_pred"]) == 100 and 0 <= r["F1"] <= 1


def test_mask_temporal_cues_covers_numeric_and_textual_forms():
    t = ("Em 10/09/2020 13h20, na terça-feira, o ministro disse ontem que em 15 de outubro de 2021 "
         "e em setembro haverá anúncio; jan. de 2019.")
    m, n = mask_temporal_cues(t)
    assert n >= 7
    for cue in ["10/09/2020", "13h20", "terça-feira", "ontem", "outubro", "setembro", "2019", "jan."]:
        assert cue not in m
    assert "ministro" in m and "anúncio" in m


def test_mask_token_survives_preprocessing_and_no_false_positives():
    m, _ = mask_temporal_cues("Reunião em maio.")
    assert "datamask" in preprocess_base(m)
    clean, n = mask_temporal_cues("A Comissão aprovou o projeto de lei.")
    assert n == 0 and clean == "A Comissão aprovou o projeto de lei."
    # sem falso positivo em números que não são datas nem anos
    _, n = mask_temporal_cues("Foram 350 casos e 12 mortes.")
    assert n == 0


def test_mask_corpus_reports_coverage():
    masked, cov = mask_corpus(["hoje choveu", "sem pista", "em 2020 e 2021"])
    assert cov["n_docs"] == 3 and cov["docs_com_substituicao"] == 2 and cov["substituicoes_total"] == 3
    assert masked[1] == "sem pista"
