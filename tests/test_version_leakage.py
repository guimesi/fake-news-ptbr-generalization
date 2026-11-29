"""Testes da auditoria de vazamento Abstrativa ↔ Extrativa (DataFrames sintéticos)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fakerecogna2.data.version_leakage import (
    baseline_leakage_effect,
    class_by_year,
    flag_extrativa_rows,
    news_key,
    overlap_table,
)


def _versions():
    n = 12
    abst = pd.DataFrame({
        "title": [f"Notícia {i}" for i in range(n)],
        "url": [f"https://site{i % 3}.com/{i}" for i in range(n)],
        "text": [f"texto abstrativo da notícia {i} com várias palavras" for i in range(n)],
        "label_enc": [i % 2 for i in range(n)],
        "date_parsed": pd.to_datetime(
            [f"202{i % 3}-01-01" for i in range(n - 2)] + [None, None]),
    })
    # Extrativa: mesmas notícias em outra ordem; classe fake (1) com texto
    # idêntico, classe real (0) com resumo diferente; uma notícia só da extrativa.
    order = list(range(n))[::-1]
    extr = abst.iloc[order].reset_index(drop=True).copy()
    extr.loc[extr["label_enc"] == 0, "text"] = (
        extr.loc[extr["label_enc"] == 0, "title"] + " resumo extrativo diferente")
    extr.loc[len(extr)] = {
        "title": "Só na extrativa", "url": "https://x.com/only", "text": "texto exclusivo",
        "label_enc": 0, "date_parsed": pd.NaT,
    }
    return abst, extr


def test_news_key_matches_across_versions_regardless_of_order():
    abst, extr = _versions()
    assert set(news_key(abst)) <= set(news_key(extr))
    assert len(set(news_key(extr)) - set(news_key(abst))) == 1


def test_news_key_uses_text_for_fake_and_title_for_real():
    abst, _ = _versions()
    k = news_key(abst)
    assert k[abst["label_enc"] == 1].str.startswith("sha:").all()
    assert k[abst["label_enc"] == 0].str.startswith("t:").all()
    # verdadeira sem título cai para o texto
    abst.loc[0, "title"] = None
    assert news_key(abst)[0].startswith("sha:")
    # duas alegações falsas com o mesmo título e URL recebem chaves distintas
    two = abst[abst["label_enc"] == 1].head(2).copy()
    two["title"] = "mesma checagem"
    two["url"] = "https://lupa.uol.com.br/checagem"
    assert news_key(two).nunique() == 2


def test_flags_place_each_original_in_exactly_one_partition():
    abst, extr = _versions()
    idx_tr, idx_vl, idx_te = np.arange(0, 8), np.arange(8, 10), np.arange(10, 12)
    flags = flag_extrativa_rows(abst, extr, idx_tr, idx_vl, idx_te)
    assert len(flags) == len(extr)
    parts = flags[["orig_in_train", "orig_in_val", "orig_in_test", "orig_absent"]].sum(axis=1)
    assert (parts == 1).all()
    assert flags["orig_in_train"].sum() == 8
    assert flags["orig_absent"].sum() == 1
    # fake com original no treino => texto idêntico; real => texto diferente
    fake_tr = flags[(flags["label_enc"] == 1) & flags["orig_in_train"]]
    real_tr = flags[(flags["label_enc"] == 0) & flags["orig_in_train"]]
    assert fake_tr["text_identical_train"].all()
    assert not real_tr["text_identical_train"].any()
    # limpa = fora de treino e validação (teste + ausente)
    assert flags["clean_eval"].sum() == 2 + 1


def test_overlap_table_has_total_and_classes():
    abst, extr = _versions()
    flags = flag_extrativa_rows(abst, extr, np.arange(0, 8), np.arange(8, 10), np.arange(10, 12))
    tab = overlap_table(flags)
    assert list(tab["classe"]) == ["total", "real", "fake"]
    assert tab.loc[tab["classe"] == "total", "n_orig_in_train"].item() == 8
    assert tab.loc[tab["classe"] == "total", "N_extrativa"].item() == len(extr)


def test_baseline_effect_returns_all_slices():
    abst, extr = _versions()
    idx_tr, idx_vl, idx_te = np.arange(0, 8), np.arange(8, 10), np.arange(10, 12)
    flags = flag_extrativa_rows(abst, extr, idx_tr, idx_vl, idx_te)
    eff = baseline_leakage_effect(
        abst["text"].iloc[idx_tr].tolist(), abst["label_enc"].iloc[idx_tr].to_numpy(),
        abst["text"].iloc[idx_te].tolist(), abst["label_enc"].iloc[idx_te].to_numpy(),
        extr["text"].tolist(), flags, tfidf_kwargs={"max_features": 50},
    )
    assert len(eff) == 7
    assert eff.loc[eff["fatia"].str.startswith("Extrativa inteira"), "N"].item() == len(extr)
    assert eff["F1"].between(0, 1).all()


def test_class_by_year_includes_missing_dates_and_flags_shared_years():
    abst, _ = _versions()
    tab = class_by_year(abst, "abstrativa")
    assert "sem data" in set(tab["ano"])
    assert tab.loc[tab["ano"] == "sem data", "N"].item() == 2
    assert tab["N"].sum() == len(abst)
    assert {"versao", "particao", "ambas_classes"} <= set(tab.columns)
