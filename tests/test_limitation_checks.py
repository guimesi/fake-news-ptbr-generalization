"""Testes das conferências das limitações declaradas (dados sintéticos, CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from fakerecogna2.evaluation import limitation_checks as lc
from fakerecogna2.statistics.multirun import f1_macro


@pytest.fixture
def fakebr() -> pd.DataFrame:
    """Corpus de pares: arquivo N.txt na classe falsa e N.txt na verdadeira."""
    rows = []
    for label in ("fake", "real"):
        for k in range(1, 101):
            word = "boato" if label == "fake" else "materia"
            rows.append({"text": f"Texto {k} {word} {word} sobre o assunto numero {k}",
                         "label": label, "source_file": f"{k}.txt"})
    return pd.DataFrame(rows)


def test_fakebr_split_positions_matches_split_of_texts(fakebr):
    texts, y, pair = lc.fakebr_prepare(fakebr)
    assert set(y) == {0, 1} and y[:100].tolist() == [1] * 100  # falsa = 1
    assert pair[0] == "1" and pair[199] == "100"
    tr, vl, te = lc.fakebr_split_positions(y, split_seed=42)
    # as mesmas chamadas de train_on_fakebr_eval_main, feitas sobre os textos
    Xtr, Xtmp, _, ytmp = train_test_split(texts, y, test_size=0.30, stratify=y, random_state=42)
    Xvl, Xte, _, _ = train_test_split(Xtmp, ytmp, test_size=2 / 3, stratify=ytmp, random_state=42)
    assert [texts[i] for i in tr] == Xtr
    assert [texts[i] for i in vl] == Xvl
    assert [texts[i] for i in te] == Xte
    assert (len(tr), len(vl), len(te)) == (140, 20, 40)
    assert not (set(tr) & set(te)) and not (set(vl) & set(te))


def test_pair_exposure_locates_the_other_news_of_the_pair():
    pair = np.array(["1", "2", "3", "1", "2", "3"])
    y = np.array([1, 1, 1, 0, 0, 0])
    expo = lc.pair_exposure(pair, y, idx_tr=[0, 4], idx_vl=[2], idx_te=[3, 1, 5])
    assert expo["par_em"].tolist() == ["treinamento", "treinamento", "validacao"]
    assert expo["y_true"].tolist() == [0, 1, 0]
    sozinho = lc.pair_exposure(np.array(["1", "9"]), np.array([1, 0]), [0], [], [1])
    assert sozinho["par_em"].tolist() == ["ausente"]


def test_logreg_inverse_and_rows(fakebr):
    texts, y, _ = lc.fakebr_prepare(fakebr)
    tr, _, te = lc.fakebr_split_positions(y, split_seed=42)
    main = ["boato boato circula", "materia materia publicada", "boato sobre assunto"]
    res = lc.logreg_inverse(texts, y, tr, te, main, seed=42)
    assert res["prob_fake_fakebr_teste"].shape == (len(te),)
    assert res["prob_fake_teste_principal"].shape == (3,)
    pred = lc.pred_from_prob(res["prob_fake_fakebr_teste"])
    row = lc.performance_row(y[te], pred)
    assert row["N"] == len(te) and row["F1_macro"] == pytest.approx(1.0)
    assert lc.pred_from_prob(res["prob_fake_teste_principal"]).tolist() == [1, 0, 1]
    cal = lc.calibration_row(y[te], res["prob_fake_fakebr_teste"])
    assert 0.0 <= cal["ECE"] <= 1.0 and np.isnan(cal["confianca_media_nos_erros"])


def test_calibration_row_matches_ood_function():
    from fakerecogna2.evaluation.cross_dataset import calibration_confidence_ood

    rng = np.random.default_rng(0)
    p = rng.uniform(size=300)
    y = (rng.uniform(size=300) < p).astype(int)
    mine = lc.calibration_row(y, p)
    ref = calibration_confidence_ood([{"model": "m", "y_true": y, "y_probs": lc.prob_matrix(p)}],
                                     save_as=None).iloc[0]
    assert mine["ECE"] == pytest.approx(ref["ECE"], abs=1e-4)
    assert mine["Brier"] == pytest.approx(ref["Brier"], abs=1e-4)
    assert mine["confianca_media_nos_erros"] == pytest.approx(ref["mean_conf_on_errors"], abs=1e-4)


def test_shared_source_flags_and_groups():
    urls = ["http://a/x", "http://a/x/", "http://a/x#topo", None, "http://b", " http://b ", "nan", "http://c"]
    flags = lc.shared_source_flags(urls, idx_tr=[0, 4], idx_vl=[7], idx_te=[1, 2, 3, 5, 6])
    assert flags["n_no_treinamento"].tolist() == [1, 1, 0, 1, 0]
    assert flags["tem_endereco"].tolist() == [True, True, False, True, False]
    assert flags["checagem_em_comum"].tolist() == [True, True, False, True, False]
    so_val = lc.shared_source_flags(urls, idx_tr=[0], idx_vl=[7], idx_te=[7])
    assert so_val["n_na_validacao"].tolist() == [1] and so_val["checagem_em_comum"].tolist() == [True]
    y = np.array([1, 1, 0, 0, 1])
    yp = np.array([1, 0, 0, 0, 1])
    shared = flags["checagem_em_comum"].to_numpy()
    rows = lc.rows_by_group(y, yp, {"todas": np.ones(5, bool), "sem": ~shared, "vazio": np.zeros(5, bool)})
    assert [r["grupo"] for r in rows] == ["todas", "sem"]
    assert rows[0]["F1_macro"] == pytest.approx(f1_macro(y, yp)) and rows[1]["N"] == 2


def test_year_probe_categorical_sees_what_the_number_misses():
    rng = np.random.default_rng(1)
    n = 1200
    years = rng.choice([2018.0, 2019.0, 2020.0, 2021.0, np.nan], size=n)
    # relação não monotônica: 2018 e 2020 falsas, 2019 e 2021 verdadeiras, sem data ao acaso
    y = np.where(np.isnan(years), rng.integers(0, 2, n), np.isin(years, [2018.0, 2020.0]).astype(int))
    idx = rng.permutation(n)
    tab = lc.year_probe(years, y, idx[:900], idx[900:], seed=42).set_index("sonda")
    num = tab.loc["ano como número e indicador de data não lida"]
    cat = tab.loc["ano como categoria (um indicador por ano e um para a data não lida)"]
    dated = tab.loc["ano como categoria; treinamento e teste só com data lida"]
    assert num["n_atributos"] == 2 and cat["n_atributos"] == 5 and dated["n_atributos"] == 4
    assert cat["F1_macro"] > num["F1_macro"] + 0.15
    assert dated["F1_macro"] == pytest.approx(1.0)
    assert dated["N_teste"] < cat["N_teste"]


def test_window_resampling_runs_and_summarizes():
    rng = np.random.default_rng(0)
    n = 600
    years = rng.choice([2019, 2020, 2021, None], size=n, p=[.2, .35, .35, .1])
    in_win = np.isin(np.array([0 if v is None else v for v in years]), [2020, 2021])
    label = np.where(in_win, rng.choice([0, 0, 1], n), rng.integers(0, 2, n))
    df = pd.DataFrame({
        "text_proc": [f"noticia {i} {'boato' if lab else 'materia'} exemplo texto" for i, lab in enumerate(label)],
        "label_enc": label.astype(int),
        "date_parsed": pd.to_datetime([None if v is None else f"{int(v)}-06-01" for v in years]),
    })
    per = lc.window_resampling_logreg(df, draws=[0, 1, 42])
    assert len(per) == 12 and set(per["sorteio"]) == {0, 1, 42}
    assert set(per["condicao"]) == {"window_unbalanced", "window_balanced",
                                    "control_unbalanced", "control_balanced"}
    again = lc.window_resampling_logreg(df, draws=[42])
    assert np.allclose(per[per["sorteio"] == 42]["F1"].to_numpy(), again["F1"].to_numpy())
    summ = lc.window_resampling_summary(per)
    assert summ["amostra"].tolist() == ["proporção original", "balanceada"]
    assert (summ["n_sorteios"] == 3).all()
    tot = summ[["n_acima_de_meio_ponto", "n_entre_menos_meio_e_meio_ponto", "n_abaixo_de_menos_meio_ponto"]].sum(axis=1)
    assert (tot == 3).all()


def test_summaries_and_paired_difference():
    by_seed = pd.DataFrame({
        "semente": [42, 42, 7, 7, 2024, 2024],
        "classificador": ["ens2"] * 6,
        "grupo": ["a", "b"] * 3,
        "F1_macro": [0.90, 0.80, 0.92, 0.81, 0.94, 0.82],
    })
    summ = lc.summarize_by(by_seed, ["classificador", "grupo"], ["F1_macro"])
    a = summ[summ["grupo"] == "a"].iloc[0]
    assert a["n_execucoes"] == 3 and a["F1_macro_media"] == pytest.approx(0.92)
    assert a["F1_macro_dp"] == pytest.approx(0.02)
    diff = lc.paired_difference(by_seed, ["classificador"], "grupo", "a", "b", "F1_macro").iloc[0]
    assert diff["media"] == pytest.approx(0.11) and diff["n_positivas"] == 3
    assert diff["ic_lo"] < 0.11 < diff["ic_hi"] and diff["p"] < 0.05
    um = lc.paired_difference(by_seed[by_seed["semente"] == 42], ["classificador"], "grupo", "a", "b", "F1_macro")
    assert um.iloc[0]["n_execucoes"] == 1 and np.isnan(um.iloc[0]["p"])


def test_load_predictions_and_inverse_run(tmp_path):
    idx_te = np.array([30, 10, 20])
    pred_dir = tmp_path / "seed_42" / "predictions"
    pred_dir.mkdir(parents=True)
    pd.DataFrame({"test_pos": [0, 1, 2], "pos_full": [30, 10, 20], "y_true": [1, 0, 1],
                  "pred_tfidf_logreg": [1, 0, 0], "prob_fake_tfidf_logreg": [.9, .2, .4]}
                 ).to_csv(pred_dir / "preds_iid_baselines.csv", index=False)
    pd.DataFrame({"test_pos": [2, 0, 1], "y_true": [1, 1, 0], "y_pred": [1, 1, 1], "p_fake": [.8, .7, .6]}
                 ).to_csv(pred_dir / "preds_bert_ft_clean_iid.csv", index=False)
    y, preds = lc.load_iid_predictions(pred_dir, idx_te)
    assert y.tolist() == [1, 0, 1]
    assert preds["tfidf_logreg"].tolist() == [1, 0, 0] and preds["bert_ft"].tolist() == [1, 1, 1]
    assert lc.load_inverse_run(tmp_path / "seed_42") is None
    for name in ("preds_inverse_fakebr_indomain.csv", "preds_inverse_main_test.csv"):
        pd.DataFrame({"pos_full": [1, 2, 3, 4], "y_true": [1, 0, 1, 0],
                      "pred_ens2": [1, 0, 0, 0], "prob_fake_ens2": [.9, .1, .4, .2],
                      "pred_bert_ft": [1, 0, 1, 1], "prob_fake_bert_ft": [.8, .3, .7, .6]}
                     ).to_csv(pred_dir / name, index=False)
    (tmp_path / "seed_42" / "manifest_17_cross_dataset_inverse.json").write_text(
        '{"valores": {"epocas_rodadas": {"ens2": {"CNN": 15, "LSTM": 8}, "bert_ft": 5}}, '
        '"argumentos": {"epochs_deep": 15, "epochs_bert": 5}, "codigo_sha256": "abc"}', encoding="utf-8")
    run = lc.load_inverse_run(tmp_path / "seed_42")
    rows = pd.DataFrame(lc.inverse_rows(run, 42))
    assert len(rows) == 4 and set(rows["classificador"]) == {"ens2", "bert_ft"}
    assert set(rows["avaliacao"]) == set(lc.INVERSE_EVALS.values())
    assert lc.epochs_flat(run["epocas"]) == {"epocas_cnn": 15, "epocas_lstm": 8, "epocas_bert_ft": 5}
