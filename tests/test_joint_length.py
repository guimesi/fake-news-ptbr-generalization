"""Testes da retirada conjunta e do comprimento igualado (dados sintéticos, CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fakerecogna2.evaluation import joint_length as jl
from fakerecogna2.preprocessing import length_equalization as le
from fakerecogna2.statistics.multirun import f1_macro


def _corpus(n0: int, n1: int, seed: int = 0):
    """Classe 0 curta e classe 1 longa, com sobreposição; palavras numeradas."""
    rng = np.random.default_rng(seed)
    lens = np.concatenate([rng.integers(5, 60, n0), rng.integers(30, 200, n1)])
    y = np.array([0] * n0 + [1] * n1)
    order = rng.permutation(len(y))
    lens, y = lens[order], y[order]
    texts = [" ".join(f"p{k}" for k in range(n)) for n in lens]
    return texts, y, lens


# -- Comprimento igualado ----------------------------------------------------------
def test_equalize_same_class_size_gives_identical_distributions():
    texts, y, lens = _corpus(300, 300)
    out, before, after = le.equalize_lengths(texts, y)
    assert np.array_equal(before, lens)
    assert np.array_equal(np.sort(after[y == 0]), np.sort(after[y == 1]))
    assert le.length_gap(after, y)["ks"] == 0.0
    assert le.length_gap(before, y)["ks"] > 0.5


def test_equalize_never_grows_keeps_rows_and_prefixes():
    texts, y, _ = _corpus(250, 400)
    texts[3] = "  texto   com    espaços   repetidos  "  # sem corte, volta idêntico
    out, before, after = le.equalize_lengths(texts, y)
    assert len(out) == len(texts)
    assert (after <= before).all()
    assert np.array_equal(le.word_counts(out), after)
    for t, o, k in zip(texts, out, after):
        assert o.split() == t.split()[:k]
    untouched = np.flatnonzero(after == before)
    assert len(untouched) and all(out[i] == texts[i] for i in untouched)
    # classes de tamanhos diferentes: as distribuições diferem só pela grade dos quantis
    assert le.length_gap(after, y)["ks"] < 0.02


def test_equalize_is_deterministic_and_preserves_order_within_class():
    texts, y, _ = _corpus(200, 310, seed=3)
    a = le.equalize_lengths(texts, y)
    b = le.equalize_lengths(texts, y)
    assert a[0] == b[0] and np.array_equal(a[2], b[2])
    before, after = a[1], a[2]
    for c in (0, 1):
        pos = np.flatnonzero(y == c)
        order = np.argsort(before[pos], kind="stable")
        assert (np.diff(after[pos][order]) >= 0).all()  # quem era mais longo não fica mais curto


def test_equalize_needs_two_classes():
    with pytest.raises(ValueError):
        le.equalization_targets([3, 4, 5], [1, 1, 1])
    with pytest.raises(ValueError):
        le.equalization_targets([3, 4], [0, 1, 1])


def test_equalize_by_partition_is_separate_and_keeps_positions():
    texts, y, _ = _corpus(300, 300, seed=1)
    idx = np.random.default_rng(5).permutation(len(texts))
    parts = {"train": idx[:400], "test": idx[400:560]}  # 40 posições fora de qualquer partição
    out, before, after = le.equalize_lengths_by_partition(texts, y, parts)
    assert len(out) == len(texts)
    for name, pos in parts.items():
        alone, _, aft = le.equalize_lengths([texts[i] for i in pos], y[pos])
        assert [out[i] for i in pos] == alone, name
        assert np.array_equal(after[pos], aft)
    outside = idx[560:]
    assert all(out[i] == texts[i] for i in outside)
    assert np.array_equal(after[outside], before[outside])
    with pytest.raises(ValueError):
        le.equalize_lengths_by_partition(texts, y, {"a": [0, 1, 2], "b": [2, 3]})


def test_length_table_and_probe():
    texts, y, _ = _corpus(400, 400, seed=2)
    idx = np.random.default_rng(7).permutation(len(texts))
    parts = {"train": idx[:560], "test": idx[560:]}
    _, before, after = le.equalize_lengths_by_partition(texts, y, parts)
    tab = le.length_table(before, after, y, parts)
    assert len(tab) == 4 and set(tab["classe"]) == {"verdadeira", "falsa"}
    assert (tab["ks_entre_classes_depois"] < tab["ks_entre_classes_antes"]).all()
    assert (tab["palavras_media_depois"] <= tab["palavras_media_antes"]).all()
    long_ = tab[tab["classe"] == "falsa"]
    assert (long_["pct_cortadas"] > 50).all() and (long_["pct_palavras_retiradas"] > 0).all()
    tr, te = parts["train"], parts["test"]
    p_before = le.length_probe(before[tr], y[tr], before[te], y[te])
    p_after = le.length_probe(after[tr], y[tr], after[te], y[te])
    assert p_before["acuracia"] > 0.85
    assert p_after["acuracia"] < 0.60 and p_after["F1_macro"] < 0.60


# -- Retirada conjunta ---------------------------------------------------------------
def test_mask_entities_then_dates_composes_the_two_masks():
    spacy = pytest.importorskip("spacy")
    from fakerecogna2.preprocessing.entity_masking import mask_entities_corpus
    from fakerecogna2.preprocessing.joint_removal import mask_entities_then_dates
    from fakerecogna2.preprocessing.temporal_masking import mask_temporal_cues

    nlp = spacy.blank("pt")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "PER", "pattern": "Maria Silva"},
                        {"label": "LOC", "pattern": "Recife"},
                        {"label": "MISC", "pattern": "Copa"}])
    texts = ["Maria Silva chegou a Recife ontem, 3 de maio de 2021, para a Copa.",
             "Nada a mascarar neste texto."]
    res = mask_entities_then_dates(texts, nlp=nlp, show_progress=False)
    assert res["ent_counts"] == [2, 0] and res["date_counts"] == [2, 0]
    assert "Maria" not in res["masked"][0] and "Recife" not in res["masked"][0]
    assert "ontem" not in res["masked"][0] and "maio" not in res["masked"][0]
    assert "Copa" in res["masked"][0]  # tipo fora dos rótulos pedidos
    assert res["masked"][1] == texts[1]
    assert res["ent_coverage"]["entidades_total"] == 2
    # é a composição das duas funções que já existem, nesta ordem
    ent, _, _ = mask_entities_corpus(texts, nlp=nlp, show_progress=False)
    assert res["masked"] == [mask_temporal_cues(t)[0] for t in ent]
    import json
    json.dumps(res)  # vai para o cache de textos


# -- Ensemble que devolve as redes ---------------------------------------------------
def test_train_cnn_lstm_keep_matches_train_ensemble_on_variant():
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset

    from fakerecogna2.features import make_loaders
    from fakerecogna2.models import TextCNN, TextLSTM, train_ensemble_on_variant
    from fakerecogna2.models.ensemble_reuse import (
        capture_cpu_rng,
        eval_cnn_lstm,
        release_models,
        restore_cpu_rng,
        train_cnn_lstm_keep,
    )
    from fakerecogna2.utils.runs import rng_state_digest

    g = torch.Generator().manual_seed(0)
    y_tr, y_vl, y_te, y_ex = (np.arange(n) % 2 for n in (48, 16, 16, 10))
    emb = [torch.randn(len(v), 6, 8, generator=g) + torch.tensor(v, dtype=torch.float32)[:, None, None]
           for v in (y_tr, y_vl, y_te, y_ex)]
    ld_tr, ld_vl, ld_te = make_loaders(emb[0], emb[1], emb[2], y_tr, y_vl, y_te, batch_size=16)
    ld_ex = DataLoader(TensorDataset(emb[3], torch.tensor(y_ex, dtype=torch.long)), batch_size=16)
    cnn_kw = dict(embed_dim=8, num_classes=2, dropout=0.5)
    lstm_kw = dict(embed_dim=8, hidden_dim=4, num_layers=2, num_classes=2, dropout=0.4)

    torch.manual_seed(123)
    np.random.seed(123)
    start = capture_cpu_rng()
    ref = train_ensemble_on_variant(TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
                                    epochs=2, suffix="t", seed=7, extra_eval={"x": (ld_ex, y_ex)})
    end_ref = rng_state_digest()

    # sem repor o estado, os pesos iniciais da CNN são outros
    other = train_cnn_lstm_keep(TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
                                epochs=2, suffix="t", seed=7)
    restore_cpu_rng(start)
    new = train_cnn_lstm_keep(TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
                              epochs=2, suffix="t", seed=7)
    assert torch.equal(new["probs"], ref["probs"])
    assert not torch.equal(other["probs"], ref["probs"])
    assert np.array_equal(new["y_pred"], ref["y_pred"])
    assert new["epochs_run"] == ref["epochs_run"] and new["epochs_limit"] == 2
    assert new["F1"] == pytest.approx(ref["F1"]) and new["Accuracy"] == pytest.approx(ref["Accuracy"])

    ex = eval_cnn_lstm(new["models"], ld_ex, y_ex)
    assert torch.equal(ex["probs"], ref["extra"]["x"]["probs"])
    assert np.array_equal(ex["y_pred"], ref["extra"]["x"]["y_pred"])
    # Cada passagem por um DataLoader tira um número do gerador do torch: o
    # treinamento seguido de UMA avaliação adicional deixa os geradores no
    # estado em que a função original os deixa com uma avaliação adicional.
    assert rng_state_digest() == end_ref
    eval_cnn_lstm(new["models"], ld_ex, y_ex)
    assert rng_state_digest() != end_ref
    release_models(new)
    assert "models" not in new


# -- Agregação -----------------------------------------------------------------------
def _flip(y: np.ndarray, n: int) -> np.ndarray:
    """Predição com `n` erros, metade em cada classe."""
    p = y.copy()
    half = n // 2
    wrong = np.concatenate([np.flatnonzero(y == 0)[:half], np.flatnonzero(y == 1)[:n - half]])
    p[wrong] = 1 - p[wrong]
    return p


Y = np.array([0, 1] * 100)
POS = np.arange(1000, 1200)


def _main_preds(errors: dict[str, int]) -> pd.DataFrame:
    d = pd.DataFrame({"pos_full": POS, "y_true": Y})
    for cond, n in errors.items():
        d[f"pred_ens2_{cond}"] = _flip(Y, n)
        d[f"prob_fake_ens2_{cond}"] = d[f"pred_ens2_{cond}"] * 0.8 + 0.1
    return d


def _reference(orig: int, sens: int, retrain: int) -> pd.DataFrame:
    d = pd.DataFrame({"pos_full": POS, "y_true": Y})
    for cond, n in (("original", orig), ("sensitivity", sens), ("retrain", retrain)):
        d[f"pred_ens2_{cond}"] = _flip(Y, n)
        d[f"prob_fake_ens2_{cond}"] = d[f"pred_ens2_{cond}"] * 0.8 + 0.1
    return d


def test_condition_rows_and_joint_vs_sum():
    values, drops = [], []
    for seed, joint_errors in ((1, 30), (2, 34), (3, 26)):
        main = _main_preds({"original": 10, "sensitivity_joint": 60, "retrain_joint": joint_errors,
                            "retrain_length": 20})
        values += jl.condition_rows(main, seed, jl.MAIN_TEST)
        frames = {"resumo": _reference(10, 40, 20), "pistas_temporais": _reference(10, 14, 12),
                  "nomes": _reference(10, 20, 16)}
        drops += jl.individual_drops(frames, seed)
    vals, dr = pd.DataFrame(values), pd.DataFrame(drops)
    assert set(vals["condicao"]) == {"original", "sensitivity_joint", "retrain_joint", "retrain_length"}
    assert set(vals["classificador"]) == {"ens2"} and (vals["N"] == 200).all()
    row = vals[(vals["semente"] == 1) & (vals["condicao"] == "original")].iloc[0]
    assert row["F1_macro"] == pytest.approx(f1_macro(Y, _flip(Y, 10)))
    assert len(dr) == 9 and (dr["queda_retreino"] > 0).all()

    tab = jl.joint_vs_sum(vals, dr)
    assert len(tab) == 6 and set(tab["tipo"]) == {"sensibilidade", "retreino"}
    r = tab[(tab["semente"] == 1) & (tab["tipo"] == "retreino")].iloc[0]
    f = lambda n: f1_macro(Y, _flip(Y, n))  # noqa: E731
    assert r["queda_conjunta"] == pytest.approx(f(10) - f(30))
    assert r["soma_das_individuais"] == pytest.approx(3 * f(10) - f(20) - f(12) - f(16))
    assert r["maior_individual"] == pytest.approx(f(10) - f(20))
    assert r["conjunta_menos_soma"] == pytest.approx(r["queda_conjunta"] - r["soma_das_individuais"])

    summ = jl.joint_vs_sum_summary(tab)
    s = summ[summ["tipo"] == "retreino"].iloc[0]
    sub = tab[tab["tipo"] == "retreino"]
    assert s["n_execucoes"] == 3
    assert s["queda_conjunta_media"] == pytest.approx(sub["queda_conjunta"].mean())
    assert s["conjunta_menos_soma_media"] == pytest.approx(sub["conjunta_menos_soma"].mean())
    assert s["n_negativas"] + s["n_positivas"] <= 3
    # sem uma das três quedas individuais, a comparação não é feita
    assert jl.joint_vs_sum(vals, dr[dr["regularidade"] != "nomes"]).empty


def test_original_check_aligns_by_position_and_counts_differences(tmp_path):
    main = _main_preds({"original": 10})
    same = _reference(10, 40, 20).sample(frac=1.0, random_state=0)  # outra ordem de linhas
    other = _reference(12, 40, 20)
    bad = _reference(10, 40, 20).assign(y_true=1 - Y)
    rows = pd.DataFrame(jl.original_check(main, {"resumo": same, "nomes": other, "pistas_temporais": bad}, 42))
    by = rows.set_index("referencia")
    assert by.loc["resumo", "n_predicoes_diferentes"] == 0
    assert by.loc["resumo", "maior_diferenca_de_probabilidade"] == pytest.approx(0.0)
    assert by.loc["nomes", "n_predicoes_diferentes"] == 2
    assert by.loc["pistas_temporais", "situacao"] != "comparada"

    # Fake.Br Corpus: arquivos dos scripts 30 e 20, na ordem do corpus
    fbr = pd.DataFrame({"y_true": Y, "pred_ens2_original": _flip(Y, 8), "prob_fake_ens2_original": 0.5,
                        "pred_bert_ft_original": _flip(Y, 6), "prob_fake_bert_ft_original": 0.5})
    pd.DataFrame({"y_true": Y, "pred_tfidf_logreg": Y, "prob_fake_tfidf_logreg": 0.5,
                  "pred_ens2": _flip(Y, 8), "prob_fake_ens2": 0.5}).to_csv(
        tmp_path / "preds_direct_fakebr_ens2_baseline.csv", index=False)
    pd.DataFrame({"y_true": Y, "y_pred": _flip(Y, 10), "p_fake": 0.25}).to_csv(
        tmp_path / "preds_bert_ft_clean_ood_fakebr.csv", index=False)
    chk = pd.DataFrame(jl.fakebr_original_check(fbr, tmp_path, 42)).set_index("classificador")
    assert set(chk.index) == {"ens2", "bert_ft"}  # a regressão logística não está no arquivo novo
    assert chk.loc["ens2", "n_predicoes_diferentes"] == 0
    assert chk.loc["bert_ft", "n_predicoes_diferentes"] == 4
    assert chk.loc["bert_ft", "maior_diferenca_de_probabilidade"] == pytest.approx(0.25)
    short = jl.fakebr_original_check(fbr.iloc[:50], tmp_path, 42)
    assert all(r["situacao"] != "comparada" for r in short)


def test_length_transfer_and_summary():
    values = []
    for seed, (fbr_orig, fbr_len) in ((1, (80, 60)), (2, (84, 70)), (3, (78, 66))):
        main = _main_preds({"original": 10, "retrain_length": 20})
        fbr = _main_preds({"original": fbr_orig, "retrain_length": fbr_len}).drop(columns="pos_full")
        values += jl.condition_rows(main, seed, jl.MAIN_TEST) + jl.condition_rows(fbr, seed, jl.FAKEBR)
    vals = pd.DataFrame(values)
    tab = jl.length_transfer(vals)
    assert len(tab) == 3
    r = tab[tab["semente"] == 1].iloc[0]
    f = lambda n: f1_macro(Y, _flip(Y, n))  # noqa: E731
    assert r["ganho_no_fakebr"] == pytest.approx(f(60) - f(80))
    assert r["queda_entre_corpora_original"] == pytest.approx(f(10) - f(80))
    assert r["reducao_da_queda"] == pytest.approx((f(10) - f(80)) - (f(20) - f(60)))
    summ = jl.length_transfer_summary(tab).iloc[0]
    assert summ["n_execucoes"] == 3 and summ["ganho_no_fakebr_n_positivas"] == 3
    assert summ["ganho_no_fakebr_media"] == pytest.approx(tab["ganho_no_fakebr"].mean())
    # sem o Fake.Br Corpus não há linha
    assert jl.length_transfer(vals[vals["avaliacao"] == jl.MAIN_TEST]).empty


def test_epochs_and_rng_rows():
    epochs = {"ens2_original": {"CNN": 14, "LSTM": 11}, "ens2_retrain_joint": {"CNN": 9, "LSTM": 15},
              "bert_ft_original": 10, "bert_ft_retrain_length": 8, "outra_chave": 1}
    rows = pd.DataFrame(jl.epochs_rows(epochs, 42))
    assert len(rows) == 6
    assert rows[(rows["condicao"] == "retrain_joint") & (rows["rede"] == "LSTM")]["epocas"].item() == 15
    assert rows[rows["classificador"] == "bert_ft"]["rede"].unique().tolist() == ["BERTimbau"]

    man = {"geradores": {"depois_da_preparacao": "x", "antes_ens2_original": "aa",
                         "antes_ens2_retreino_joint": "bb", "antes_ens2_retreino_length": "cc"}}
    ref = {"resumo": {"geradores": {"antes_ens2_original": "aa", "antes_ens2_retreino": "bb"}},
           "nomes": None}
    rng = pd.DataFrame(jl.rng_rows(man, ref, 42))
    assert len(rng) == 6  # três pontos × duas referências; a preparação fica de fora
    got = rng.set_index(["ponto", "referencia"])["igual"]
    assert got[("antes_ens2_original", "resumo")] is True
    assert got[("antes_ens2_retreino_joint", "resumo")] is True
    assert got[("antes_ens2_retreino_length", "resumo")] is False
    assert got[("antes_ens2_original", "nomes")] is None
