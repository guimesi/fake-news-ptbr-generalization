"""Testes da explicabilidade com cem notícias: lista fixa, teste de retirada e agregação.

Dados sintéticos, sem GPU: os classificadores são funções de brinquedo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fakerecogna2.explainability import deletion as dl
from fakerecogna2.explainability import targets as tg
from fakerecogna2.reports import xai_hundred as xh


# -- lista fixa -----------------------------------------------------------------
@pytest.fixture
def preds() -> tuple[np.ndarray, np.ndarray]:
    """400 notícias: 150 TP, 150 TN, 60 FP e 40 FN (positiva = rótulo 0)."""
    y_true = np.array([0] * 150 + [1] * 150 + [1] * 60 + [0] * 40)
    y_pred = np.array([0] * 150 + [1] * 150 + [0] * 60 + [1] * 40)
    perm = np.random.default_rng(0).permutation(len(y_true))
    return y_true[perm], y_pred[perm]


def test_cell_tags_use_label_zero_as_positive():
    tags = tg.cell_tags([0, 1, 1, 0], [0, 1, 0, 1])
    assert tags.tolist() == ["TP", "TN", "FP", "FN"]
    # verdadeira = 0: FP é a falsa classificada como verdadeira
    assert tg.CELL_DESCRIPTIONS["FP"] == "falsa classificada como verdadeira"
    assert tg.CELL_DESCRIPTIONS["TN"] == "falsa classificada como falsa"


def test_fixed_targets_are_balanced_and_reproducible(preds):
    y_true, y_pred = preds
    np.random.seed(123)
    expected_next = np.random.rand()
    np.random.seed(123)
    a = tg.build_fixed_targets(y_true, y_pred, n_per_cell=25, seed=42)
    assert np.random.rand() == expected_next  # o gerador global não foi consumido
    b = tg.build_fixed_targets(y_true, y_pred, n_per_cell=25, seed=42)
    assert tg.targets_csv_text(a) == tg.targets_csv_text(b)
    assert a["tag"].value_counts().to_dict() == {"TP": 25, "TN": 25, "FP": 25, "FN": 25}
    assert a["tag"].drop_duplicates().tolist() == list(tg.CELL_ORDER)
    assert a["idx"].is_unique
    tags = tg.cell_tags(y_true, y_pred)
    assert (tags[a["idx"].to_numpy()] == a["tag"].to_numpy()).all()
    assert (a["y_true"].to_numpy() == y_true[a["idx"].to_numpy()]).all()
    other = tg.build_fixed_targets(y_true, y_pred, n_per_cell=25, seed=7)
    assert set(other["idx"]) != set(a["idx"])


def test_fixed_targets_keep_previous_news_in_their_groups(preds):
    y_true, y_pred = preds
    tags = tg.cell_tags(y_true, y_pred)
    keep = [(int(np.flatnonzero(tags == t)[k]), t) for t in tg.CELL_ORDER for k in (5, 0, 9)]
    texts = [f"palavra{i} palavra{i} outra" for i in range(len(y_true))]
    df = tg.build_fixed_targets(y_true, y_pred, n_per_cell=25, seed=42, keep=keep, texts=texts)
    assert len(df) == 100 and df["idx"].is_unique
    got = set(zip(df["idx"], df["tag"]))
    assert set(keep) <= got
    for t in tg.CELL_ORDER:
        cell = df[df["tag"] == t]
        assert cell["origem"].tolist() == ["lista anterior"] * 3 + ["sorteio"] * 22
        assert cell["idx"].tolist()[:3] == [i for i, tt in keep if tt == t]  # na ordem dada
        drawn = cell["idx"].tolist()[3:]
        assert drawn == sorted(drawn)
    assert (df["n_palavras"] == 3).all() and (df["n_palavras_diferentes"] == 2).all()


def test_fixed_targets_reject_wrong_group_and_take_small_groups_whole(preds):
    y_true, y_pred = preds
    tags = tg.cell_tags(y_true, y_pred)
    tp = int(np.flatnonzero(tags == "TP")[0])
    with pytest.raises(ValueError, match="predições dão TP"):
        tg.build_fixed_targets(y_true, y_pred, keep=[(tp, "FN")])
    with pytest.raises(ValueError, match="repetida"):
        tg.build_fixed_targets(y_true, y_pred, keep=[(tp, "TP"), (tp, "TP")])
    df = tg.build_fixed_targets(y_true, y_pred, n_per_cell=50, seed=42)
    assert df["tag"].value_counts().to_dict() == {"TP": 50, "TN": 50, "FP": 50, "FN": 40}


def test_targets_file_roundtrip_is_byte_stable(tmp_path, preds):
    y_true, y_pred = preds
    df = tg.build_fixed_targets(y_true, y_pred, n_per_cell=5, seed=42,
                                texts=["a b c"] * len(y_true))
    p = tg.write_targets(df, tmp_path / "lista.csv")
    raw = p.read_bytes()
    assert b"\r" not in raw
    assert raw == tg.targets_csv_text(df).encode("utf-8")
    assert tg.read_targets(p) == list(zip(df["idx"].astype(int), df["tag"].astype(str)))
    assert tg.count_words("Casa casa  rua") == (3, 2)


# -- teste de retirada ----------------------------------------------------------
IMPORTANT = [f"w{k:02d}" for k in range(10)]


def toy_predictor(calls: list):
    """P(classe 1) cresce com o número de palavras importantes presentes."""

    def predict(texts):
        calls.append(list(texts))
        p1 = np.array([0.1 + 0.08 * len(set(t.split()) & set(IMPORTANT)) for t in texts])
        return np.column_stack([1.0 - p1, p1])

    return predict


def flipped_predictor(calls: list):
    """Outro classificador: prevê a classe 0 quanto mais palavras importantes houver."""
    inner = toy_predictor(calls)
    return lambda texts: inner(texts)[:, ::-1]


@pytest.fixture
def deletion_setup():
    long_text = " ".join(f"w{k:02d}" for k in range(30)) + " w00 W01"  # 30 diferentes, 32 palavras
    short_text = " ".join(f"w{k:02d}" for k in range(8))                # 8 diferentes
    texts = ["nada aqui", long_text, short_text]
    targets = [(1, "TP"), (2, "FN")]
    rows = []
    for idx, words_by_method in (
        (1, {"LIME (BERT FT)": IMPORTANT,                                   # aponta as que pesam
             "Attention Rollout": [f"w{k:02d}" for k in range(20, 30)],     # aponta as que não pesam
             "LIME (Ens3)": IMPORTANT}),
        (2, {"LIME (BERT FT)": [f"w{k:02d}" for k in range(8)],
             "Attention Rollout": [f"w{k:02d}" for k in range(8)],
             "LIME (Ens3)": [f"w{k:02d}" for k in range(8)]}),
    ):
        for method, words in words_by_method.items():
            for rank, w in enumerate(words + ["sobra"], 1):  # a de posto K + 1 não entra
                rows.append({"idx": idx, "tag": dict(targets)[idx], "method": method,
                             "rank": rank, "token": w, "abs_score": 1.0 / rank})
    return texts, targets, pd.DataFrame(rows)


def test_remove_words_and_distinct_words():
    assert dl.remove_words("a casa A rua casa", ["casa", "a"]) == "rua"
    assert dl.remove_words("a casa", []) == "a casa"
    assert dl.distinct_words("Rua casa rua") == ["casa", "rua"]


def test_random_word_sets_are_reproducible_and_local():
    vocab = [f"p{k}" for k in range(40)]
    np.random.seed(5)
    expected_next = np.random.rand()
    np.random.seed(5)
    a = dl.draw_random_word_sets(vocab, 20, 30, (42, 7, 20))
    assert np.random.rand() == expected_next
    assert a == dl.draw_random_word_sets(list(reversed(vocab)), 20, 30, (42, 7, 20))
    assert len(a) == 30 and all(len(s) == 20 == len(set(s)) for s in a)
    assert len(set(a)) > 1
    assert a != dl.draw_random_word_sets(vocab, 20, 30, (42, 8, 20))
    assert dl.draw_random_word_sets(vocab[:5], 20, 3, (42, 7, 20)) == [tuple(sorted(vocab[:5]))] * 3
    assert dl.draw_random_word_sets(vocab, 0, 2, (1,)) == [(), ()]


def test_deletion_test_measures_drop_against_random_words(deletion_setup):
    texts, targets, tokens = deletion_setup
    calls_b, calls_e = [], []
    predictors = {"bert_ft": toy_predictor(calls_b), "ens3": flipped_predictor(calls_e)}
    df = dl.run_deletion_test(texts, targets, tokens, predictors, top_k=10, n_draws=30, base_seed=42)
    assert len(df) == 6
    assert len(calls_b) == 1 and len(calls_e) == 1               # uma chamada em lote por classificador
    assert len(calls_b[0]) == len(set(calls_b[0]))                # sem texto repetido
    row = df.set_index(["idx", "method"])

    lime = row.loc[(1, "LIME (BERT FT)")]
    assert lime["classe_prevista"] == 1 and lime["p_antes"] == pytest.approx(0.9)
    assert lime["n_apontadas"] == 10 and lime["n_retiradas"] == 10
    assert lime["p_depois_apontadas"] == pytest.approx(0.1)
    assert lime["queda_apontadas"] == pytest.approx(0.8) and bool(lime["classe_muda_apontadas"])
    assert lime["n_palavras"] == 32 and lime["n_palavras_diferentes"] == 30
    assert not lime["poucas_palavras"] and lime["n_sorteios"] == 30
    assert lime["n_ocorrencias_retiradas"] == 12  # w00 e w01 aparecem duas vezes
    assert 10 <= lime["n_ocorrencias_sorteadas_media"] <= 12
    # sortear 10 de 30 tira em média um terço das importantes: queda perto de 0,8 / 3
    assert 0.15 < lime["queda_sorteadas_media"] < 0.40
    assert lime["diferenca"] == pytest.approx(lime["queda_apontadas"] - lime["queda_sorteadas_media"])
    assert lime["diferenca"] > 0.4

    rollout = row.loc[(1, "Attention Rollout")]
    assert rollout["queda_apontadas"] == pytest.approx(0.0) and not rollout["classe_muda_apontadas"]
    assert rollout["diferenca"] < 0 and rollout["n_ocorrencias_retiradas"] == 10
    # mesmo número de palavras retiradas na mesma notícia: mesmos sorteios
    assert rollout["queda_sorteadas_media"] == pytest.approx(lime["queda_sorteadas_media"])
    assert rollout["queda_sorteadas_dp"] == pytest.approx(lime["queda_sorteadas_dp"])

    ens = row.loc[(1, "LIME (Ens3)")]
    assert ens["classificador"] == "ens3" and ens["classe_prevista"] == 0  # a classe do PRÓPRIO Ens3
    assert ens["queda_apontadas"] == pytest.approx(0.8)

    short = row.loc[(2, "LIME (BERT FT)")]
    assert bool(short["poucas_palavras"]) and short["n_retiradas"] == 8
    assert short["diferenca"] == pytest.approx(0.0)  # as duas retiradas esvaziam o texto

    again = dl.run_deletion_test(texts, targets, tokens, predictors, top_k=10, n_draws=30, base_seed=42)
    pd.testing.assert_frame_equal(df, again)
    other = dl.run_deletion_test(texts, targets, tokens, predictors, top_k=10, n_draws=30, base_seed=1)
    assert other.loc[0, "queda_sorteadas_media"] != df.loc[0, "queda_sorteadas_media"]


def test_deletion_test_skips_methods_without_predictor_and_global_rng(deletion_setup):
    texts, targets, tokens = deletion_setup
    np.random.seed(9)
    expected_next = np.random.rand()
    np.random.seed(9)
    df = dl.run_deletion_test(texts, targets, tokens, {"bert_ft": toy_predictor([])}, top_k=10)
    assert np.random.rand() == expected_next
    assert set(df["method"]) == {"LIME (BERT FT)", "Attention Rollout"}
    # palavra apontada que não está no texto não é retirada, e o sorteio acompanha
    extra = tokens.copy()
    extra.loc[(extra["idx"] == 1) & (extra["method"] == "LIME (BERT FT)") & (extra["rank"] == 1),
              "token"] = "ausente"
    df2 = dl.run_deletion_test(texts, targets, extra, {"bert_ft": toy_predictor([])}, top_k=10)
    r = df2[(df2["idx"] == 1) & (df2["method"] == "LIME (BERT FT)")].iloc[0]
    assert r["n_apontadas"] == 10 and r["n_retiradas"] == 9
    assert r["queda_apontadas"] == pytest.approx(0.72)


def test_deletion_summary_main_cut_leaves_short_news_out(deletion_setup):
    texts, targets, tokens = deletion_setup
    df = dl.run_deletion_test(texts, targets, tokens, {"bert_ft": toy_predictor([])}, top_k=10)
    summ = dl.summarize_deletion(df, top_k=10)
    main = summ[summ["recorte"] == dl.long_news_label(10)]
    assert set(main["grupo"]) == {dl.ALL_GROUPS, "TP"}  # a notícia curta (FN) fica de fora
    assert (main["n"] == 1).all()
    full = summ[(summ["recorte"] == dl.ALL_NEWS) & (summ["grupo"] == dl.ALL_GROUPS)]
    lime = full[full["method"] == "LIME (BERT FT)"].iloc[0]
    sel = df[df["method"] == "LIME (BERT FT)"]
    assert lime["n"] == 2
    assert lime["queda_apontadas_media"] == pytest.approx(sel["queda_apontadas"].mean())
    assert lime["diferenca_media"] == pytest.approx(sel["diferenca"].mean())
    assert lime["fracao_classe_muda_apontadas"] == pytest.approx(sel["classe_muda_apontadas"].mean())
    assert dl.summarize_deletion(df.iloc[0:0]).empty


# -- agregação entre as execuções -------------------------------------------------
PAIR_A = "jaccard@20: LIME (BERT FT) × Integrated Gradients"
PAIR_B = "jaccard@20: LIME (BERT FT) × Attention Rollout"


@pytest.fixture
def runs():
    """Três execuções, 4 grupos × 6 notícias; duas notícias curtas no grupo TN."""
    rng = np.random.default_rng(3)
    idx = np.arange(100, 124)
    tag = np.repeat(list(tg.CELL_ORDER), 6)
    distinct = {int(i): 40 for i in idx}
    distinct[106], distinct[107] = 20, 12  # TN: exatamente K e menos que K
    per_example = {}
    for s in (42, 7, 2024):
        a = np.where(tag == "TN", 0.9, np.where(tag == "FP", 0.2, rng.uniform(0.3, 0.6, len(idx))))
        b = rng.uniform(0.1, 0.5, len(idx))
        a = np.where(np.isin(idx, [106, 107]), 1.0, a)  # curtas: concordância 1 por construção
        per_example[s] = pd.DataFrame({
            "idx": idx, "tag": tag, "true": np.where(np.isin(tag, ["TP", "FN"]), "0", "1"),
            "pred": np.where(np.isin(tag, ["TP", "FP"]), "0", "1"), PAIR_A: a, PAIR_B: b})
    return per_example, distinct


def test_jaccard_summary_across_seeds(runs):
    per_example, distinct = runs
    long = xh.jaccard_long(per_example, distinct, top_k=20)
    assert len(long) == 3 * 24 * 2
    assert set(long["chave"]) == {"LIME (BERT FT) × Integrated Gradients",
                                  "LIME (BERT FT) × Attention Rollout"}
    assert long.loc[long["idx"].isin([106, 107]), "poucas_palavras"].all()  # 20 também é pouca
    assert not long.loc[~long["idx"].isin([106, 107]), "poucas_palavras"].any()

    summ, diffs = xh.summarize_across_seeds(long, top_k=20, n_boot=400, seed=42, key_name="par")
    main, every = dl.long_news_label(20), dl.ALL_NEWS
    assert set(summ["recorte"]) == {main, every} and set(summ["grupo"]) == {dl.ALL_GROUPS, *tg.CELL_ORDER}
    pair_b = "LIME (BERT FT) × Attention Rollout"
    pair_a = "LIME (BERT FT) × Integrated Gradients"

    def row(cut, pair, group):
        return summ[(summ["recorte"] == cut) & (summ["par"] == pair) & (summ["grupo"] == group)].iloc[0]

    # médias por execução, média e desvio-padrão entre execuções
    r = row(every, pair_b, "TP")
    per_seed = [per_example[s].loc[per_example[s]["tag"] == "TP", PAIR_B].mean() for s in (7, 42, 2024)]
    assert [r["s7"], r["s42"], r["s2024"]] == pytest.approx(per_seed)
    assert r["media"] == pytest.approx(np.mean(per_seed)) and r["dp"] == pytest.approx(np.std(per_seed, ddof=1))
    assert r["n_noticias"] == 6 and r["n_execucoes"] == 3
    assert r["ic95_lo"] <= r["media"] <= r["ic95_hi"] and r["ic95_lo"] < r["ic95_hi"]

    # recorte principal: as duas notícias curtas saem do grupo TN e do total
    assert row(main, pair_a, "TN")["n_noticias"] == 4 and row(every, pair_a, "TN")["n_noticias"] == 6
    assert row(main, pair_a, dl.ALL_GROUPS)["n_noticias"] == 22
    assert row(main, pair_a, "TN")["media"] == pytest.approx(0.9)
    assert row(every, pair_a, "TN")["media"] == pytest.approx((4 * 0.9 + 2 * 1.0) / 6)
    # grupo com valor constante: a reamostra DENTRO do grupo não muda a média
    assert row(main, pair_a, "TN")["ic95_lo"] == pytest.approx(0.9)
    assert row(main, pair_a, "TN")["ic95_hi"] == pytest.approx(0.9)
    assert row(main, pair_a, "FP")["dp"] == pytest.approx(0.0)
    # "todos" é a média das notícias do recorte
    all_main = [per_example[s].loc[~per_example[s]["idx"].isin([106, 107]), PAIR_A].mean()
                for s in (7, 42, 2024)]
    assert row(main, pair_a, dl.ALL_GROUPS)["media"] == pytest.approx(np.mean(all_main))

    d = diffs[(diffs["recorte"] == main) & (diffs["par"] == pair_a)
              & (diffs["grupo_a"] == "TN") & (diffs["grupo_b"] == "FP")].iloc[0]
    assert d["diferenca_media"] == pytest.approx(0.7) and d["n_execucoes_positivas"] == 3
    assert d["ic95_lo"] == pytest.approx(0.7) and bool(d["ic_exclui_zero"])
    assert len(diffs) == 2 * 2 * 6  # recortes × pares × pares de grupos

    again, _ = xh.summarize_across_seeds(long, top_k=20, n_boot=400, seed=42, key_name="par")
    pd.testing.assert_frame_equal(summ, again)
    other, _ = xh.summarize_across_seeds(long, top_k=20, n_boot=400, seed=1, key_name="par")
    assert other["ic95_lo"].tolist() != summ["ic95_lo"].tolist()
    assert other["media"].tolist() == pytest.approx(summ["media"].tolist())


def test_summary_does_not_touch_global_rng_and_rejects_duplicates(runs):
    per_example, distinct = runs
    long = xh.jaccard_long(per_example, distinct, top_k=20)
    np.random.seed(11)
    expected_next = np.random.rand()
    np.random.seed(11)
    xh.summarize_across_seeds(long, n_boot=50)
    assert np.random.rand() == expected_next
    with pytest.raises(ValueError):
        xh.summarize_across_seeds(pd.concat([long, long.iloc[:1]], ignore_index=True), n_boot=50)


def test_per_news_group_stability_and_counts(runs):
    per_example, distinct = runs
    long = xh.jaccard_long(per_example, distinct, top_k=20)
    news = xh.per_news_table(long, key_name="par")
    assert len(news) == 24 * 2 and (news["n_execucoes"] == 3).all()
    one = news[(news["idx"] == 100) & (news["par"] == "LIME (BERT FT) × Attention Rollout")].iloc[0]
    vals = [per_example[s].loc[per_example[s]["idx"] == 100, PAIR_B].iloc[0] for s in per_example]
    assert one["media"] == pytest.approx(np.mean(vals)) and one["dp"] == pytest.approx(np.std(vals, ddof=1))

    # referência: TP e TN certas, FP e FN erradas; a semente 7 acerta uma das FP
    ref_correct = {int(i): t in ("TP", "TN") for i, t in zip(per_example[42]["idx"], per_example[42]["tag"])}
    changed = {s: df.copy() for s, df in per_example.items()}
    fp_first = changed[7].index[changed[7]["tag"] == "FP"][0]
    changed[7].loc[fp_first, "pred"] = changed[7].loc[fp_first, "true"]
    stab = xh.group_stability(changed, ref_correct).set_index(["seed", "grupo"])
    assert stab.loc[(7, "FP"), "n_predicao_diferente"] == 1
    assert stab.loc[(7, "FP"), "n_mesma_predicao_da_referencia"] == 5
    assert stab.loc[(42, "FP"), "n_predicao_diferente"] == 0
    assert stab["n_noticias"].eq(6).all()

    targets = pd.DataFrame({"idx": per_example[42]["idx"], "tag": per_example[42]["tag"],
                            "n_palavras_diferentes": [distinct[int(i)] for i in per_example[42]["idx"]]})
    counts = xh.news_counts(targets, top_k=20).set_index("grupo")
    assert counts.loc["TN", "n_mais_de_20_palavras_diferentes"] == 4
    assert counts.loc["TN", "n_exatamente_20"] == 1 and counts.loc["TN", "n_menos_de_20"] == 1
    assert counts.loc[dl.ALL_GROUPS, "n_noticias"] == 24
    assert counts.loc[dl.ALL_GROUPS, "n_mais_de_20_palavras_diferentes"] == 22


def test_compare_with_previous_run_on_common_news(runs):
    per_example, _ = runs
    current = per_example[42].copy()
    ens = "jaccard@20: LIME (BERT FT) × LIME (Ens3)"
    current[ens] = 0.5
    previous = current.iloc[[0, 7, 13]].copy()           # as notícias já explicadas
    res = xh.compare_with_previous(current, previous)
    assert set(res) == {"pares_do_bertimbau", "pares_com_o_ensemble"}
    assert res["pares_do_bertimbau"]["ok"] and res["pares_com_o_ensemble"]["ok"]
    assert "3 notícias em comum; 0 de 6 valores" in res["pares_do_bertimbau"]["detalhe"]
    changed = previous.copy()
    changed.loc[changed.index[1], ens] = 0.55             # só um par com o ensemble muda
    res = xh.compare_with_previous(current, changed)
    assert res["pares_do_bertimbau"]["ok"] and not res["pares_com_o_ensemble"]["ok"]
    assert "1 de 3 valores diferentes; maior diferença 0.0500" in res["pares_com_o_ensemble"]["detalhe"]
    moved = previous.assign(tag="FN")                     # grupo trocado também reprova
    assert not xh.compare_with_previous(current, moved)["pares_do_bertimbau"]["ok"]
    assert xh.compare_with_previous(current, previous.assign(idx=[1, 2, 3])) == {}


def test_deletion_summary_across_seeds(deletion_setup):
    texts, targets, tokens = deletion_setup
    per_seed = {}
    for s, shift in ((42, 0.0), (7, 0.1)):
        df = dl.run_deletion_test(texts, targets, tokens, {"bert_ft": toy_predictor([])}, top_k=10)
        df["queda_apontadas"] += shift
        df["diferenca"] += shift
        per_seed[s] = df
    summ, diffs = xh.summarize_deletion_across_seeds(per_seed, top_k=10, n_boot=200, seed=42)
    assert set(summ["medida"]) == set(xh.DELETION_MEASURES)
    sel = summ[(summ["medida"] == "queda_apontadas") & (summ["recorte"] == dl.long_news_label(10))
               & (summ["method"] == "LIME (BERT FT)") & (summ["grupo"] == "TP")].iloc[0]
    assert sel["n_noticias"] == 1 and sel["n_execucoes"] == 2
    assert [sel["s7"], sel["s42"]] == pytest.approx([0.9, 0.8])
    assert sel["media"] == pytest.approx(0.85) and sel["dp"] == pytest.approx(np.std([0.8, 0.9], ddof=1))
    flips = summ[(summ["medida"] == "classe_muda_apontadas") & (summ["recorte"] == dl.ALL_NEWS)
                 & (summ["method"] == "LIME (BERT FT)") & (summ["grupo"] == dl.ALL_GROUPS)].iloc[0]
    assert flips["media"] == pytest.approx(per_seed[42].loc[
        per_seed[42]["method"] == "LIME (BERT FT)", "classe_muda_apontadas"].mean())
    # grupo sem notícias no recorte: linha com zero notícias e sem valor
    empty = summ[(summ["medida"] == "diferenca") & (summ["recorte"] == dl.long_news_label(10))
                 & (summ["method"] == "LIME (BERT FT)") & (summ["grupo"] == "FN")].iloc[0]
    assert empty["n_noticias"] == 0 and np.isnan(empty["media"]) and np.isnan(empty["ic95_lo"])
    assert set(diffs["medida"]) <= set(xh.DELETION_MEASURES)
    assert xh.summarize_deletion_across_seeds({})[0].empty


# -- valor de referência: duas listas sorteadas -----------------------------------
def test_expected_overlap_between_two_random_lists():
    # 4 palavras, duas listas de 2: 0, 1 ou 2 em comum com probabilidade 1/6, 4/6 e 1/6
    common, jac = xh.expected_overlap(4, 2, 2)
    assert common == pytest.approx(1.0)
    assert jac == pytest.approx(4 / 6 * (1 / 3) + 1 / 6 * 1.0)
    # com 40 palavras diferentes, duas listas de 20 têm 10 em comum em média
    common, jac = xh.expected_overlap(40, 20, 20)
    assert common == pytest.approx(10.0) and 0.33 < jac < 0.35
    # a lista é o texto inteiro: coincidência completa
    assert xh.expected_overlap(20, 20, 20) == pytest.approx((20.0, 1.0))
    # 21 palavras: 20 em comum se as duas listas deixam de fora a mesma palavra (1/21), senão 19
    common, jac = xh.expected_overlap(21, 20, 20)
    assert common == pytest.approx(400 / 21)
    assert jac == pytest.approx(1 / 21 * 1.0 + 20 / 21 * (19 / 21))
    assert xh.expected_overlap(30, 20, 15) == pytest.approx(xh.expected_overlap(30, 15, 20))
    assert xh.expected_overlap(10, 0, 5) == pytest.approx((0.0, 0.0))
    assert np.isnan(xh.expected_overlap(10, 0, 0)[1])
    with pytest.raises(ValueError):
        xh.expected_overlap(19, 20, 20)

    # conferência por sorteio, com gerador próprio
    rng = np.random.default_rng(5)
    n, a, b = 30, 20, 15
    first = set(range(a))
    hits = [len(first & set(rng.choice(n, size=b, replace=False).tolist())) for _ in range(20000)]
    common, jac = xh.expected_overlap(n, a, b)
    assert np.mean(hits) == pytest.approx(common, abs=0.05)
    assert np.mean([h / (a + b - h) for h in hits]) == pytest.approx(jac, abs=0.005)


@pytest.fixture
def word_lists():
    """Duas execuções, uma notícia por grupo, três métodos com listas de 4 palavras."""
    words = {200: 10, 201: 4, 202: 6, 203: 8}          # palavras diferentes de cada notícia
    tags = dict(zip(words, tg.CELL_ORDER))
    lists = {
        "LIME (BERT FT)": ["a", "b", "c", "d"],
        "Integrated Gradients": ["a", "b", "e", "f"],
        "Attention Rollout": ["A", "g", "h", "i"],      # maiúscula conta como a mesma palavra
    }
    per_seed = {}
    for s in (42, 7):
        rows = []
        for idx, n in words.items():
            for method, toks in lists.items():
                toks = list(toks)
                if s == 7 and idx == 200 and method == "Integrated Gradients":
                    toks = ["a", "b", "c", "f"]         # outra execução: mais uma palavra em comum
                if idx == 202 and method == "Attention Rollout":
                    toks = ["a", "c", "e", "f"]         # notícia de 6 palavras: as listas cabem nela
                if n == 4:
                    toks = ["a", "b", "c", "d"]         # notícia curta: a lista é o texto inteiro
                rows += [{"idx": idx, "tag": tags[idx], "method": method, "rank": r, "token": t,
                          "abs_score": 1.0 / r} for r, t in enumerate(toks, 1)]
                rows.append({"idx": idx, "tag": tags[idx], "method": method, "rank": 5,
                             "token": "fora", "abs_score": 0.0})  # além de K: não entra
        per_seed[s] = pd.DataFrame(rows)
    return per_seed, words


def test_overlap_long_counts_common_words_and_chance(word_lists):
    per_seed, words = word_lists
    ov = xh.overlap_long(per_seed, words, top_k=4)
    assert len(ov) == 2 * 4 * 3                           # execuções × notícias × pares
    assert list(dict.fromkeys(ov["chave"])) == ["LIME (BERT FT) × Integrated Gradients",
                                                "LIME (BERT FT) × Attention Rollout",
                                                "Integrated Gradients × Attention Rollout"]
    assert (ov["tamanho_a"] == 4).all() and (ov["tamanho_b"] == 4).all()
    assert not ov["listas_fora_das_palavras"].any()

    def one(seed, idx, pair):
        return ov[(ov["seed"] == seed) & (ov["idx"] == idx) & (ov["chave"] == pair)].iloc[0]

    r = one(42, 200, "LIME (BERT FT) × Integrated Gradients")
    assert r["palavras_em_comum"] == 2 and r["jaccard"] == pytest.approx(2 / 6)
    assert r["palavras_em_comum_sorteio"] == pytest.approx(4 * 4 / 10)
    assert r["jaccard_sorteio"] == pytest.approx(xh.expected_overlap(10, 4, 4)[1])
    assert r["palavras_em_comum_garantidas"] == 0 and not r["poucas_palavras"]
    assert one(7, 200, "LIME (BERT FT) × Integrated Gradients")["palavras_em_comum"] == 3
    assert one(42, 200, "LIME (BERT FT) × Attention Rollout")["palavras_em_comum"] == 1  # "A" e "a"
    # 6 palavras diferentes e duas listas de 4: duas em comum são garantidas
    assert one(42, 202, "LIME (BERT FT) × Integrated Gradients")["palavras_em_comum_garantidas"] == 2
    short = one(42, 201, "LIME (BERT FT) × Attention Rollout")
    assert short["poucas_palavras"] and short["jaccard"] == pytest.approx(1.0)
    assert short["jaccard_sorteio"] == pytest.approx(1.0)

    # listas com mais palavras do que a contagem da notícia: o universo passa a ser o das listas
    wrong = dict(words)
    wrong[203] = 5
    flagged = xh.overlap_long(per_seed, wrong, top_k=4)
    bad = flagged[(flagged["idx"] == 203) & (flagged["chave"] == "LIME (BERT FT) × Integrated Gradients")]
    assert bad["listas_fora_das_palavras"].all()
    assert bad["palavras_em_comum_sorteio"].iloc[0] == pytest.approx(4 * 4 / 6)


def test_chance_summary_across_seeds(word_lists):
    per_seed, words = word_lists
    ov = xh.overlap_long(per_seed, words, top_k=4)
    np.random.seed(11)
    expected_next = np.random.rand()
    np.random.seed(11)
    summ, diffs = xh.summarize_chance_across_seeds(ov, top_k=4, n_boot=200, seed=42)
    assert np.random.rand() == expected_next              # o gerador global não foi consumido
    assert set(summ["medida"]) == set(xh.CHANCE_MEASURES)
    assert set(diffs["medida"]) <= set(xh.CHANCE_MEASURES)
    main, pair = dl.long_news_label(4), "LIME (BERT FT) × Integrated Gradients"

    def row(measure, group, cut=main):
        return summ[(summ["medida"] == measure) & (summ["recorte"] == cut) & (summ["par"] == pair)
                    & (summ["grupo"] == group)].iloc[0]

    # TP é a notícia 200: 2 palavras em comum em uma execução e 3 na outra
    r = row("palavras_em_comum", "TP")
    assert [r["s7"], r["s42"]] == pytest.approx([3.0, 2.0]) and r["media"] == pytest.approx(2.5)
    assert row("palavras_em_comum_sorteio", "TP")["media"] == pytest.approx(1.6)
    assert row("palavras_em_comum_sorteio", "TP")["dp"] == pytest.approx(0.0)
    assert row("palavras_em_comum_menos_sorteio", "TP")["media"] == pytest.approx(0.9)
    # a diferença do coeficiente é a média das diferenças por notícia
    for g in (dl.ALL_GROUPS, "TP", "FP", "FN"):
        assert row("jaccard_menos_sorteio", g)["media"] == pytest.approx(
            row("jaccard", g)["media"] - row("jaccard_sorteio", g)["media"])
    # a notícia curta (TN) fica fora do recorte principal
    assert row("jaccard", "TN")["n_noticias"] == 0 and row("jaccard", dl.ALL_GROUPS)["n_noticias"] == 3
    assert row("jaccard", "TN", dl.ALL_NEWS)["media"] == pytest.approx(1.0)

    news = xh.chance_per_news_table(ov)
    assert len(news) == 4 * 3 and (news["n_execucoes"] == 2).all()
    one = news[(news["idx"] == 200) & (news["par"] == pair)].iloc[0]
    assert one["palavras_em_comum_media"] == pytest.approx(2.5)
    assert one["jaccard_media"] == pytest.approx((2 / 6 + 3 / 5) / 2)
    assert bool(one["acima_do_sorteio"])
    assert not bool(news[(news["idx"] == 201) & (news["par"] == pair)]["acima_do_sorteio"].iloc[0])
    assert xh.summarize_chance_across_seeds(ov.iloc[0:0])[0].empty
