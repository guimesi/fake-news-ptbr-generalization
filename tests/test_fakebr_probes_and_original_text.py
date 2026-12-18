"""Testes das sondas no Fake.Br Corpus e do texto original (dados sintéticos)."""

from __future__ import annotations

import numpy as np

from fakerecogna2.evaluation import fakebr_probes as fp
from fakerecogna2.preprocessing.original_text import (
    clean_original_text,
    count_special_marks,
    truncation_stats,
)


def test_parse_meta_text_reads_category_and_year_in_both_date_formats():
    a = fp.parse_meta_text("autor\nhttp://x\npolitica\n2017-11-30\n211\n")
    b = fp.parse_meta_text("autor\nhttp://x\neconomia\n13/12/2018\n168\n")
    assert (a["categoria"], a["ano"]) == ("politica", 2017.0)
    assert (b["categoria"], b["ano"]) == ("economia", 2018.0)
    c = fp.parse_meta_text("autor\nhttp://x\npolitica\nsem data\n")
    assert np.isnan(c["ano"])
    assert np.isnan(fp.parse_meta_text("so uma linha")["ano"])


def test_load_fakebr_metadata_matches_pair_and_label(tmp_path):
    for d, date in (("fake", "2016-05-01"), ("true", "02/03/2018")):
        m = tmp_path / "full_texts" / f"{d}-meta-information"
        m.mkdir(parents=True)
        (m / "7-meta.txt").write_text(f"a\nb\npolitica\n{date}\n", encoding="utf-8")
    meta = fp.load_fakebr_metadata(tmp_path, ["7", "7", "9"], [1, 0, 0])
    assert meta["ano"].tolist()[:2] == [2016.0, 2018.0]
    assert meta["tem_metadados"].tolist() == [True, True, False]
    assert np.isnan(meta["ano"].iloc[2])


def test_counts_by_class_keeps_missing_values():
    tab = fp.counts_by_class([2016, 2016, None, 2018], [1, 1, 0, 0], "ano")
    got = {str(r["ano"]): (r["N_verdadeiras"], r["N_falsas"]) for _, r in tab.iterrows()}
    assert got == {"2016": (0, 2), "2018": (1, 0), "sem valor": (1, 0)}


def _toy_corpus(n: int = 120):
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * (n // 2))
    # A classe falsa usa "boato"; a verdadeira usa "governo". O comprimento é o mesmo.
    texts = [("boato circula redes " if lab else "governo anuncia medida ") + f"palavra{rng.integers(5)} final"
             for lab in y]
    years = np.where(y == 1, 2016.0, 2018.0)
    years[:4] = np.nan
    cats = ["politica"] * n
    idx = rng.permutation(n)
    return texts, y, years, cats, idx[:80], idx[80:]


def test_probes_separate_what_indicates_the_class_from_what_does_not():
    texts, y, years, cats, tr, te = _toy_corpus()
    tab = fp.fakebr_shortcut_probes(texts, y, years, cats, tr, te, top_ks=(2,), seed=0)
    f1 = dict(zip(tab["sonda"], tab["F1_macro"]))
    # O vocabulário e o ano indicam a classe; o comprimento e a categoria, iguais nas duas, não.
    assert f1["2 palavras mais associadas a cada classe"] > 0.95
    assert f1["ano como categoria (um indicador por ano e um para a data não lida)"] > 0.9
    assert f1["número de palavras"] < 0.7
    assert f1["categoria"] < 0.7
    assert set(tab.columns) >= {"sonda", "n_atributos", "N_treino", "N_teste", "F1_macro", "acuracia"}


def test_clean_original_text_removes_only_the_marks():
    t = "o ministro disse, em 2020, que 34% não bastam.</s>"
    assert clean_original_text(t) == "o ministro disse, em 2020, que 34% não bastam."
    assert clean_original_text("Texto  Com <unk> Maiúsculas", lowercase=True) == "texto com maiúsculas"
    assert clean_original_text("sem marca nenhuma") == "sem marca nenhuma"
    assert count_special_marks([t, "outro", "x </s> y <unk>"]) == {"</s>": 2, "<s>": 0, "<unk>": 1, "<pad>": 0}


class _FakeTokenizer:
    def __call__(self, texts, add_special_tokens=True, truncation=False):
        return {"input_ids": [[0] * (len(t.split()) + (2 if add_special_tokens else 0)) for t in texts]}


def test_truncation_stats_counts_texts_over_the_limit():
    st = truncation_stats(_FakeTokenizer(), ["a b c", "a b c d e f g h i"], max_seq_len=6)
    assert st["N"] == 2
    assert st["tokens_media"] == (5 + 11) / 2
    assert st["fracao_cortada"] == 0.5
