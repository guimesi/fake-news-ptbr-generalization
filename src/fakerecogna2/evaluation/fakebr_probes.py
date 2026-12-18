"""Sondas de atalho no Fake.Br Corpus.

As mesmas sondas que o trabalho aplica ao FakeRecogna 2.0
(`models/shortcut_probes.py`), agora na divisão 70/10/20 do Fake.Br Corpus
usada no sentido inverso da avaliação entre corpora: regressão logística que
recebe só o número de palavras, só as palavras mais associadas a cada classe,
só a categoria ou só o ano de publicação.

O ano e a categoria vêm dos arquivos de metadados da versão `full_texts`
(`{fake,true}-meta-information/N-meta.txt`: autor, endereço, categoria e data
nas quatro primeiras linhas). A versão `size_normalized_texts`, que é a dos
textos, não traz metadados; a correspondência é pelo número do arquivo, que é
o mesmo nas duas versões.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from ..statistics.multirun import accuracy, f1_macro

YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
LABEL_DIRS = {0: "true", 1: "fake"}


# -- Metadados -----------------------------------------------------------------------
def parse_meta_text(text: str) -> dict:
    """Categoria, data e ano das quatro primeiras linhas de um arquivo de metadados."""
    lines = str(text).split("\n")
    category = lines[2].strip() if len(lines) > 2 else ""
    date = lines[3].strip() if len(lines) > 3 else ""
    m = YEAR_RE.search(date)
    return {"categoria": category or None, "data": date or None,
            "ano": float(m.group(1)) if m else np.nan}


def load_fakebr_metadata(base_dir: str | Path, pairs: Sequence, y: Sequence[int]) -> pd.DataFrame:
    """Metadados de cada notícia, na ordem recebida.

    Args:
        base_dir: pasta do Fake.Br Corpus (a que contém `full_texts`).
        pairs: número do arquivo de cada notícia (o par).
        y: rótulo de cada notícia (0 = verdadeira, 1 = falsa).

    Returns:
        DataFrame com `par`, `y_true`, `categoria`, `data`, `ano` e
        `tem_metadados`. O ano fica NaN quando a data não traz ano legível.
    """
    base = Path(base_dir) / "full_texts"
    rows = []
    for pair, lab in zip(pairs, y):
        f = base / f"{LABEL_DIRS[int(lab)]}-meta-information" / f"{pair}-meta.txt"
        if f.exists():
            meta = parse_meta_text(f.read_text(encoding="utf-8", errors="ignore"))
            meta["tem_metadados"] = True
        else:
            meta = {"categoria": None, "data": None, "ano": np.nan, "tem_metadados": False}
        rows.append({"par": pair, "y_true": int(lab), **meta})
    return pd.DataFrame(rows)


def counts_by_class(values: Sequence, y: Sequence[int], name: str) -> pd.DataFrame:
    """Número de notícias verdadeiras e falsas em cada valor (ano ou categoria)."""
    s = pd.Series(list(values), dtype=object)
    d = pd.DataFrame({name: s.where(s.notna(), "sem valor"), "y": np.asarray(y).astype(int)})
    tab = (d.groupby([name, "y"]).size().unstack(fill_value=0)
           .reindex(columns=[0, 1], fill_value=0)
           .rename(columns={0: "N_verdadeiras", 1: "N_falsas"}).reset_index())
    tab["N"] = tab["N_verdadeiras"] + tab["N_falsas"]
    return tab


# -- Sondas --------------------------------------------------------------------------
def _probe_row(name: str, X_tr, y_tr, X_te, y_te, n_features: int, seed: int) -> dict:
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_tr, y_tr)
    yp = clf.predict(X_te)
    return {"sonda": name, "n_atributos": int(n_features), "N_treino": int(len(y_tr)),
            "N_teste": int(len(y_te)), "F1_macro": f1_macro(y_te, yp), "acuracia": accuracy(y_te, yp)}


def length_probe(texts: Sequence[str], y, idx_tr, idx_te, seed: int = SEED) -> dict:
    """Só o número de palavras do texto pré-processado."""
    y = np.asarray(y).astype(int)
    n = np.array([[len(str(t).split())] for t in texts], dtype=float)
    sc = StandardScaler().fit(n[idx_tr])
    return _probe_row("número de palavras", sc.transform(n[idx_tr]), y[idx_tr],
                      sc.transform(n[idx_te]), y[idx_te], 1, seed)


def top_terms_probes(texts: Sequence[str], y, idx_tr, idx_te,
                     top_ks: Sequence[int] = (6, 20, 50), seed: int = SEED) -> list[dict]:
    """Presença das K palavras mais associadas a cada classe (log-odds só no treinamento).

    Mesma construção de `models.shortcut_probes.run_shortcut_probes`.
    """
    from ..statistics.log_odds import build_ngram_counts, log_odds_dirichlet

    y = np.asarray(y).astype(int)
    tr_texts = [texts[i] for i in idx_tr]
    te_texts = [texts[i] for i in idx_te]
    counts_a, _ = build_ngram_counts([t for t, lab in zip(tr_texts, y[idx_tr]) if lab == 0], n=1)
    counts_b, _ = build_ngram_counts([t for t, lab in zip(tr_texts, y[idx_tr]) if lab == 1], n=1)
    lo = log_odds_dirichlet(Counter(counts_a), Counter(counts_b))
    rows = []
    for k in top_ks:
        vocab = list(dict.fromkeys(pd.concat([lo.head(k), lo.tail(k)])["term"].tolist()))
        cv = CountVectorizer(vocabulary=vocab, binary=True)
        rows.append(_probe_row(
            f"{k} palavras mais associadas a cada classe", cv.transform(tr_texts), y[idx_tr],
            cv.transform(te_texts), y[idx_te], len(vocab), seed))
    return rows


def category_probe(categories: Sequence, y, idx_tr, idx_te, seed: int = SEED) -> dict:
    """Só a categoria (um indicador por categoria vista no treinamento)."""
    y = np.asarray(y).astype(int)
    cat = pd.Series(list(categories)).fillna("sem categoria").astype(str)
    seen = sorted(cat.iloc[idx_tr].unique())
    C = np.column_stack([(cat == c).to_numpy().astype(float) for c in seen])
    sc = StandardScaler().fit(C[idx_tr])
    return _probe_row("categoria", sc.transform(C[idx_tr]), y[idx_tr],
                      sc.transform(C[idx_te]), y[idx_te], C.shape[1], seed)


def fakebr_shortcut_probes(texts: Sequence[str], y, years, categories, idx_tr, idx_te,
                           top_ks: Sequence[int] = (6, 20, 50), seed: int = SEED) -> pd.DataFrame:
    """Todas as sondas no Fake.Br Corpus, na mesma divisão.

    As três linhas do ano são as de `limitation_checks.year_probe`: o ano como
    número com indicador de ausência, como categoria, e como categoria só nas
    notícias com ano legível.
    """
    from .limitation_checks import year_probe

    idx_tr, idx_te = np.asarray(idx_tr), np.asarray(idx_te)
    rows = [length_probe(texts, y, idx_tr, idx_te, seed)]
    rows += top_terms_probes(texts, y, idx_tr, idx_te, top_ks, seed)
    rows.append(category_probe(categories, y, idx_tr, idx_te, seed))
    out = pd.concat([pd.DataFrame(rows), year_probe(years, y, idx_tr, idx_te, seed)], ignore_index=True)
    return out


__all__ = [
    "parse_meta_text", "load_fakebr_metadata", "counts_by_class", "length_probe",
    "top_terms_probes", "category_probe", "fakebr_shortcut_probes",
]
