"""Auditoria de vazamento entre as versões Abstrativa e Extrativa do FakeRecogna 2.0.

Motivação: a avaliação "→ Extrativa"
aplica modelos treinados no treino da Abstrativa ao corpus Extrativa
inteiro. As duas versões são a mesma coleção de notícias (mesmos títulos e
URLs); os textos da classe falsa são idênticos entre versões e os da classe
verdadeira partem do mesmo original com resumos distintos. Este módulo
mede a sobreposição por partição e o efeito dela numa linha de base barata.

Funções puras: recebem DataFrames e índices, retornam DataFrames. Nenhuma
baixa dataset nem usa GPU (testáveis com DataFrames sintéticos).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from ..utils.logging_utils import get_logger

log = get_logger()


# ---------------------------------------------------------------------------
# Chaves de identidade da notícia
# ---------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def sha1_text(t: str) -> str:
    return hashlib.sha1(str(t).strip().lower().encode("utf-8")).hexdigest()


def _present(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip()
    return s.notna() & (t != "") & (t.str.lower() != "nan")


def news_key(
    df: pd.DataFrame,
    label_col: str = "label_enc",
    fake_label: int = 1,
    text_col: str = "text",
) -> pd.Series:
    """Chave da notícia original, por hierarquia.

    - Classe falsa: SHA-1 do texto. Os textos falsos são idênticos entre as
      versões (não passam por sumarização), e várias alegações distintas
      compartilham título e URL da mesma checagem, o que tornaria título/URL
      uma chave ambígua.
    - Classe verdadeira: título normalizado. O resumo muda entre versões e
      cerca de metade das notícias verdadeiras não tem URL no corpus; o
      título é preservado pela construção e é quase único.
    - Sem título: SHA-1 do texto (último recurso).
    """
    text_sha = df[text_col].astype(str).map(sha1_text)
    key = "sha:" + text_sha
    if "title" in df.columns and label_col in df.columns:
        is_real = df[label_col].to_numpy() != fake_label
        has_title = _present(df["title"]).to_numpy()
        use_title = is_real & has_title
        key = key.where(~use_title, "t:" + _norm(df["title"]))
        n_fallback = int((is_real & ~has_title).sum())
        if n_fallback:
            log.warning(f"[leak] {n_fallback} notícias verdadeiras sem título — chave por texto.")
    else:
        log.warning("[leak] title/label ausentes — chave por SHA-1 do texto para todas as linhas.")
    return key


# ---------------------------------------------------------------------------
# Sobreposição por partição
# ---------------------------------------------------------------------------
def flag_extrativa_rows(
    df_abst: pd.DataFrame,
    df_extr: pd.DataFrame,
    idx_tr: np.ndarray,
    idx_vl: np.ndarray,
    idx_te: np.ndarray,
    text_col: str = "text",
    label_col: str = "label_enc",
    fake_label: int = 1,
) -> pd.DataFrame:
    """Marca, para cada linha da Extrativa, onde está sua notícia original na Abstrativa.

    Returns:
        DataFrame alinhado a `df_extr` (mesma ordem) com colunas:
        `pos_extr`, `key`, `label_enc`, `orig_in_train`, `orig_in_val`,
        `orig_in_test`, `orig_absent`, `text_identical_train`,
        `clean_eval` (original fora de treino e validação).
    """
    key_a = news_key(df_abst, label_col, fake_label, text_col).to_numpy()
    key_e = news_key(df_extr, label_col, fake_label, text_col)
    sets = {
        "train": set(key_a[idx_tr]),
        "val": set(key_a[idx_vl]),
        "test": set(key_a[idx_te]),
    }
    sha_train = set(df_abst[text_col].iloc[idx_tr].astype(str).map(sha1_text))

    out = pd.DataFrame({
        "pos_extr": np.arange(len(df_extr)),
        "key": key_e.to_numpy(),
        label_col: df_extr[label_col].to_numpy(),
    })
    out["orig_in_train"] = key_e.isin(sets["train"]).to_numpy()
    out["orig_in_val"] = key_e.isin(sets["val"]).to_numpy()
    out["orig_in_test"] = key_e.isin(sets["test"]).to_numpy()
    out["orig_absent"] = ~(out["orig_in_train"] | out["orig_in_val"] | out["orig_in_test"])
    out["text_identical_train"] = (
        df_extr[text_col].astype(str).map(sha1_text).isin(sha_train).to_numpy()
    )
    out["clean_eval"] = ~(out["orig_in_train"] | out["orig_in_val"])
    return out


def add_neardup_flag(
    flags: pd.DataFrame,
    df_abst: pd.DataFrame,
    df_extr: pd.DataFrame,
    idx_tr: np.ndarray,
    text_col: str = "text",
    threshold: float = 0.85,
    num_perm: int = 128,
    shingle_k: int = 5,
) -> pd.DataFrame:
    """Adiciona `neardup_train`: texto da Extrativa quase-duplicado de algum texto do treino.

    Mesmos parâmetros do congelamento (script 19): MinHashLSH sobre shingles
    de `shingle_k` palavras. Captura a classe verdadeira quando o resumo
    extrativo repete sentenças do resumo abstrativo.
    """
    from datasketch import MinHash, MinHashLSH
    from tqdm import tqdm

    def _mh(t: str) -> MinHash:
        m = MinHash(num_perm=num_perm)
        toks = str(t).lower().split()
        for i in range(max(1, len(toks) - shingle_k + 1)):
            m.update(" ".join(toks[i:i + shingle_k]).encode("utf-8"))
        return m

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for j, t in enumerate(tqdm(df_abst[text_col].iloc[idx_tr], desc="LSH treino", leave=False)):
        lsh.insert(f"tr_{j}", _mh(t))
    hits = [
        bool(lsh.query(_mh(t)))
        for t in tqdm(df_extr[text_col], desc="LSH extrativa", leave=False)
    ]
    flags = flags.copy()
    flags["neardup_train"] = hits
    return flags


def overlap_table(flags: pd.DataFrame, label_col: str = "label_enc",
                  fake_label: int = 1) -> pd.DataFrame:
    """Resume as flags por classe: quantas notícias da Extrativa têm original em cada partição."""
    rows = []
    groups = [("total", flags)] + [
        ("fake" if lab == fake_label else "real", g)
        for lab, g in flags.groupby(label_col)
    ]
    cols = ["orig_in_train", "orig_in_val", "orig_in_test", "orig_absent",
            "text_identical_train", "clean_eval"]
    if "neardup_train" in flags.columns:
        cols.append("neardup_train")
    for name, g in groups:
        row = {"classe": name, "N_extrativa": len(g)}
        for c in cols:
            row[f"n_{c}"] = int(g[c].sum())
            row[f"pct_{c}"] = round(100 * g[c].mean(), 2) if len(g) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Efeito do vazamento numa linha de base (TF-IDF + regressão logística)
# ---------------------------------------------------------------------------
def baseline_leakage_effect(
    X_train: list[str],
    y_train: np.ndarray,
    X_test: list[str],
    y_test: np.ndarray,
    extr_texts: list[str],
    flags: pd.DataFrame,
    label_col: str = "label_enc",
    seed: int = 42,
    tfidf_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Treina TF-IDF + LogReg no treino da Abstrativa e avalia em fatias da Extrativa.

    Fatias: protocolo atual (corpus inteiro), original no treino, texto
    idêntico ao treino, original no treino com texto diferente, original no
    teste (pareado), avaliação limpa (fora de treino e validação).
    """
    from ..features.vectorization import fit_tfidf

    vec = fit_tfidf(X_train, **(tfidf_kwargs or {}))
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(vec.transform(X_train), y_train)

    y_extr = flags[label_col].to_numpy()
    pred_extr = clf.predict(vec.transform(extr_texts))

    def _row(name: str, mask: np.ndarray | None, y=None, yp=None) -> dict:
        if mask is not None:
            y, yp = y_extr[mask], pred_extr[mask]
        n = len(y)
        return {
            "fatia": name,
            "N": n,
            "N_real": int((y == 0).sum()),
            "N_fake": int((y == 1).sum()),
            "Accuracy": round(float(accuracy_score(y, yp)), 4) if n else np.nan,
            "F1": round(float(f1_score(y, yp, average="macro", zero_division=0)), 4) if n else np.nan,
        }

    f = flags
    rows = [
        _row("Abstrativa teste (IID, referência)", None,
             np.asarray(y_test), clf.predict(vec.transform(X_test))),
        _row("Extrativa inteira (protocolo atual)", np.ones(len(f), bool)),
        _row("Extrativa: original no treino", f["orig_in_train"].to_numpy()),
        _row("Extrativa: texto idêntico ao treino", f["text_identical_train"].to_numpy()),
        _row("Extrativa: original no treino, texto diferente",
             (f["orig_in_train"] & ~f["text_identical_train"]).to_numpy()),
        _row("Extrativa: original no teste (pareado)", f["orig_in_test"].to_numpy()),
        _row("Extrativa: avaliação limpa (fora de treino/val)", f["clean_eval"].to_numpy()),
    ]
    if "neardup_train" in f.columns:
        rows.append(_row("Extrativa: limpa e sem quase-duplicata do treino",
                         (f["clean_eval"] & ~f["neardup_train"]).to_numpy()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Classe × ano no corpus inteiro
# ---------------------------------------------------------------------------
def class_by_year(
    df: pd.DataFrame,
    versao: str,
    particao: str = "total",
    label_col: str = "label_enc",
    date_col: str = "date_parsed",
    fake_label: int = 1,
) -> pd.DataFrame:
    """Contagem classe × ano, incluindo a linha `sem data`."""
    d = df.copy()
    years = pd.to_datetime(d[date_col], errors="coerce").dt.year if date_col in d.columns \
        else pd.Series(np.nan, index=d.index)
    d["ano"] = years.map(lambda y: "sem data" if pd.isna(y) else str(int(y)))
    tab = d.groupby(["ano", label_col]).size().unstack(fill_value=0)
    tab = tab.rename(columns={fake_label: "N_fake", 1 - fake_label: "N_verdadeira"})
    for c in ("N_verdadeira", "N_fake"):
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[["N_verdadeira", "N_fake"]].reset_index()
    tab["N"] = tab["N_verdadeira"] + tab["N_fake"]
    tab["ambas_classes"] = (tab["N_verdadeira"] > 0) & (tab["N_fake"] > 0)
    tab.insert(0, "particao", particao)
    tab.insert(0, "versao", versao)
    return tab


__all__ = [
    "news_key",
    "sha1_text",
    "flag_extrativa_rows",
    "add_neardup_flag",
    "overlap_table",
    "baseline_leakage_effect",
    "class_by_year",
]
