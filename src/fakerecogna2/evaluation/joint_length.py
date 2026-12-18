"""Agregação da retirada conjunta e do comprimento igualado (dez/2026). Tudo em CPU.

Funções sobre as predições por notícia gravadas pelo *script* 37 em cada
execução por semente e sobre as predições das cinco execuções (scripts 24, 25
e 29, e 30 e 20 no Fake.Br Corpus):

- desempenho por classificador, condição e avaliação em cada execução;
- queda da retirada conjunta (resumo da classe falsa, nomes e pistas temporais
  no mesmo texto) ao lado da soma das três quedas medidas em separado;
- conferência de que a condição original repete, notícia a notícia, as
  predições das cinco execuções;
- épocas rodadas e ponto de partida dos geradores em cada treinamento.

Rótulos na convenção do experimento: 0 = verdadeira, 1 = falsa. O F1 e as
quedas ficam em fração (0 a 1). A gravação fica em
`scripts/37_joint_removal_and_length.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..statistics.multirun import paired_t, summarize_runs
from .limitation_checks import performance_row

MAIN_TEST = "teste principal"
FAKEBR = "Fake.Br Corpus"
CLASSIFIERS = ("tfidf_logreg", "ens2", "bert_ft")
CONDITIONS = ("original", "sensitivity_joint", "retrain_joint",
              "sensitivity_length", "retrain_length")

# Predições das cinco execuções: uma regularidade retirada por vez.
REFERENCE_FILES = {
    "resumo": "preds_symmetric_summarization.csv",
    "pistas_temporais": "preds_temporal_masking.csv",
    "nomes": "preds_entity_masking.csv",
}
REFERENCE_MANIFESTS = {
    "resumo": "manifest_25_symmetric_summarization.json",
    "pistas_temporais": "manifest_24_temporal_masking.json",
    "nomes": "manifest_29_entity_masking.json",
}
# Condição original no Fake.Br Corpus: arquivo -> {classificador: (predição, probabilidade)}.
FAKEBR_REFERENCE_FILES = {
    "preds_direct_fakebr_ens2_baseline.csv": {
        "tfidf_logreg": ("pred_tfidf_logreg", "prob_fake_tfidf_logreg"),
        "ens2": ("pred_ens2", "prob_fake_ens2"),
    },
    "preds_bert_ft_clean_ood_fakebr.csv": {"bert_ft": ("y_pred", "p_fake")},
}


def _f1(y_true, y_pred) -> float:
    return performance_row(y_true, y_pred)["F1_macro"]


# -- Desempenho por execução -------------------------------------------------------
def condition_rows(
    preds: pd.DataFrame,
    seed: int,
    evaluation: str,
    classifiers: Sequence[str] = CLASSIFIERS,
    conditions: Sequence[str] = CONDITIONS,
) -> list[dict]:
    """Uma linha por classificador e condição presentes no arquivo de predições."""
    y = preds["y_true"].to_numpy().astype(int)
    rows = []
    for clf in classifiers:
        for cond in conditions:
            col = f"pred_{clf}_{cond}"
            if col not in preds.columns:
                continue
            rows.append({
                "semente": int(seed), "classificador": clf, "condicao": cond,
                "avaliacao": evaluation,
                **performance_row(y, preds[col].to_numpy().astype(int)),
            })
    return rows


# -- Cinco execuções: uma regularidade por vez -------------------------------------
def load_reference_frames(pred_dir: Path) -> dict[str, pd.DataFrame]:
    """Predições dos scripts 24, 25 e 29 de uma execução (as que existirem)."""
    pred_dir = Path(pred_dir)
    return {name: pd.read_csv(pred_dir / fname)
            for name, fname in REFERENCE_FILES.items() if (pred_dir / fname).exists()}


def individual_drops(
    frames: Mapping[str, pd.DataFrame],
    seed: int,
    classifiers: Sequence[str] = CLASSIFIERS,
) -> list[dict]:
    """Queda de F1 de cada regularidade retirada em separado, por classificador.

    `queda_sensibilidade` = original menos o mesmo classificador no teste
    transformado; `queda_retreino` = original menos o classificador treinado
    de novo no texto transformado.
    """
    rows = []
    for name, d in frames.items():
        y = d["y_true"].to_numpy().astype(int)
        for clf in classifiers:
            cols = {c: f"pred_{clf}_{c}" for c in ("original", "sensitivity", "retrain")}
            if any(c not in d.columns for c in cols.values()):
                continue
            f1 = {c: _f1(y, d[col].to_numpy().astype(int)) for c, col in cols.items()}
            rows.append({
                "semente": int(seed), "classificador": clf, "regularidade": name,
                "F1_original": f1["original"], "F1_sensibilidade": f1["sensitivity"],
                "F1_retreino": f1["retrain"],
                "queda_sensibilidade": f1["original"] - f1["sensitivity"],
                "queda_retreino": f1["original"] - f1["retrain"],
            })
    return rows


def joint_vs_sum(values: pd.DataFrame, drops: pd.DataFrame) -> pd.DataFrame:
    """Queda da retirada conjunta ao lado da soma das três quedas individuais.

    Args:
        values: linhas de `condition_rows` (teste principal).
        drops: linhas de `individual_drops`.

    Returns:
        Uma linha por execução, classificador e tipo (sensibilidade, retreino),
        só onde as três quedas individuais e a conjunta existem.
        `conjunta_menos_soma` negativa indica que as três retiradas juntas
        derrubam menos do que a soma das três em separado.
    """
    v = values[values["avaliacao"] == MAIN_TEST]
    f1 = v.pivot_table(index=["semente", "classificador"], columns="condicao", values="F1_macro")
    rows = []
    for kind, cond, col in (("sensibilidade", "sensitivity_joint", "queda_sensibilidade"),
                            ("retreino", "retrain_joint", "queda_retreino")):
        if "original" not in f1.columns or cond not in f1.columns:
            continue
        ind = drops.pivot_table(index=["semente", "classificador"], columns="regularidade", values=col)
        for key in f1.index:
            if key not in ind.index:
                continue
            parts = ind.loc[key]
            if any(name not in parts.index or pd.isna(parts[name]) for name in REFERENCE_FILES):
                continue
            joint = f1.loc[key, "original"] - f1.loc[key, cond]
            if pd.isna(joint):
                continue
            total = float(sum(parts[name] for name in REFERENCE_FILES))
            rows.append({
                "semente": int(key[0]), "classificador": key[1], "tipo": kind,
                "queda_conjunta": float(joint),
                **{f"queda_{name}": float(parts[name]) for name in REFERENCE_FILES},
                "soma_das_individuais": total,
                "maior_individual": float(max(parts[name] for name in REFERENCE_FILES)),
                "conjunta_menos_soma": float(joint) - total,
            })
    return pd.DataFrame(rows)


def joint_vs_sum_summary(tab: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio-padrão entre execuções e teste t pareado de `conjunta_menos_soma`."""
    rows = []
    if not len(tab):
        return pd.DataFrame(rows)
    for (clf, kind), g in tab.groupby(["classificador", "tipo"], sort=False):
        row = {"classificador": clf, "tipo": kind, "n_execucoes": int(g["semente"].nunique())}
        for c in ("queda_conjunta", "soma_das_individuais", "maior_individual",
                  *(f"queda_{name}" for name in REFERENCE_FILES)):
            s = summarize_runs(g[c].to_numpy())
            row[f"{c}_media"], row[f"{c}_dp"] = s["media"], s["dp"]
        t = paired_t(g["conjunta_menos_soma"].to_numpy())
        row.update({
            "conjunta_menos_soma_media": t["media"], "conjunta_menos_soma_dp": t["dp"],
            "ic_lo": t["ic_lo"], "ic_hi": t["ic_hi"], "t": t["t"], "p": t["p"],
            "n_negativas": t["n_negativas"], "n_positivas": t["n_positivas"],
        })
        rows.append(row)
    return pd.DataFrame(rows)


# -- Comprimento igualado: efeito no outro corpus ----------------------------------
def length_transfer(values: pd.DataFrame) -> pd.DataFrame:
    """F1 em distribuição e no Fake.Br Corpus, com e sem o comprimento igualado.

    Uma linha por execução e classificador, só onde as quatro medidas existem:
    classificador original no teste principal e no Fake.Br Corpus, e
    classificador treinado com o comprimento igualado no teste igualado e no
    Fake.Br Corpus. `ganho_no_fakebr` positivo indica que igualar o
    comprimento no treinamento melhora o desempenho no outro corpus.
    """
    f1 = values.pivot_table(index=["semente", "classificador"],
                            columns=["avaliacao", "condicao"], values="F1_macro")
    wanted = {
        "F1_teste_original": (MAIN_TEST, "original"),
        "F1_fakebr_original": (FAKEBR, "original"),
        "F1_teste_igualado": (MAIN_TEST, "retrain_length"),
        "F1_fakebr_igualado": (FAKEBR, "retrain_length"),
    }
    rows = []
    for (seed, clf), r in f1.iterrows():
        row = {"semente": int(seed), "classificador": clf}
        for name, key in wanted.items():
            row[name] = float(r[key]) if key in r.index else float("nan")
        if any(np.isnan(row[name]) for name in wanted):
            continue
        row["queda_entre_corpora_original"] = row["F1_teste_original"] - row["F1_fakebr_original"]
        row["queda_entre_corpora_igualado"] = row["F1_teste_igualado"] - row["F1_fakebr_igualado"]
        row["ganho_no_fakebr"] = row["F1_fakebr_igualado"] - row["F1_fakebr_original"]
        row["reducao_da_queda"] = (row["queda_entre_corpora_original"]
                                   - row["queda_entre_corpora_igualado"])
        rows.append(row)
    return pd.DataFrame(rows)


def length_transfer_summary(tab: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio-padrão entre execuções e teste t pareado do ganho e da redução da queda."""
    rows = []
    if not len(tab):
        return pd.DataFrame(rows)
    measures = [c for c in tab.columns if c not in ("semente", "classificador")]
    for clf, g in tab.groupby("classificador", sort=False):
        row = {"classificador": clf, "n_execucoes": int(g["semente"].nunique())}
        for c in measures:
            s = summarize_runs(g[c].to_numpy())
            row[f"{c}_media"], row[f"{c}_dp"] = s["media"], s["dp"]
        for c in ("ganho_no_fakebr", "reducao_da_queda"):
            t = paired_t(g[c].to_numpy())
            row.update({f"{c}_ic_lo": t["ic_lo"], f"{c}_ic_hi": t["ic_hi"], f"{c}_p": t["p"],
                        f"{c}_n_negativas": t["n_negativas"], f"{c}_n_positivas": t["n_positivas"]})
        rows.append(row)
    return pd.DataFrame(rows)


# -- A condição original é a das cinco execuções? ----------------------------------
def _compare(a_pred, b_pred, a_prob=None, b_prob=None) -> dict:
    a_pred, b_pred = np.asarray(a_pred).astype(int), np.asarray(b_pred).astype(int)
    out = {"n_comparadas": int(len(a_pred)),
           "n_predicoes_diferentes": int((a_pred != b_pred).sum()),
           "maior_diferenca_de_probabilidade": float("nan")}
    if a_prob is not None and b_prob is not None:
        out["maior_diferenca_de_probabilidade"] = float(
            np.abs(np.asarray(a_prob, dtype=float) - np.asarray(b_prob, dtype=float)).max())
    return out


def original_check(
    preds: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    seed: int,
    classifiers: Sequence[str] = CLASSIFIERS,
) -> list[dict]:
    """Compara a condição original do teste principal com a dos scripts 24, 25 e 29.

    As linhas são alinhadas pela posição da notícia no corpus (`pos_full`).
    """
    rows = []
    mine = preds.set_index("pos_full")
    for name, d in frames.items():
        ref = d.set_index("pos_full").reindex(mine.index)
        if ref["y_true"].isna().any() or not np.array_equal(
                ref["y_true"].to_numpy().astype(int), mine["y_true"].to_numpy().astype(int)):
            rows.append({"semente": int(seed), "classificador": "todos", "avaliacao": MAIN_TEST,
                         "referencia": name, "situacao": "notícias ou rótulos diferentes"})
            continue
        for clf in classifiers:
            col, pcol = f"pred_{clf}_original", f"prob_fake_{clf}_original"
            if col not in mine.columns or col not in ref.columns:
                continue
            rows.append({
                "semente": int(seed), "classificador": clf, "avaliacao": MAIN_TEST,
                "referencia": name, "situacao": "comparada",
                **_compare(mine[col], ref[col], mine.get(pcol), ref.get(pcol)),
            })
    return rows


def fakebr_original_check(preds: pd.DataFrame, ref_pred_dir: Path, seed: int) -> list[dict]:
    """Compara a condição original no Fake.Br Corpus com a dos scripts 30 e 20.

    Os arquivos seguem a ordem do corpus; a comparação só é feita quando o
    número de notícias e os rótulos coincidem.
    """
    rows = []
    y = preds["y_true"].to_numpy().astype(int)
    for fname, cols in FAKEBR_REFERENCE_FILES.items():
        path = Path(ref_pred_dir) / fname
        if not path.exists():
            continue
        d = pd.read_csv(path)
        same = len(d) == len(preds) and np.array_equal(d["y_true"].to_numpy().astype(int), y)
        for clf, (col, pcol) in cols.items():
            mine_col, mine_pcol = f"pred_{clf}_original", f"prob_fake_{clf}_original"
            if mine_col not in preds.columns or col not in d.columns:
                continue
            base = {"semente": int(seed), "classificador": clf, "avaliacao": FAKEBR,
                    "referencia": fname}
            if not same:
                rows.append({**base, "situacao": "notícias ou rótulos diferentes"})
                continue
            rows.append({**base, "situacao": "comparada",
                         **_compare(preds[mine_col], d[col], preds.get(mine_pcol), d.get(pcol))})
    return rows


# -- Manifestos: épocas e ponto de partida dos geradores ---------------------------
def read_manifest(path: Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def epochs_rows(epochs: Mapping[str, object], seed: int) -> list[dict]:
    """Épocas rodadas em linhas: `ens2_<condição>` tem CNN e LSTM; `bert_ft_<condição>`, um número."""
    rows = []
    for key, val in (epochs or {}).items():
        clf = "ens2" if key.startswith("ens2_") else "bert_ft" if key.startswith("bert_ft_") else None
        if clf is None:
            continue
        cond = key[len(clf) + 1:]
        if isinstance(val, Mapping):
            for net, n in val.items():
                rows.append({"semente": int(seed), "classificador": clf, "condicao": cond,
                             "rede": net, "epocas": n})
        else:
            rows.append({"semente": int(seed), "classificador": clf, "condicao": cond,
                         "rede": "BERTimbau", "epocas": val})
    return rows


def rng_rows(manifest: Mapping[str, object], reference: Mapping[str, Mapping[str, object] | None],
             seed: int) -> list[dict]:
    """Compara o estado dos geradores antes de cada treinamento do ensemble.

    `antes_ens2_original` é comparado com o mesmo ponto dos scripts 24, 25 e
    29; `antes_ens2_retreino_<variante>`, com o `antes_ens2_retreino` deles.
    Estado igual = mesmos pesos iniciais da CNN.
    """
    mine = manifest.get("geradores", {}) or {}
    rows = []
    for label, digest in mine.items():
        if not label.startswith("antes_ens2_"):
            continue
        ref_label = "antes_ens2_original" if label == "antes_ens2_original" else "antes_ens2_retreino"
        for name, ref in reference.items():
            other = ((ref or {}).get("geradores", {}) or {}).get(ref_label)
            rows.append({"semente": int(seed), "ponto": label, "referencia": name,
                         "estado": digest, "estado_da_referencia": other,
                         "igual": (digest == other) if other else None})
    return rows


__all__ = [
    "MAIN_TEST",
    "FAKEBR",
    "CLASSIFIERS",
    "CONDITIONS",
    "REFERENCE_FILES",
    "REFERENCE_MANIFESTS",
    "FAKEBR_REFERENCE_FILES",
    "condition_rows",
    "load_reference_frames",
    "individual_drops",
    "joint_vs_sum",
    "joint_vs_sum_summary",
    "length_transfer",
    "length_transfer_summary",
    "original_check",
    "fakebr_original_check",
    "read_manifest",
    "epochs_rows",
    "rng_rows",
]
