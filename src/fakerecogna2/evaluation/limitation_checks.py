"""Conferências das limitações declaradas no texto (dez/2026). Tudo em CPU.

Cada função responde a uma limitação das Seções 4.9 e 6.3 com uma medida
calculada das predições já gravadas pelas execuções por semente ou com um
ajuste de regressão logística:

- regressão logística no sentido inverso (Fake.Br Corpus → FakeRecogna 2.0),
  na mesma divisão 70/10/20 do Fake.Br Corpus que o *script* 17 usa;
- calibração em distribuição no Fake.Br Corpus (ECE e confiança nos erros);
- pares do Fake.Br Corpus: F1 das notícias de teste cujo par ficou fora do
  treinamento;
- mesma checagem no treinamento e no teste: F1 do teste principal sem as
  notícias que dividem o endereço de origem com uma notícia de treinamento;
- sonda do ano de publicação como categoria;
- janela temporal: sorteios repetidos das amostras, só na regressão logística;
- sentido inverso com outro limite de épocas (comparação de duas pastas de
  execução).

Rótulos na convenção do experimento: 0 = verdadeira, 1 = falsa. Funções sobre
vetores e DataFrames; a gravação fica em `scripts/36_limitation_checks.py`.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from ..statistics.multirun import (
    accuracy,
    f1_macro,
    paired_t,
    per_class_metrics,
    summarize_runs,
)
from .calibration import expected_calibration_error

HALF_POINT = 0.005


# -- Medidas ---------------------------------------------------------------------
def prob_matrix(prob_fake) -> np.ndarray:
    """Matriz n×2 [P(verdadeira), P(falsa)] a partir da probabilidade da classe falsa."""
    p = np.asarray(prob_fake, dtype=float)
    return np.column_stack([1.0 - p, p])


def performance_row(y_true, y_pred) -> dict:
    """N, F1 macro, acurácia e medidas por classe."""
    return {
        "N": int(len(y_true)),
        "F1_macro": f1_macro(y_true, y_pred),
        "acuracia": accuracy(y_true, y_pred),
        **per_class_metrics(y_true, y_pred),
    }


def calibration_row(y_true, prob_fake) -> dict:
    """ECE, Brier, confiança média e confiança média nas predições incorretas.

    Mesmas definições de `cross_dataset.calibration_confidence_ood`.
    """
    P = prob_matrix(prob_fake)
    y = np.asarray(y_true).astype(int)
    pred, conf = P.argmax(1), P.max(1)
    err = pred != y
    return {
        "ECE": expected_calibration_error(P, y),
        "Brier": float(brier_score_loss(y, P[:, 1])),
        "confianca_media": float(conf.mean()),
        "confianca_media_nos_erros": float(conf[err].mean()) if err.any() else float("nan"),
    }


def summarize_by(df: pd.DataFrame, keys: Sequence[str], value_cols: Sequence[str],
                 run_col: str = "semente") -> pd.DataFrame:
    """Média e desvio-padrão entre execuções de cada coluna, por grupo."""
    rows = []
    for key, g in df.groupby(list(keys), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["n_execucoes"] = int(g[run_col].nunique())
        for c in value_cols:
            s = summarize_runs(g[c].to_numpy())
            row[f"{c}_media"], row[f"{c}_dp"] = s["media"], s["dp"]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(df: pd.DataFrame, keys: Sequence[str], by: str, a: str, b: str,
                      value_col: str, run_col: str = "semente") -> pd.DataFrame:
    """Diferença `a − b` de `value_col` em cada execução, com teste t pareado.

    `by` é a coluna cujos valores `a` e `b` identificam as duas medidas.
    """
    rows = []
    for key, g in df.groupby(list(keys), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        wide = g.pivot(index=run_col, columns=by, values=value_col)
        if a not in wide.columns or b not in wide.columns:
            continue
        d = (wide[a] - wide[b]).dropna()
        t = paired_t(d.to_numpy())
        rows.append({
            **dict(zip(keys, key)), "medida": value_col, "diferenca": f"{a} − {b}",
            "n_execucoes": t["n"], "media": t["media"], "dp": t["dp"],
            "ic_lo": t["ic_lo"], "ic_hi": t["ic_hi"], "t": t["t"], "p": t["p"],
            "n_negativas": t["n_negativas"], "n_positivas": t["n_positivas"],
        })
    return pd.DataFrame(rows)


# -- Fake.Br Corpus: mesma preparação e mesma divisão do script 17 ----------------
def fakebr_prepare(df_fakebr: pd.DataFrame, apply_preprocessing: bool = True):
    """Textos, rótulos e número do par, na ordem de `train_on_fakebr_eval_main`.

    O número do par é o nome do arquivo sem a extensão: no Fake.Br Corpus, a
    notícia falsa e a verdadeira de um par têm o mesmo número.
    """
    from ..preprocessing.text_cleaning import preprocess_base

    d = df_fakebr.dropna(subset=["text", "label"]).copy()
    lab = d["label"].astype(str).str.lower().map({"real": 0, "fake": 1})
    if lab.isna().any():
        raise ValueError("Rótulos inesperados no Fake.Br Corpus (esperado 'fake'/'real').")
    texts = d["text"].astype(str)
    texts = texts.apply(preprocess_base).tolist() if apply_preprocessing else texts.tolist()
    y = lab.astype(int).to_numpy()
    if "source_file" in d.columns:
        pair = d["source_file"].astype(str).str.replace(r"\.txt$", "", regex=True).to_numpy()
    else:
        pair = np.array([None] * len(d), dtype=object)
    return texts, y, pair


def fakebr_split_positions(y, split_seed: int = SEED):
    """Posições (treinamento, validação, teste) da divisão 70/10/20 do Fake.Br Corpus.

    Mesmas chamadas de `train_test_split` de `train_on_fakebr_eval_main`,
    aplicadas às posições: a divisão só depende do número de notícias, dos
    rótulos e da semente, então as partes e a ordem dentro delas são as mesmas.
    """
    y = np.asarray(y)
    idx = np.arange(len(y))
    idx_tr, idx_tmp, _, y_tmp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=split_seed,
    )
    idx_vl, idx_te, _, _ = train_test_split(
        idx_tmp, y_tmp, test_size=2 / 3, stratify=y_tmp, random_state=split_seed,
    )
    return idx_tr, idx_vl, idx_te


def logreg_inverse(texts_fbr: Sequence[str], y_fbr, idx_tr, idx_te,
                   X_main_test: Sequence[str], seed: int = SEED) -> dict:
    """Regressão logística sobre TF-IDF treinada no Fake.Br Corpus.

    Mesmo vetorizador e mesmos parâmetros da regressão logística do sentido
    direto (*script* 30), com os corpora trocados. Devolve a probabilidade da
    classe falsa no teste do próprio Fake.Br Corpus e no teste principal do
    FakeRecogna 2.0.
    """
    from ..features.vectorization import fit_tfidf

    y_fbr = np.asarray(y_fbr).astype(int)
    X_tr = [texts_fbr[i] for i in idx_tr]
    vec = fit_tfidf(X_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(vec.transform(X_tr), y_fbr[idx_tr])
    col = list(clf.classes_).index(1)
    p_in = clf.predict_proba(vec.transform([texts_fbr[i] for i in idx_te]))[:, col]
    p_out = clf.predict_proba(vec.transform(list(X_main_test)))[:, col]
    return {
        "prob_fake_fakebr_teste": p_in,
        "prob_fake_teste_principal": p_out,
        "n_treino": len(X_tr),
        "n_termos": len(vec.vocabulary_),
    }


def pred_from_prob(prob_fake) -> np.ndarray:
    """Classe prevista (1 = falsa quando a probabilidade passa de 0,5)."""
    return (np.asarray(prob_fake, dtype=float) > 0.5).astype(int)


# -- Pares do Fake.Br Corpus -------------------------------------------------------
def pair_exposure(pair, y, idx_tr, idx_vl, idx_te) -> pd.DataFrame:
    """Para cada notícia do teste, em que parte ficou a outra notícia do par."""
    y = np.asarray(y).astype(int)
    where: dict[tuple[str, int], str] = {}
    for name, idx in (("treinamento", idx_tr), ("validacao", idx_vl), ("teste", idx_te)):
        for i in idx:
            where[(str(pair[i]), int(y[i]))] = name
    rows = [{
        "pos": int(i), "par": str(pair[i]), "y_true": int(y[i]),
        "par_em": where.get((str(pair[i]), 1 - int(y[i])), "ausente"),
    } for i in idx_te]
    return pd.DataFrame(rows)


def rows_by_group(y_true, y_pred, groups: dict[str, np.ndarray]) -> list[dict]:
    """Desempenho em cada grupo de notícias (`groups`: nome → máscara booleana)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = []
    for name, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.sum() == 0:
            continue
        out.append({"grupo": name, **performance_row(y_true[mask], y_pred[mask])})
    return out


# -- Mesma checagem no treinamento e no teste --------------------------------------
def normalize_url(u) -> str | None:
    """Endereço de origem sem espaços, sem âncora e sem barra final (None se ausente)."""
    if u is None or (not isinstance(u, str) and pd.isna(u)):
        return None
    s = str(u).strip()
    if not s or s.lower() in ("nan", "none", "<na>"):
        return None
    s = s.split("#", 1)[0].rstrip("/")
    return s or None


def shared_source_flags(urls, idx_tr, idx_vl, idx_te) -> pd.DataFrame:
    """Para cada notícia do teste, quantas notícias de treinamento e de validação
    têm o mesmo endereço de origem."""
    norm = [normalize_url(u) for u in urls]
    c_tr = Counter(norm[i] for i in idx_tr if norm[i] is not None)
    c_vl = Counter(norm[i] for i in idx_vl if norm[i] is not None)
    rows = []
    for i in idx_te:
        u = norm[i]
        rows.append({
            "pos_full": int(i),
            "tem_endereco": u is not None,
            "n_no_treinamento": int(c_tr.get(u, 0)) if u is not None else 0,
            "n_na_validacao": int(c_vl.get(u, 0)) if u is not None else 0,
        })
    out = pd.DataFrame(rows)
    out["checagem_em_comum"] = (out["n_no_treinamento"] + out["n_na_validacao"]) > 0
    return out


# -- Leitura das predições gravadas ------------------------------------------------
def load_iid_predictions(pred_dir: Path, idx_te) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """Predições em distribuição de uma execução, alinhadas à ordem de `idx_te`.

    Lê `preds_iid_*.csv` (colunas `pos_full` e `pred_<classificador>`) e
    `preds_bert_ft_clean_iid.csv` (colunas `test_pos` e `y_pred`).
    """
    idx_te = np.asarray(idx_te)
    y_true, preds = None, {}
    files = sorted(Path(pred_dir).glob("preds_iid_*.csv"))
    bert = Path(pred_dir) / "preds_bert_ft_clean_iid.csv"
    if bert.exists():
        files.append(bert)
    for f in files:
        d = pd.read_csv(f)
        if "pos_full" not in d.columns:
            if "test_pos" not in d.columns:
                continue
            d["pos_full"] = idx_te[d["test_pos"].to_numpy()]
        d = d.set_index("pos_full").reindex(idx_te)
        if d["y_true"].isna().any():
            raise ValueError(f"{f.name}: notícias do teste sem predição")
        yt = d["y_true"].to_numpy().astype(int)
        if y_true is not None and not np.array_equal(y_true, yt):
            raise ValueError(f"{f.name}: rótulos diferentes dos demais arquivos")
        y_true = yt
        for c in d.columns:
            if c.startswith("pred_"):
                preds[c[len("pred_"):]] = d[c].to_numpy().astype(int)
            elif c == "y_pred":
                preds["bert_ft"] = d[c].to_numpy().astype(int)
    return y_true, preds


def load_inverse_run(seed_dir: Path) -> dict | None:
    """Predições e épocas do sentido inverso de uma execução (None se não rodou)."""
    seed_dir = Path(seed_dir)
    f_in = seed_dir / "predictions" / "preds_inverse_fakebr_indomain.csv"
    f_out = seed_dir / "predictions" / "preds_inverse_main_test.csv"
    if not (f_in.exists() and f_out.exists()):
        return None
    out = {"fakebr_teste": pd.read_csv(f_in), "teste_principal": pd.read_csv(f_out),
           "epocas": {}, "argumentos": {}, "codigo_sha256": None}
    man = seed_dir / "manifest_17_cross_dataset_inverse.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        out["epocas"] = m.get("valores", {}).get("epocas_rodadas", {})
        out["argumentos"] = m.get("argumentos", {})
        out["codigo_sha256"] = m.get("codigo_sha256")
        out["textos_sha256"] = m.get("textos_sha256", {})
    return out


INVERSE_CLASSIFIERS = ("ens2", "bert_ft")
INVERSE_EVALS = {"fakebr_teste": "em distribuição (Fake.Br Corpus)",
                 "teste_principal": "outro corpus (FakeRecogna 2.0)"}


def inverse_rows(run: dict, seed: int,
                 classifiers: Sequence[str] = INVERSE_CLASSIFIERS) -> list[dict]:
    """Desempenho e calibração do sentido inverso de uma execução."""
    rows = []
    for ev, label in INVERSE_EVALS.items():
        d = run[ev]
        for clf in classifiers:
            if f"pred_{clf}" not in d.columns:
                continue
            y = d["y_true"].to_numpy().astype(int)
            rows.append({
                "semente": int(seed), "classificador": clf, "avaliacao": label,
                **performance_row(y, d[f"pred_{clf}"].to_numpy().astype(int)),
                **calibration_row(y, d[f"prob_fake_{clf}"].to_numpy()),
            })
    return rows


def epochs_flat(epocas: dict) -> dict:
    """Épocas rodadas no sentido inverso em colunas (CNN, LSTM, BERTimbau)."""
    ens = epocas.get("ens2", {}) or {}
    return {"epocas_cnn": ens.get("CNN"), "epocas_lstm": ens.get("LSTM"),
            "epocas_bert_ft": epocas.get("bert_ft")}


# -- Sonda do ano de publicação -----------------------------------------------------
def _probe(name: str, M: np.ndarray, y: np.ndarray, tr, te, seed: int) -> dict:
    sc = StandardScaler().fit(M[tr])
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(sc.transform(M[tr]), y[tr])
    yp = clf.predict(sc.transform(M[te]))
    return {"sonda": name, "n_atributos": int(M.shape[1]), "N_treino": int(len(tr)),
            "N_teste": int(len(te)), "F1_macro": f1_macro(y[te], yp), "acuracia": accuracy(y[te], yp)}


def year_probe(years, y, idx_tr, idx_te, seed: int = SEED) -> pd.DataFrame:
    """Quanto o ano de publicação, sozinho, indica a classe.

    `years`: ano de cada notícia, com NaN quando a data não foi lida. A primeira
    linha repete a forma em que o ano entra na sonda de metadados (um número,
    com zero no lugar da data não lida, mais o indicador de ausência). As
    outras usam o ano como categoria: um indicador por ano visto no
    treinamento e um para a data não lida.
    """
    yr = pd.Series(np.asarray(years, dtype=float))
    y = np.asarray(y).astype(int)
    idx_tr, idx_te = np.asarray(idx_tr), np.asarray(idx_te)
    missing = yr.isna().to_numpy()
    rows = [_probe(
        "ano como número e indicador de data não lida",
        np.column_stack([yr.fillna(0).to_numpy(), missing.astype(float)]),
        y, idx_tr, idx_te, seed,
    )]
    cats = sorted(int(v) for v in yr.iloc[idx_tr].dropna().unique())
    C = np.column_stack([(yr == c).to_numpy().astype(float) for c in cats] + [missing.astype(float)])
    rows.append(_probe(
        "ano como categoria (um indicador por ano e um para a data não lida)",
        C, y, idx_tr, idx_te, seed,
    ))
    tr, te = idx_tr[~missing[idx_tr]], idx_te[~missing[idx_te]]
    if len(tr) and len(te) and len(np.unique(y[tr])) == 2:
        rows.append(_probe(
            "ano como categoria; treinamento e teste só com data lida",
            C[:, :-1], y, tr, te, seed,
        ))
    return pd.DataFrame(rows)


# -- Janela temporal: sorteios repetidos ---------------------------------------------
def window_resampling_logreg(
    df: pd.DataFrame,
    years: Sequence[int] = (2020, 2021),
    draws: Iterable[int] = range(50),
    text_col: str = "text_proc",
    label_col: str = "label_enc",
    lr_seed: int = SEED,
) -> pd.DataFrame:
    """Regressão logística nas quatro amostras da janela temporal, em vários sorteios.

    Em cada sorteio `r`, as amostras (`build_conditions`) e a divisão 70/10/20
    de cada uma (`official_split_indices`) usam a semente `r`, como o
    *script* 23 faz com a semente 42. O sorteio 42 repete o resultado dele.
    """
    from ..data.splits import official_split_indices
    from .temporal_window import build_conditions, tfidf_logreg_eval

    rows = []
    for r in draws:
        conds = build_conditions(df, years=tuple(years), label_col=label_col, seed=int(r))
        for name, d in conds.items():
            idx_tr, _, idx_te = official_split_indices(d, label_col=label_col, seed=int(r))
            X = d[text_col].astype(str).tolist()
            yv = d[label_col].to_numpy()
            res = tfidf_logreg_eval(
                [X[i] for i in idx_tr], yv[idx_tr], [X[i] for i in idx_te], yv[idx_te], seed=lr_seed,
            )
            rows.append({"sorteio": int(r), "condicao": name, "N_treino": int(len(idx_tr)),
                         "N_teste": int(len(idx_te)), "F1": res["F1"], "Accuracy": res["Accuracy"]})
    return pd.DataFrame(rows)


def window_resampling_summary(per_draw: pd.DataFrame, threshold: float = HALF_POINT) -> pd.DataFrame:
    """Resumo, entre os sorteios, do F1 de cada amostra e da diferença controle − janela."""
    wide = per_draw.pivot(index="sorteio", columns="condicao", values="F1")
    rows = []
    for kind, label in (("unbalanced", "proporção original"), ("balanced", "balanceada")):
        w, c = f"window_{kind}", f"control_{kind}"
        if w not in wide.columns or c not in wide.columns:
            continue
        d = (wide[c] - wide[w]).dropna()
        sw, sc_, sd = summarize_runs(wide[w].dropna()), summarize_runs(wide[c].dropna()), summarize_runs(d)
        rows.append({
            "amostra": label, "n_sorteios": int(len(d)),
            "F1_janela_media": sw["media"], "F1_janela_dp": sw["dp"],
            "F1_controle_media": sc_["media"], "F1_controle_dp": sc_["dp"],
            "diferenca_media": sd["media"], "diferenca_dp": sd["dp"],
            "diferenca_min": sd["min"], "diferenca_max": sd["max"],
            "diferenca_p2_5": float(np.percentile(d, 2.5)) if len(d) else float("nan"),
            "diferenca_p97_5": float(np.percentile(d, 97.5)) if len(d) else float("nan"),
            "n_acima_de_meio_ponto": int((d > threshold).sum()),
            "n_entre_menos_meio_e_meio_ponto": int((d.abs() <= threshold).sum()),
            "n_abaixo_de_menos_meio_ponto": int((d < -threshold).sum()),
        })
    return pd.DataFrame(rows)


__all__ = [
    "HALF_POINT",
    "prob_matrix",
    "performance_row",
    "calibration_row",
    "summarize_by",
    "paired_difference",
    "fakebr_prepare",
    "fakebr_split_positions",
    "logreg_inverse",
    "pred_from_prob",
    "pair_exposure",
    "rows_by_group",
    "normalize_url",
    "shared_source_flags",
    "load_iid_predictions",
    "load_inverse_run",
    "INVERSE_CLASSIFIERS",
    "INVERSE_EVALS",
    "inverse_rows",
    "epochs_flat",
    "year_probe",
    "window_resampling_logreg",
    "window_resampling_summary",
]
