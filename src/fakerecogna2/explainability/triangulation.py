"""Triangulação quantitativa de explicabilidade.

Aplica LIME, Integrated Gradients e Attention Rollout aos MESMOS exemplos e,
no caso do LIME, também ao BERTimbau ajustado — isolando diferença de método
de diferença de modelo — e mede a sobreposição entre os vinte
tokens mais atribuídos por método (disagreement problem; Krishna et al. 2022).

Decisões de protocolo (registradas aqui por serem restrições que os números
não mostram):
- Alinhamento palavra × subpalavra: subtokens WordPiece ("##...") são
  agregados à palavra anterior; o escore da palavra é a SOMA DOS VALORES
  ABSOLUTOS dos subtokens (magnitude, não polaridade).
- Comparação por magnitude absoluta em todos os métodos: o Attention Rollout
  é não assinado, e as convenções de sinal de LIME e IG diferem.
- Top-K por método = K palavras de maior magnitude (default 20), texto em
  minúsculas; sobreposição = coeficiente de Jaccard entre os conjuntos.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..config import LIME_NUM_SAMPLES, SEED
from ..utils.io_utils import save_table
from ..utils.logging_utils import get_logger

log = get_logger()


def merge_subwords(tokens: list[str], scores: np.ndarray) -> dict[str, float]:
    """Agrega subtokens WordPiece em palavras, somando |escore| por palavra."""
    agg: dict[str, float] = {}
    cur_word, cur_score = "", 0.0
    for tok, sc in zip(tokens, scores):
        if tok.startswith("##"):
            cur_word += tok[2:]
            cur_score += abs(float(sc))
            continue
        if cur_word:
            agg[cur_word.lower()] = agg.get(cur_word.lower(), 0.0) + cur_score
        cur_word, cur_score = tok, abs(float(sc))
    if cur_word:
        agg[cur_word.lower()] = agg.get(cur_word.lower(), 0.0) + cur_score
    return agg


def top_k_words(word_scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(word_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return float("nan")
    return len(a & b) / len(a | b)


def _lime_word_scores(
    text: str,
    predict_proba: Callable[[list[str]], np.ndarray],
    num_features: int,
    num_samples: int,
    class_names: list[str],
    seed: int,
) -> dict[str, float]:
    import lime.lime_text

    explainer = lime.lime_text.LimeTextExplainer(
        class_names=class_names, random_state=seed,
    )
    exp = explainer.explain_instance(
        text, predict_proba, num_features=num_features, num_samples=num_samples,
    )
    return {str(t).lower(): abs(float(w)) for t, w in exp.as_list()}


def run_triangulation(
    texts: list[str],
    y_test: np.ndarray,
    preds_bert: np.ndarray,
    class_names: list[str],
    bert_clf,
    tokenizer,
    device: str = "cpu",
    predict_bert_proba: Callable[[list[str]], np.ndarray] | None = None,
    predict_ens3_proba: Callable[[list[str]], np.ndarray] | None = None,
    n_per_cell: int = 3,
    top_k: int = 20,
    lime_num_features: int = 60,
    lime_num_samples: int = LIME_NUM_SAMPLES,
    seed: int = SEED,
    save_prefix: str | None = "24_xai_triangulation",
    targets: list[tuple[int, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Triangulação nos mesmos exemplos, sobre o MESMO modelo (BERTimbau FT).

    As células TP/TN/FP/FN são definidas pelas predições do BERTimbau FT
    limpo (`preds_bert`), de modo que IG, Rollout e LIME-no-BERT explicam o
    modelo cujas células dão as tags. Se `predict_ens3_proba` for fornecido,
    o LIME também roda no Ens3 sobre os MESMOS exemplos (par
    LIME-Ens3 × LIME-BERT isola a diferença de modelo sob método fixo).

    `targets` (lista de `(posição no teste, grupo)`) fixa as notícias em vez
    de sorteá-las pelas células de `preds_bert`. Serve para explicar outro
    treinamento do classificador nas MESMAS notícias: os grupos continuam os
    da lista, e `preds_bert` (as predições do classificador explicado) dá a
    classe-alvo do Integrated Gradients e a coluna `pred`.

    Returns:
        (df_por_exemplo, df_resumo_por_par, df_tokens_longos)
    """
    from .attention_rollout import AttentionRollout
    from .integrated_gradients import compute_integrated_gradients
    from .lime_explainer import select_lime_targets_4cells

    if targets is None:
        targets = select_lime_targets_4cells(
            y_test, preds_bert, class_names, n_per_bucket=n_per_cell, seed=seed,
        )
        log.info(f"[triangulação] {len(targets)} exemplos "
                 f"({n_per_cell} por célula), top-{top_k} por método")
    else:
        targets = [(int(i), str(t)) for i, t in targets]
        log.info(f"[triangulação] {len(targets)} exemplos de lista fixa, "
                 f"top-{top_k} por método")

    rollout = AttentionRollout(bert_clf, tokenizer, device=device)

    per_example: list[dict] = []
    token_rows: list[dict] = []
    for idx, tag in targets:
        text = texts[idx]
        target_cls = int(preds_bert[idx])

        methods: dict[str, dict[str, float]] = {}
        if predict_bert_proba is not None:
            methods["LIME (BERT FT)"] = _lime_word_scores(
                text, predict_bert_proba, lime_num_features,
                lime_num_samples, class_names, seed,
            )
        toks_ig, sc_ig = compute_integrated_gradients(
            text, target_cls, bert_clf, tokenizer, device=device,
        )
        if len(toks_ig):
            methods["Integrated Gradients"] = merge_subwords(toks_ig, sc_ig)
        toks_ro, sc_ro = rollout.explain(text)
        if len(toks_ro):
            methods["Attention Rollout"] = merge_subwords(toks_ro, sc_ro)
        if predict_ens3_proba is not None:
            methods["LIME (Ens3)"] = _lime_word_scores(
                text, predict_ens3_proba, lime_num_features,
                lime_num_samples, class_names, seed,
            )

        tops = {m: top_k_words(ws, top_k) for m, ws in methods.items()}
        for m, ranked in tops.items():
            for rank, (tok, sc) in enumerate(ranked, 1):
                token_rows.append({
                    "idx": int(idx), "tag": tag, "method": m,
                    "rank": rank, "token": tok, "abs_score": round(sc, 6),
                })

        row: dict = {"idx": int(idx), "tag": tag,
                     "true": class_names[int(y_test[idx])],
                     "pred": class_names[target_cls]}
        names = list(tops)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = {t for t, _ in tops[names[i]]}
                b = {t for t, _ in tops[names[j]]}
                row[f"jaccard@{top_k}: {names[i]} × {names[j]}"] = round(
                    jaccard(a, b), 4,
                )
        per_example.append(row)
        log.info(f"[triangulação] idx={idx} tag={tag} ok "
                 f"({', '.join(names)})")

    df_ex = pd.DataFrame(per_example)
    pair_cols = [c for c in df_ex.columns if c.startswith("jaccard")]
    summary_rows = []
    for c in pair_cols:
        v = df_ex[c].dropna()
        summary_rows.append({
            "par": c, "n": int(v.size),
            "jaccard_mean": round(float(v.mean()), 4),
            "jaccard_std": round(float(v.std(ddof=1)), 4) if v.size > 1 else 0.0,
            "jaccard_min": round(float(v.min()), 4),
            "jaccard_max": round(float(v.max()), 4),
        })
        for tag in sorted(df_ex["tag"].unique()):
            vt = df_ex.loc[df_ex["tag"] == tag, c].dropna()
            if vt.size:
                summary_rows.append({
                    "par": f"{c} [{tag}]", "n": int(vt.size),
                    "jaccard_mean": round(float(vt.mean()), 4),
                    "jaccard_std": round(float(vt.std(ddof=1)), 4) if vt.size > 1 else 0.0,
                    "jaccard_min": round(float(vt.min()), 4),
                    "jaccard_max": round(float(vt.max()), 4),
                })
    df_sum = pd.DataFrame(summary_rows)
    df_tok = pd.DataFrame(token_rows)

    if save_prefix is not None:
        save_table(df_ex, f"{save_prefix}_per_example")
        save_table(df_sum, f"{save_prefix}_summary")
        save_table(df_tok, f"{save_prefix}_top_tokens")
    return df_ex, df_sum, df_tok


__all__ = [
    "merge_subwords",
    "top_k_words",
    "jaccard",
    "run_triangulation",
]
