"""Etapa 6 — Análise estatística: log-odds (Seção 4) + McNemar (Seção 13.2).

Se chamado isoladamente, retreina os modelos para gerar predições. Use
`--from-04` se já rodou `04_train_deep_models.py` na mesma sessão Python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_features, prepare_through_preprocessing
from _training import train_bert_classifier, train_deep_ensemble


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--logodds-only", action="store_true",
        help="Só roda log-odds + chi² (não precisa treinar modelos).",
    )
    p.add_argument(
        "--no-bert", action="store_true",
        help="Não treina BERTimbau FT (pula essa entrada na McNemar).",
    )
    p.add_argument(
        "--train-only", action="store_true",
        help="Restringe o log-odds ao conjunto de treino; "
             "salva com sufixo _train, sem sobrescrever os CSVs descritivos.",
    )
    args = p.parse_args()

    from fakerecogna2.statistics import (
        MCNEMAR_FAMILY,
        chi2_top,
        lex_analysis,
        mcnemar_pairwise_holm,
    )

    def _lex(ctx, df, name):
        if args.train_only:
            from fakerecogna2.data import official_split_indices
            idx_tr, _, _ = official_split_indices(df, seed=ctx.seed)
            lex_analysis(df, name=f"{name}_train", train_idx=idx_tr)
        else:
            lex_analysis(df, name=name)

    if args.logodds_only:
        ctx = prepare_through_preprocessing()
        class_names = ctx.extras.get("class_names", ["fake", "real"])
        _lex(ctx, ctx.df, "abstrativa")
        if "df_extr" in ctx.extras:
            _lex(ctx, ctx.extras["df_extr"], "extrativa")
        chi2_top(ctx.df, class_names=class_names)
        return 0

    # Caminho completo: treina modelos + lex + McNemar
    ctx = prepare_through_features()
    class_names = ctx.extras.get("class_names", ["fake", "real"])
    _lex(ctx, ctx.df, "abstrativa")
    chi2_top(ctx.df, class_names=class_names)

    train_deep_ensemble(ctx)
    if not args.no_bert:
        train_bert_classifier(ctx)

    # Restrito à família pré-definida de 7 configurações do protocolo,
    # como no run_all.
    mcnemar_pairwise_holm(
        ctx.y_test,
        {k: ctx.predictions[k] for k in MCNEMAR_FAMILY if k in ctx.predictions},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
