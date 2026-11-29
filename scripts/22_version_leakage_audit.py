"""Etapa 22 — Auditoria de vazamento Abstrativa ↔ Extrativa + classe × ano.

Motivação: a avaliação "→ Extrativa" aplica modelos
treinados no treino da Abstrativa ao corpus Extrativa inteiro, que contém
as mesmas notícias. Este script:

  1. relaciona as duas versões pela notícia original (título + URL) e marca,
     para cada linha da Extrativa, se o original está no treino, na
     validação ou no teste oficial da Abstrativa, se o texto é idêntico a um
     texto do treino e (opcional) se é quase-duplicata do treino;
  2. mede o efeito disso numa linha de base barata (TF-IDF + regressão
     logística) em fatias da Extrativa: protocolo atual, só vazadas, só
     pareadas com o teste, avaliação limpa;
  3. registra a distribuição classe × ano no corpus inteiro e por partição
     (janela temporal com as duas classes, insumo do script 23).

Saídas:
    outputs/metrics/25_version_leakage_overlap.csv    sobreposição por classe
    outputs/metrics/25_version_leakage_baseline.csv   efeito na linha de base
    outputs/metrics/25_class_by_year_full.csv         classe × ano (versão × partição)
    outputs/freeze/extrativa_eval_flags.csv           flags por linha da Extrativa
                                                      (posição na df_extr deduplicada,
                                                      insumo da reavaliação limpa
                                                      com BERT FT / ensemble)

CPU-only, sem embeddings (~5–10 min com quase-duplicatas; ~2 min sem).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_preprocessing

FREEZE = ROOT / "outputs" / "freeze"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-neardup", action="store_true",
                   help="pula a detecção de quase-duplicatas (MinHashLSH)")
    p.add_argument("--skip-baseline", action="store_true",
                   help="pula o efeito na linha de base TF-IDF + LogReg")
    p.add_argument("--lsh-threshold", type=float, default=0.85)
    args = p.parse_args()

    import pandas as pd

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.data.version_leakage import (
        add_neardup_flag,
        baseline_leakage_effect,
        class_by_year,
        flag_extrativa_rows,
        overlap_table,
    )
    from fakerecogna2.utils import save_table

    ctx = prepare_through_preprocessing(do_extrativa=True)
    df, df_extr = ctx.df, ctx.extras["df_extr"]
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    text_col = "text_proc"

    # 1) Sobreposição por partição -------------------------------------------
    flags = flag_extrativa_rows(df, df_extr, idx_tr, idx_vl, idx_te, text_col=text_col)
    if not args.skip_neardup:
        flags = add_neardup_flag(flags, df, df_extr, idx_tr, text_col=text_col,
                                 threshold=args.lsh_threshold)
    ov = overlap_table(flags)
    save_table(ov, "25_version_leakage_overlap")
    print("\n=== Sobreposição Extrativa × partições da Abstrativa ===")
    print(ov.to_string(index=False))

    FREEZE.mkdir(parents=True, exist_ok=True)
    flags.to_csv(FREEZE / "extrativa_eval_flags.csv", index=False)
    n_clean = int(flags["clean_eval"].sum())
    print(f"\n[leak] flags por linha salvas em outputs/freeze/extrativa_eval_flags.csv "
          f"({len(flags)} linhas; {n_clean} elegíveis para avaliação limpa)")

    # 2) Efeito na linha de base ---------------------------------------------
    if not args.skip_baseline:
        eff = baseline_leakage_effect(
            ctx.X_train_text, ctx.y_train, ctx.X_test_text, ctx.y_test,
            df_extr[text_col].astype(str).tolist(), flags, seed=ctx.seed,
        )
        save_table(eff, "25_version_leakage_baseline")
        print("\n=== Efeito do vazamento: TF-IDF + LogReg treinado na Abstrativa ===")
        print(eff.to_string(index=False))

    # 3) Classe × ano no corpus inteiro e por partição -------------------------
    parts = [
        class_by_year(df, "abstrativa", "total"),
        class_by_year(df.iloc[idx_tr], "abstrativa", "train"),
        class_by_year(df.iloc[idx_vl], "abstrativa", "val"),
        class_by_year(df.iloc[idx_te], "abstrativa", "test"),
        class_by_year(df_extr, "extrativa", "total"),
    ]
    cby = pd.concat(parts, ignore_index=True)
    save_table(cby, "25_class_by_year_full")
    tot = cby[(cby["versao"] == "abstrativa") & (cby["particao"] == "total")]
    print("\n=== Classe × ano, Abstrativa deduplicada (corpus inteiro) ===")
    print(tot.drop(columns=["versao", "particao"]).to_string(index=False))
    both = tot[tot["ambas_classes"] & (tot["ano"] != "sem data")]
    print(f"\n[ano] anos com as duas classes: {', '.join(both['ano'].tolist())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
