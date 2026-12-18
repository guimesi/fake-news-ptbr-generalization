"""Etapa 17 — Reexecução oficial do ramo inverso (Fake.br → FakeRecogna).

Correções em relação ao run original (ago/2026):
- rótulos na convenção canônica (0=real, 1=fake) fixados antes do treino;
- pré-processamento uniformizado (Fake.br passa pelo mesmo `preprocess_base`
  do corpus principal; antes o treino usava texto cru);
- backbone BERTimbau carregado limpo (sem reaproveitar backbone ajustado de
  execuções anteriores).

Regrava `17_cross_dataset_inverse_ood.csv`, `cm_ood_inverse_*` e a chave
`BERTimbau FT [Fake.br->Main]` do cache RESULTS. Backup prévio em
`outputs/metrics/_pre_rerun_inverso_2026-08/` e `outputs/backups/`.

Execução por semente: `--train-seed S` troca só o sorteio do treinamento (a
divisão 70/10/20 do Fake.br e a partição do corpus principal continuam na
semente 42) e grava tudo em `outputs/metrics/cinco_execucoes/seed_S/`.
Grava também as predições por notícia (teste do corpus principal e fatia
interna de teste do Fake.br) em `predictions/preds_inverse_*.csv`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import (
    RunManifest,
    add_run_args,
    prepare_through_preprocessing,
    run_pred_dir,
    train_seed_of,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs-deep", type=int, default=15)
    p.add_argument("--epochs-bert", type=int, default=5)
    add_run_args(p)
    args = p.parse_args()

    # Dados + splits + pré-processamento (CPU). Sem embeddings do corpus
    # principal: train_on_fakebr_eval_main extrai só o que precisa.
    ctx = prepare_through_preprocessing(
        do_fakebr=True, train_seed=args.train_seed, run_root=args.run_root)
    if "df_fakebr" not in ctx.extras:
        print("Fake.br não carregado. Ajuste `data.fakebr_local_path` no config.")
        return 1
    man = RunManifest(ctx, "17_cross_dataset_inverse", args)

    import pandas as pd

    from fakerecogna2.data import official_split_indices

    idx_tr, idx_vl, idx_te = official_split_indices(ctx.df, seed=ctx.seed)
    man.check_partition(ctx.df, idx_tr, idx_vl, idx_te)
    man.hash_texts("abstrativa_teste", ctx.X_test_text)

    from fakerecogna2.evaluation import train_on_fakebr_eval_main
    from fakerecogna2.features import EmbeddingExtractor

    # Backbone limpo (BERTimbau pré-treinado, sem fine-tuning prévio).
    extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)

    pout: dict = {}
    df_inv = train_on_fakebr_eval_main(
        df_fakebr=ctx.extras["df_fakebr"],
        X_main_test=ctx.X_test_text,
        y_main_test=ctx.y_test,
        extractor=extractor,
        tokenizer=extractor.tokenizer,
        bert_model=extractor.model,
        device=ctx.device,
        epochs_deep=args.epochs_deep,
        epochs_bert=args.epochs_bert,
        # Semente do treinamento; a divisão do Fake.br fica na semente da partição.
        seed=train_seed_of(ctx),
        split_seed=ctx.seed,
        predictions_out=pout,
    )
    pred_dir = run_pred_dir()
    pd.DataFrame({"pos_full": idx_te, **pout["main_test"]}).to_csv(
        pred_dir / "preds_inverse_main_test.csv", index=False)
    pd.DataFrame(pout["fakebr_indomain"]).to_csv(
        pred_dir / "preds_inverse_fakebr_indomain.csv", index=False)
    sp = pout["fakebr_split"]
    for pname in ("train", "val", "test"):
        man.hash_texts(f"fakebr_{pname}", sp[f"texts_{pname}"])
    man.note("fakebr_divisao", {k: sp[k] for k in ("n_train", "n_val", "n_test", "split_seed")})
    man.note("epocas_rodadas", pout.get("epochs", {}))
    print(df_inv.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
