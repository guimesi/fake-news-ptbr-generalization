"""Etapa 20 — BERTimbau FT: multi-semente independente + linha direta limpa.

Faz duas coisas em um único treino:
1. reexecuta o fine-tuning multi-semente com execuções
   INDEPENDENTES (set_seed antes da instanciação + shuffle semeado no loader
   de treino — correções aplicadas em `models/`), regravando
   `bertimbau_ft_multiseed.csv` e as chaves `BERTimbau FT [seed=*]` do cache.
2. reexecuta a linha DIRETA do BERTimbau FT na avaliação
   cross-dataset (→ Fake.br e → Extrativa) com o modelo limpo — substitui as
   linhas derivadas da execução de maio (quimera cabeça-42/backbone-7)
   — e regenera o diagnóstico de erros e a calibração OOD.

Também persiste:
- o checkpoint limpo `outputs/models/bertimbau_ft_clean_seed42.pt`
  (insumo da triangulação XAI, scripts/21);
- predições por exemplo (IID e OOD) em `outputs/metrics/predictions/`
  (para reprodutibilidade).

Backup prévio dos artefatos afetados em
`outputs/metrics/_pre_rerun_bert_2026-09/` (inclui snapshot do results.json).

Uso:
    python scripts/20_bert_ft_clean_multiseed.py                # seeds 42 7
    python scripts/20_bert_ft_clean_multiseed.py --seeds 42 7 2024

Execução por semente (`--train-seed S`): treina UMA vez, com a semente S (a
opção `--seeds` é ignorada), e grava só as próprias saídas na pasta da
execução (`outputs/metrics/cinco_execucoes/seed_S/`): não faz backup, não
junta linhas às tabelas de nome fixo e não toca no cache principal. O
classificador treinado vai para
`outputs/models/cinco_execucoes/bertimbau_ft_clean_seedS.pt`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import (
    RunManifest,
    add_run_args,
    in_run_mode,
    prepare_through_features,
    run_models_dir,
    run_pred_dir,
    train_seed_of,
)
from _training import make_predict_bert_ft, train_bert_classifier

METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ROOT / "outputs" / "models"
PREDS = METRICS / "predictions"
BACKUP = METRICS / "_pre_rerun_bert_2026-09"

AFFECTED = [
    METRICS / "17_cross_dataset_ood.csv",
    METRICS / "17_cross_dataset_delta.csv",
    METRICS / "17_polarity_audit_log.csv",
    METRICS / "bertimbau_ft_multiseed.csv",
    METRICS / "cm_ood_bertimbau_ft_fakebr_cm.csv",
    METRICS / "cm_ood_bertimbau_ft_fakebr_per_class.csv",
    METRICS / "cm_ood_bertimbau_ft_extrativa_cm.csv",
    METRICS / "cm_ood_bertimbau_ft_extrativa_per_class.csv",
    FIGURES / "cm_ood_bertimbau_ft_fakebr_cm.png",
    FIGURES / "cm_ood_bertimbau_ft_extrativa_cm.png",
    ROOT / "outputs" / ".cache" / "results.json",
    ROOT / "outputs" / ".cache" / "results_multiseed.json",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7],
                   help="sementes do fine-tuning (protocolo: 42 7; a primeira é a principal)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--skip-extrativa", action="store_true")
    add_run_args(p)
    args = p.parse_args()

    run_mode = args.train_seed is not None
    if not run_mode:
        BACKUP.mkdir(exist_ok=True)
        for f in AFFECTED:
            if f.exists():
                shutil.copy2(f, BACKUP / f.name)

    ctx = prepare_through_features(
        do_fakebr=True, do_extrativa=not args.skip_extrativa,
        fit_tfidf_vec=False,
        train_seed=args.train_seed, run_root=args.run_root,
    )
    if "df_fakebr" not in ctx.extras:
        print("Fake.br não carregado. Ajuste `data.fakebr_local_path` no config.")
        return 1
    man = RunManifest(ctx, "20_bert_ft_clean_multiseed", args)
    # Execução por semente: uma semente só, a do treinamento.
    seeds = [train_seed_of(ctx)] if in_run_mode(ctx) else list(args.seeds)
    models_dir = run_models_dir(ctx)
    preds_dir = run_pred_dir()
    if in_run_mode(ctx):
        from fakerecogna2.data import official_split_indices

        man.check_partition(ctx.df, *official_split_indices(ctx.df, seed=ctx.seed))
        for pname, txts in (("treino", ctx.X_train_text), ("validacao", ctx.X_val_text),
                            ("teste", ctx.X_test_text)):
            man.hash_texts(f"abstrativa_{pname}", txts)

    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score

    from fakerecogna2.evaluation import (
        calibration_confidence_ood,
        error_diagnosis_cross_dataset,
        evaluate_on_external_corpus,
    )
    from fakerecogna2.evaluation.confusion_matrices import save_cm
    from fakerecogna2.utils.io_utils import save_table

    # 1) Fine-tuning multi-semente INDEPENDENTE ------------------------------
    train_bert_classifier(ctx, epochs=args.epochs, seeds=seeds)
    f1_iid_clean = float(f1_score(
        ctx.y_test, ctx.predictions["BERTimbau FT"], average="macro",
        zero_division=0,
    ))
    print(f"\n[20] IID limpo (seed principal {seeds[0]}): "
          f"F1-macro={f1_iid_clean:.4f} (maio: 0.9621)")
    man.note("f1_iid", f1_iid_clean)
    man.note("epocas_rodadas", {"bert_ft": getattr(ctx.bert_clf, "epochs_run", None)})

    # 2) Checkpoint limpo (insumo da triangulação XAI) ------------------------
    ckpt = models_dir / f"bertimbau_ft_clean_seed{seeds[0]}.pt"
    torch.save(
        {"state_dict": ctx.bert_clf.state_dict(), "seed": seeds[0],
         "epochs": args.epochs, "f1_iid": f1_iid_clean},
        ckpt,
    )
    print(f"[20] checkpoint salvo: {ckpt}")

    # 3) Predições por exemplo — IID ------------------------------------------
    probs_iid = ctx.probabilities["BERTimbau FT"]
    pd.DataFrame({
        "test_pos": np.arange(len(ctx.y_test)),
        "y_true": ctx.y_test,
        "y_pred": ctx.predictions["BERTimbau FT"],
        "p_fake": probs_iid[:, 1],
    }).to_csv(preds_dir / "preds_bert_ft_clean_iid.csv", index=False)

    # 4) OOD direto com o modelo limpo ----------------------------------------
    predict_bert = make_predict_bert_ft(ctx, batch_size=32)
    results = [
        evaluate_on_external_corpus(
            ctx.extras["df_fakebr"], "text", "label", "BERTimbau FT → Fake.br",
            predict_bert, encoder=ctx.extras.get("label_encoder"),
        )
    ]
    if not args.skip_extrativa and ctx.extras.get("df_extr") is not None:
        results.append(
            evaluate_on_external_corpus(
                ctx.extras["df_extr"], "text", "label", "BERTimbau FT → Extrativa",
                predict_bert, encoder=ctx.extras.get("label_encoder"),
            )
        )

    for r in results:
        suffix = "fakebr" if "Fake.br" in r["model"] else "extrativa"
        save_cm(
            r["y_true"], r["y_pred"], model_name=r["model"],
            class_names=["real", "fake"],
            save_as_prefix=f"cm_ood_bertimbau_ft_{suffix}",
            title_suffix="cross-dataset",
        )
        pd.DataFrame({
            "y_true": r["y_true"], "y_pred": r["y_pred"],
            "p_fake": r["y_probs"][:, 1] if r.get("y_probs") is not None else np.nan,
        }).to_csv(preds_dir / f"preds_bert_ft_clean_ood_{suffix}.csv", index=False)

    # 5) Diagnóstico de erros + calibração OOD --------------------------------
    r_fbr = results[0]
    if r_fbr.get("y_probs") is not None:
        error_diagnosis_cross_dataset(
            np.asarray(r_fbr["y_probs"]), np.asarray(r_fbr["y_true"]),
            model_name="BERTimbau FT → Fake.br (limpo)",
            save_as="17_cross_error_diagnosis_bert_ft",
        )
    calibration_confidence_ood(results, save_as="17_calibration_ood_direct_bert")

    # 6) Merge nas tabelas canônicas (substitui só as linhas do BERT FT) ------
    rows_new = [{k: v for k, v in r.items()
                 if k not in ("y_true", "y_pred", "y_probs")} for r in results]
    if in_run_mode(ctx):
        # Execução por semente: grava só as próprias linhas, na pasta da
        # execução; as tabelas de nome fixo não são lidas nem alteradas.
        own = pd.DataFrame(rows_new)
        own["iid_f1"] = f1_iid_clean
        save_table(own, "17_cross_dataset_ood_bert_ft")
        print(f"\n[20] Execução da semente {seeds[0]} concluída.")
        print(own.to_string(index=False))
        return man.finish(0)
    ood = pd.read_csv(METRICS / "17_cross_dataset_ood.csv")
    ood = ood[~ood["model"].isin([r["model"] for r in rows_new])]
    ood = pd.concat([pd.DataFrame(rows_new), ood], ignore_index=True)
    ood.to_csv(METRICS / "17_cross_dataset_ood.csv", index=False)

    audit = [{"model": r["model"], "N": r["N"],
              "acc_direct": r["polarity_acc_direct"],
              "acc_flipped_hypothetical": r["polarity_acc_flipped"],
              "delta_flip_minus_direct":
                  r["polarity_acc_flipped"] - r["polarity_acc_direct"],
              "polarity_alert": r["polarity_alert"]} for r in rows_new]
    old_audit = pd.read_csv(METRICS / "17_polarity_audit_log.csv")
    old_audit = old_audit[~old_audit["model"].isin([a["model"] for a in audit])]
    pd.concat([pd.DataFrame(audit), old_audit], ignore_index=True).to_csv(
        METRICS / "17_polarity_audit_log.csv", index=False)

    # 7) 17_cross_dataset_delta.csv: atualiza as linhas BERT direta/interna ---
    delta_path = METRICS / "17_cross_dataset_delta.csv"
    if delta_path.exists():
        delta = pd.read_csv(delta_path)
        mcol = delta.columns[0]  # "Model"
        f1_iid_col = next(c for c in delta.columns if "IID" in c and "OOD" not in c)
        f1_ood_col = next(c for c in delta.columns if c.strip().startswith("F1")
                          and "OOD" in c)
        d_col = next(c for c in delta.columns if "Δ" in c or "Delta" in c or
                     ("IID" in c and "OOD" in c and c not in (f1_iid_col, f1_ood_col)))
        for r in rows_new:
            corpus_key = "Fake.br" if "Fake.br" in r["model"] else "Extrativa"
            mask = delta[mcol].astype(str).str.contains("BERTimbau", regex=False) & \
                delta.iloc[:, 1].astype(str).str.contains(corpus_key, regex=False)
            if mask.any():
                delta.loc[mask, f1_iid_col] = round(f1_iid_clean, 4)
                delta.loc[mask, f1_ood_col] = round(float(r["F1"]), 4)
                delta.loc[mask, d_col] = round(f1_iid_clean - float(r["F1"]), 4)
        delta.to_csv(delta_path, index=False)
        print(f"[20] 17_cross_dataset_delta.csv atualizado:\n"
              f"{delta.to_string(index=False)}")

    print("\n[20] Concluído. Compare com os valores de maio (quimera): "
          "OOD Fake.br F1=0.6833 / Extrativa F1=0.9829; IID seed42 F1=0.9621.")
    print(ood.to_string(index=False))
    return 0


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
