"""Etapa 35 — Validação cruzada dos classificadores principais (Tabela 20).

Estende a validação cruzada, hoje feita só no ensemble CNN+LSTM, à regressão
logística sobre TF-IDF e ao BERTimbau ajustado, nas MESMAS cinco divisões:
os dados na ordem treino + validação + teste da partição oficial, o mesmo
`StratifiedKFold` embaralhado com a semente 42 e, dentro de cada divisão, a
mesma validação interna de 10% (`evaluation.cross_validation.cv_fold_indices`).

Em cada divisão:
  - a regressão logística é treinada só na parte de treinamento da divisão
    (TF-IDF ajustado nessa parte) e avaliada na parte de teste (CPU);
  - o BERTimbau é ajustado com a semente 42 + número da divisão, como as redes
    do ensemble, com parada antecipada na validação interna (GPU).

A coluna do ensemble CNN+LSTM não é refeita: vem do arquivo congelado.
`--check-ensemble` roda o ensemble de novo nas mesmas divisões, só para
comparação (os pesos iniciais dependem do que rodou antes no processo, então
os valores ficam próximos dos congelados, sem ter de coincidir).

Saídas em `outputs/metrics/<run-root>/validacao_cruzada/`:
    35_cv_main_classifiers.csv            uma linha por divisão, média e desvio-padrão
    predictions/preds_cv_fold<k>.csv      predição e probabilidade por notícia
    manifest_35_cv_main_classifiers.json  registro da execução

O script pode ser retomado: uma divisão já gravada não é refeita (use `--force`).

Uso:
    python scripts/35_cv_main_classifiers.py --skip-bert      # só a regressão logística (CPU)
    python scripts/35_cv_main_classifiers.py                  # regressão logística + BERTimbau (GPU)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import (
    RUN_ROOT_DEFAULT,
    RunManifest,
    prepare_through_features,
    prepare_through_preprocessing,
    run_pred_dir,
)

FROZEN_CV = ROOT / "outputs" / "freeze" / "metrics" / "13_cross_validation.csv"
MODELS = (("tfidf_logreg", "TFIDF+LogReg"), ("bert_ft", "BERTimbau FT"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-logreg", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    p.add_argument("--check-ensemble", action="store_true",
                   help="roda de novo o ensemble CNN+LSTM nas mesmas divisões, para comparação (GPU)")
    p.add_argument("--bert-epochs", type=int, default=10)
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--folds", type=int, nargs="+", default=None,
                   help="divisões a rodar, de 1 a 5 (default: todas)")
    p.add_argument("--force", action="store_true", help="refaz divisões já gravadas")
    p.add_argument("--run-root", default=RUN_ROOT_DEFAULT,
                   help=f"pasta-raiz das execuções (default: {RUN_ROOT_DEFAULT})")
    args = p.parse_args()

    import numpy as np
    import pandas as pd

    from fakerecogna2.utils import get_logger, save_table, set_run_subdir

    # Saídas e cache de resultados numa pasta própria, sem tocar nos de nome fixo.
    set_run_subdir(f"{args.run_root}/validacao_cruzada")
    if args.check_ensemble:
        ctx = prepare_through_features(fit_tfidf_vec=False)
    else:
        ctx = prepare_through_preprocessing()
    man = RunManifest(ctx, "35_cv_main_classifiers", args, active=True)
    log = get_logger()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    from fakerecogna2.config import CV_FOLDS
    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation.cross_validation import cv_fold_indices
    from fakerecogna2.features.vectorization import fit_tfidf

    idx_tr, idx_vl, idx_te = official_split_indices(ctx.df, seed=ctx.seed)
    man.check_partition(ctx.df, idx_tr, idx_vl, idx_te)
    # Mesma ordem da validação cruzada do ensemble: treino + validação + teste.
    all_texts = list(ctx.X_train_text) + list(ctx.X_val_text) + list(ctx.X_test_text)
    all_y = np.concatenate([ctx.y_train, ctx.y_val, ctx.y_test]).astype(int)
    pos_full = np.concatenate([idx_tr, idx_vl, idx_te])
    if not np.array_equal(ctx.df["label_enc"].to_numpy()[pos_full], all_y):
        log.error("a ordem treino + validação + teste não corresponde à partição oficial")
        return man.finish(1)
    man.hash_texts("todas_as_noticias_na_ordem_da_validacao_cruzada", all_texts)

    folds = cv_fold_indices(all_y, n_splits=CV_FOLDS, val_frac=0.10, seed=ctx.seed)
    covered = np.sort(np.concatenate([te for _, _, te in folds]))
    if not np.array_equal(covered, np.arange(len(all_y))):
        log.error("as partes de teste das divisões não cobrem o corpus uma vez cada")
        return man.finish(1)
    for k, (tr, vl, te) in enumerate(folds, start=1):
        man.hash_labels(f"divisao{k}_teste", te)
        man.hash_labels(f"divisao{k}_validacao", np.sort(vl))
    man.note("tamanhos", {f"divisao{k}": [len(tr), len(vl), len(te)]
                          for k, (tr, vl, te) in enumerate(folds, start=1)})

    todo = sorted(set(args.folds)) if args.folds else list(range(1, CV_FOLDS + 1))
    if any(k < 1 or k > CV_FOLDS for k in todo):
        p.error(f"--folds aceita valores de 1 a {CV_FOLDS}")
    pred_dir = run_pred_dir()
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))
    extractor = None
    epochs: dict = {}
    status = 0

    for k in todo:
        tr, vl, te = folds[k - 1]
        path = pred_dir / f"preds_cv_fold{k}.csv"
        preds = pd.read_csv(path) if path.exists() else pd.DataFrame(
            {"pos_cv": te, "pos_full": pos_full[te], "y_true": all_y[te]})
        if not np.array_equal(preds["pos_cv"].to_numpy(), te):
            log.error(f"divisão {k}: o arquivo gravado tem outras notícias; apague-o ou use --force")
            status = 1
            continue
        X_tr, X_vl, X_te = ([all_texts[i] for i in idx] for idx in (tr, vl, te))
        y_tr, y_vl, y_te = all_y[tr], all_y[vl], all_y[te]

        if not args.skip_logreg and (args.force or "pred_tfidf_logreg" not in preds.columns):
            vec = fit_tfidf(X_tr)
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=ctx.seed).fit(
                vec.transform(X_tr), y_tr)
            P = clf.predict_proba(vec.transform(X_te))
            preds["pred_tfidf_logreg"] = P.argmax(1)
            preds["prob_fake_tfidf_logreg"] = P[:, 1]
            preds.to_csv(path, index=False)
            log.info(f"[cv] divisão {k} regressão logística F1="
                     f"{f1_score(y_te, P.argmax(1), average='macro'):.4f}")

        if not args.skip_bert and (args.force or "pred_bert_ft" not in preds.columns):
            import gc

            import torch

            from fakerecogna2.features import EmbeddingExtractor
            from fakerecogna2.models import train_bertimbau_finetune

            if extractor is None:
                extractor = ctx.extras.get("embedding_extractor") or EmbeddingExtractor(
                    device=ctx.device, max_seq_len=ctx.max_seq_len)
            clf_b, probs = train_bertimbau_finetune(
                extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
                max_seq_len=ctx.max_seq_len, device=ctx.device, seed=ctx.seed + (k - 1),
                result_key=f"BERTimbau FT [cv:divisao{k}]",
            )
            epochs[f"bert_ft_divisao{k}"] = getattr(clf_b, "epochs_run", None)
            preds["pred_bert_ft"] = probs.argmax(1).numpy()
            preds["prob_fake_bert_ft"] = probs[:, 1].numpy()
            # Gravadas com as predições para sobreviverem a uma retomada.
            preds["epocas_bert_ft"] = epochs[f"bert_ft_divisao{k}"]
            preds.to_csv(path, index=False)
            log.info(f"[cv] divisão {k} BERTimbau ajustado F1="
                     f"{f1_score(y_te, preds['pred_bert_ft'], average='macro'):.4f}")
            del clf_b
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Tabela: uma linha por divisão, a partir das predições gravadas ------------
    frozen = pd.read_csv(FROZEN_CV) if FROZEN_CV.exists() else None
    rows = []
    for k, (tr, vl, te) in enumerate(folds, start=1):
        row = {"fold": k, "n_treino": len(tr), "n_validacao": len(vl), "n_teste": len(te)}
        path = pred_dir / f"preds_cv_fold{k}.csv"
        if path.exists():
            d = pd.read_csv(path)
            for slug, _ in MODELS:
                if f"pred_{slug}" in d.columns:
                    row[f"f1_{slug}"] = float(f1_score(d["y_true"], d[f"pred_{slug}"],
                                                       average="macro", zero_division=0))
                    row[f"acc_{slug}"] = float(accuracy_score(d["y_true"], d[f"pred_{slug}"]))
            if "epocas_bert_ft" in d.columns and d["epocas_bert_ft"].notna().any():
                row["epocas_bert_ft"] = int(d["epocas_bert_ft"].dropna().iloc[0])
                epochs[f"bert_ft_divisao{k}"] = row["epocas_bert_ft"]
        if frozen is not None:
            hit = frozen[frozen["fold"].astype(str) == str(k)]
            if len(hit) == 1:
                row["f1_ens2_congelado"] = float(hit["f1_macro"].iloc[0])
                row["acc_ens2_congelado"] = float(hit["acc"].iloc[0])
        rows.append(row)
    tab = pd.DataFrame(rows)

    if args.check_ensemble:
        import torch

        from fakerecogna2.evaluation import cross_validate_ensemble
        from fakerecogna2.models import TextCNN, TextLSTM

        ed = ctx.extras.get("embed_dim", 768)
        all_emb = torch.cat([ctx.token_train, ctx.token_val, ctx.token_test], 0)
        again = cross_validate_ensemble(
            all_emb, all_y, all_texts,
            model_classes=[
                (TextCNN, dict(embed_dim=ed, num_classes=num_classes, dropout=0.5), "CNN"),
                (TextLSTM, dict(embed_dim=ed, hidden_dim=128, num_layers=2,
                                num_classes=num_classes, dropout=0.4), "LSTM"),
            ],
            device=ctx.device, seed=ctx.seed, save_as="35_cv_ensemble_de_novo",
        )
        again = again[again["fold"].astype(str).str.isdigit()]
        tab["f1_ens2_de_novo"] = again["f1_macro"].to_numpy(dtype=float)

    num = [c for c in tab.columns if c.startswith(("f1_", "acc_"))]
    complete = all(tab[c].notna().all() for c in num) and len(num) > 0
    summary = pd.DataFrame([
        {"fold": "mean", **tab[num].mean().to_dict()},
        {"fold": "std", **tab[num].std(ddof=1).to_dict()},
    ])
    out = pd.concat([tab, summary], ignore_index=True)
    save_table(out.round(6), "35_cv_main_classifiers")
    man.note("epocas_rodadas", epochs)
    man.note("tabela_completa", bool(complete))
    print("\n=== Validação cruzada dos classificadores principais ===\n"
          + out.round(4).to_string(index=False))
    return man.finish(status)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
