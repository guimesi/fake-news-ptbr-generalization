"""Etapa 30 — Direção direta FakeRecogna 2.0 → Fake.br para o ensemble de duas redes e o baseline.

Objetivo: uniformizar o ensemble do cross-dataset para CNN+LSTM (o de três
redes vinha da fase inicial) e completar a Tabela 5.3 com a regressão
logística sobre TF-IDF. Treina as
duas configurações na partição oficial da Abstrativa (mesmo procedimento
dos scripts 24, 25 e 27) e avalia no Fake.br inteiro (7.200 notícias), com
verificação de polaridade, métricas por classe e calibração fora de
distribuição.

Saídas:
    outputs/metrics/31_direct_fakebr_ens2_baseline.csv     modelo × Acc/F1/polaridade
    outputs/metrics/31_calibration_ood_direct_ens2_baseline.csv
    outputs/metrics/cm_ood_ens2_fakebr_{cm,per_class}.csv, cm_ood_tfidf_logreg_fakebr_*.csv
    outputs/metrics/predictions/preds_direct_fakebr_ens2_baseline.csv

GPU recomendada (~40 min). `--skip-ensemble` roda só o baseline em CPU.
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
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--skip-ensemble", action="store_true")
    add_run_args(p)
    args = p.parse_args()

    import numpy as np
    import pandas as pd

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation import evaluate_on_external_corpus
    from fakerecogna2.evaluation.confusion_matrices import save_cm
    from fakerecogna2.evaluation.cross_dataset import calibration_confidence_ood
    from fakerecogna2.preprocessing.text_cleaning import preprocess_base
    from fakerecogna2.utils import get_logger, save_table

    log = get_logger()
    ctx = prepare_through_preprocessing(
        do_fakebr=True, train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, "30_direct_fakebr_ens2_baseline", args)
    tseed = train_seed_of(ctx)  # semente do treinamento; a partição usa ctx.seed
    df_fbr = ctx.extras.get("df_fakebr")
    if df_fbr is None:
        log.error("Fake.br não carregado; ajuste data.fakebr_local_path no config.")
        return 1
    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    y = df["label_enc"].to_numpy()
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]
    proc = df["text_proc"].astype(str).tolist()
    X_tr, X_vl, X_te = ([proc[i] for i in idx] for idx in (idx_tr, idx_vl, idx_te))
    encoder = ctx.extras.get("label_encoder")
    for pname, txts in (("treino", X_tr), ("validacao", X_vl), ("teste", X_te)):
        man.hash_texts(f"abstrativa_{pname}", txts)
    man.hash_texts("fakebr_bruto", df_fbr["text"].astype(str).tolist())
    epochs: dict = {}
    # Predições no teste da Abstrativa (em distribuição), para a queda pareada.
    preds_iid = pd.DataFrame({"pos_full": idx_te, "y_true": y_te})

    results: list[dict] = []

    # Baseline: predict_fn com probabilidades ----------------------------------
    from sklearn.linear_model import LogisticRegression
    from fakerecogna2.features.vectorization import fit_tfidf
    vec = fit_tfidf(X_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=ctx.seed).fit(vec.transform(X_tr), y_tr)

    def predict_tfidf(texts):
        return clf.predict_proba(vec.transform(list(texts)))

    p_iid = predict_tfidf(X_te)
    preds_iid["pred_tfidf_logreg"] = p_iid.argmax(1)
    preds_iid["prob_fake_tfidf_logreg"] = p_iid[:, 1]

    # evaluate_on_external_corpus já aplica preprocess_base quando apply_preprocessing=True
    r = evaluate_on_external_corpus(df_fbr, "text", "label", "TFIDF+LogReg → Fake.br",
                                    predict_tfidf, encoder=encoder)
    results.append(r)

    # Ensemble CNN+LSTM ---------------------------------------------------------
    if not args.skip_ensemble:
        from fakerecogna2.features import EmbeddingExtractor, make_loaders
        from fakerecogna2.models import TextCNN, TextLSTM, train_ensemble_on_variant
        from fakerecogna2.evaluation.cross_dataset import encode_external_labels

        extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)
        ed = extractor.embed_dim
        num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))

        fbr_texts = [preprocess_base(t) for t in df_fbr["text"].astype(str).tolist()]
        y_fbr, mask = encode_external_labels(df_fbr["label"].astype(str).values, encoder=encoder)
        fbr_texts = [t for t, m in zip(fbr_texts, mask) if m]
        keep = [i for i, t in enumerate(fbr_texts) if len(t) >= 10]
        fbr_texts = [fbr_texts[i] for i in keep]; y_fbr = np.asarray(y_fbr)[keep]

        emb_tr, emb_vl, emb_te = (extractor.extract_token_embs(s) for s in (X_tr, X_vl, X_te))
        emb_fbr = extractor.extract_token_embs(fbr_texts)
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)
        ld_fbr = make_loaders(emb_tr, emb_vl, emb_fbr, y_tr, y_vl, y_fbr)[2]
        man.hash_texts("fakebr_avaliado", fbr_texts)
        man.note_rng("antes_ens2")
        res = train_ensemble_on_variant(
            TextCNN, TextLSTM,
            dict(embed_dim=ed, num_classes=num_classes, dropout=0.5),
            dict(embed_dim=ed, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.4),
            ld_tr, ld_vl, ld_te, y_te, device=ctx.device, epochs=args.epochs,
            suffix="direct_fbr", seed=tseed, extra_eval={"fakebr": (ld_fbr, y_fbr)},
        )
        epochs["ens2"] = res["epochs_run"]
        preds_iid["pred_ens2"] = np.asarray(res["y_pred"])
        preds_iid["prob_fake_ens2"] = res["probs"].numpy()[:, 1]
        log.info(f"[ens2] IID F1={res['F1']:.4f}")
        ex = res["extra"]["fakebr"]
        probs = np.asarray(ex["probs"])
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        yp = np.asarray(ex["y_pred"])
        acc_d = float(accuracy_score(y_fbr, yp)); acc_f = float(accuracy_score(y_fbr, 1 - yp))
        results.append({
            "Accuracy": acc_d,
            "Precision": precision_score(y_fbr, yp, average="macro", zero_division=0),
            "Recall": recall_score(y_fbr, yp, average="macro", zero_division=0),
            "F1": f1_score(y_fbr, yp, average="macro", zero_division=0),
            "N": len(y_fbr), "model": "Ens2 (CNN+LSTM) → Fake.br",
            "polarity_alert": acc_f > acc_d + 0.05, "polarity_acc_direct": acc_d, "polarity_acc_flipped": acc_f,
            "y_true": y_fbr, "y_pred": yp, "y_probs": probs,
            "iid_f1": float(res["F1"]),
        })
        del emb_tr, emb_vl, emb_te, emb_fbr

    # Saídas -----------------------------------------------------------------
    rows, preds = [], {}
    for r in results:
        name = r["model"]
        suffix = "ens2" if name.startswith("Ens2") else "tfidf_logreg"
        save_cm(r["y_true"], r["y_pred"], model_name=name, class_names=["real", "fake"],
                save_as_prefix=f"cm_ood_{suffix}_fakebr")
        rows.append({k: r[k] for k in ("model", "Accuracy", "Precision", "Recall", "F1", "N",
                                      "polarity_alert", "polarity_acc_direct", "polarity_acc_flipped")}
                    | ({"iid_f1": r["iid_f1"]} if "iid_f1" in r else {}))
        preds[f"pred_{suffix}"] = np.asarray(r["y_pred"])
        if r.get("y_probs") is not None:
            preds[f"prob_fake_{suffix}"] = np.asarray(r["y_probs"])[:, 1]
    out = pd.DataFrame(rows).round(4)
    save_table(out, "31_direct_fakebr_ens2_baseline")
    calibration_confidence_ood(results, save_as="31_calibration_ood_direct_ens2_baseline")
    n = min(len(v) for v in preds.values())
    pred_dir = run_pred_dir()
    pd.DataFrame({"y_true": np.asarray(results[0]["y_true"])[:n], **{k: v[:n] for k, v in preds.items()}}).to_csv(
        pred_dir / "preds_direct_fakebr_ens2_baseline.csv", index=False)
    preds_iid.to_csv(pred_dir / "preds_direct_fakebr_ens2_baseline_iid.csv", index=False)
    man.note("epocas_rodadas", epochs)
    man.note("n_por_classificador", {k: int(len(v)) for k, v in preds.items()})
    print("\n=== Direção direta → Fake.br ===\n" + out.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
