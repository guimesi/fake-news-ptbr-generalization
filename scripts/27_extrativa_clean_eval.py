"""Etapa 27 — Reavaliação limpa na versão Extrativa.

A avaliação "→ Extrativa" anterior usou o corpus Extrativa inteiro,
em que 70% das notícias têm o original no treino da Abstrativa e 50% dos
textos são idênticos ao treino (auditoria do script 22). Este script treina
os três modelos no split oficial da Abstrativa e os avalia apenas nas
fatias sem contaminação da Extrativa, definidas em
`outputs/freeze/extrativa_eval_flags.csv`:

  clean_eval      original fora de treino e validação (≈10,5 mil notícias)
  paired_test     original no teste oficial da Abstrativa (≈10,5 mil): a
                  mesma notícia, na outra versão, para comparação pareada
                  com o teste em distribuição

A avaliação no corpus inteiro (contaminada) não é refeita; os valores
anteriores (BERTimbau 0,9829; Ens3 0,9782) ficam como referência do
que a contaminação produzia.

Saídas:
    outputs/metrics/29_extrativa_clean_eval.csv            modelo × fatia × Acc/F1
    outputs/metrics/predictions/preds_extrativa_clean_eval.csv

Requer `outputs/freeze/extrativa_eval_flags.csv` (script 22). GPU recomendada
(~1–1,5 h com BERT). `--skip-ensemble --skip-bert` roda só o baseline em CPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_preprocessing

FLAGS = ROOT / "outputs" / "freeze" / "extrativa_eval_flags.csv"
PRED_DIR = ROOT / "outputs" / "metrics" / "predictions"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bert-epochs", type=int, default=10)
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    args = p.parse_args()

    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.utils import get_logger, save_table

    log = get_logger()
    if not FLAGS.exists():
        log.error(f"{FLAGS} não existe — rode scripts/22_version_leakage_audit.py antes.")
        return 1

    ctx = prepare_through_preprocessing(do_extrativa=True)
    df, df_extr = ctx.df, ctx.extras["df_extr"]
    flags = pd.read_csv(FLAGS)
    if len(flags) != len(df_extr):
        log.error(f"flags ({len(flags)}) e df_extr ({len(df_extr)}) têm tamanhos diferentes — "
                  "regenere as flags com o script 22 no mesmo ambiente.")
        return 1

    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    y = df["label_enc"].to_numpy()
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]
    proc = df["text_proc"].astype(str).tolist()
    X_tr, X_vl, X_te = ([proc[i] for i in idx] for idx in (idx_tr, idx_vl, idx_te))

    proc_e = df_extr["text_proc"].astype(str).tolist()
    y_e = df_extr["label_enc"].to_numpy()
    slices = {
        "clean_eval": np.flatnonzero(flags["clean_eval"].to_numpy()),
        "paired_test": np.flatnonzero(flags["orig_in_test"].to_numpy()),
    }
    Xs = {k: [proc_e[i] for i in v] for k, v in slices.items()}
    ys = {k: y_e[v] for k, v in slices.items()}
    for k, v in slices.items():
        log.info(f"[extr] fatia {k}: N={len(v)} classes={np.bincount(ys[k]).tolist()}")

    rows: list[dict] = []
    preds = {k: pd.DataFrame({"pos_extr": v, "y_true": ys[k]}) for k, v in slices.items()}

    def _add(model, fatia, y_true, yp):
        rows.append({"modelo": model, "fatia": fatia, "N": len(y_true),
                     "Accuracy": float(accuracy_score(y_true, yp)),
                     "F1": float(f1_score(y_true, yp, average="macro", zero_division=0))})

    # Baseline ----------------------------------------------------------------
    from sklearn.linear_model import LogisticRegression
    from fakerecogna2.features.vectorization import fit_tfidf
    vec = fit_tfidf(X_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=ctx.seed).fit(vec.transform(X_tr), y_tr)
    _add("TFIDF+LogReg", "abstrativa_test", y_te, clf.predict(vec.transform(X_te)))
    for k in slices:
        yp = clf.predict(vec.transform(Xs[k]))
        _add("TFIDF+LogReg", k, ys[k], yp)
        preds[k]["pred_tfidf_logreg"] = yp

    extractor = None
    if not (args.skip_ensemble and args.skip_bert):
        from fakerecogna2.features import EmbeddingExtractor
        extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))

    # Ensemble CNN+LSTM ---------------------------------------------------------
    if not args.skip_ensemble:
        from fakerecogna2.features import make_loaders
        from fakerecogna2.models import TextCNN, TextLSTM, train_ensemble_on_variant
        ed = extractor.embed_dim
        emb_tr, emb_vl, emb_te = (extractor.extract_token_embs(s) for s in (X_tr, X_vl, X_te))
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)
        extra = {}
        for k in slices:
            emb_k = extractor.extract_token_embs(Xs[k])
            extra[k] = (make_loaders(emb_tr, emb_vl, emb_k, y_tr, y_vl, ys[k])[2], ys[k])
            del emb_k
        r = train_ensemble_on_variant(
            TextCNN, TextLSTM,
            dict(embed_dim=ed, num_classes=num_classes, dropout=0.5),
            dict(embed_dim=ed, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.4),
            ld_tr, ld_vl, ld_te, y_te, device=ctx.device, epochs=args.epochs,
            suffix="extr_clean", seed=ctx.seed, extra_eval=extra,
        )
        _add("Ens2 (CNN+LSTM)", "abstrativa_test", y_te, np.asarray(r["y_pred"]))
        for k in slices:
            yp = np.asarray(r["extra"][k]["y_pred"])
            _add("Ens2 (CNN+LSTM)", k, ys[k], yp)
            preds[k]["pred_ens2"] = yp
        del emb_tr, emb_vl, emb_te, ld_tr, ld_vl, ld_te, extra
        log.info("[extr] ensemble concluído")

    # BERTimbau FT ------------------------------------------------------------
    if not args.skip_bert:
        import gc
        import torch
        from _training import make_predict_bert_ft
        from fakerecogna2.models import train_bertimbau_finetune
        ctx.tokenizer = extractor.tokenizer
        clf_b, probs = train_bertimbau_finetune(
            extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
            num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
            max_seq_len=ctx.max_seq_len, device=ctx.device, seed=ctx.seed,
            result_key="BERTimbau FT [extr_clean]",
        )
        _add("BERTimbau FT", "abstrativa_test", y_te, probs.argmax(1).numpy())
        ctx.bert_clf = clf_b
        pf = make_predict_bert_ft(ctx, batch_size=32)
        for k in slices:
            pr = pf(Xs[k])
            yp = pr.argmax(1)
            _add("BERTimbau FT", k, ys[k], yp)
            preds[k]["pred_bert_ft"] = yp
            preds[k]["prob_fake_bert_ft"] = pr[:, 1]
        ctx.bert_clf = None
        del clf_b; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("[extr] BERT FT concluído")

    out = pd.DataFrame(rows)
    out[["Accuracy", "F1"]] = out[["Accuracy", "F1"]].round(4)
    save_table(out, "29_extrativa_clean_eval")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([d.assign(fatia=k) for k, d in preds.items()], ignore_index=True).to_csv(
        PRED_DIR / "preds_extrativa_clean_eval.csv", index=False)
    print("\n=== Extrativa, fatias limpas: modelo × fatia ===\n" + out.to_string(index=False))
    return 0


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
