"""Etapa 29 — Mascaramento de entidades nomeadas.

Reexecução, com o reconhecedor de entidades efetivamente habilitado, do
mascaramento previsto no desenho original, que a versão anterior do código
não efetivava. Pessoas, organizações e locais (spaCy `pt_core_news_sm`,
rótulos PER/ORG/LOC) são substituídos por um marcador antes do
pré-processamento. Mesmo desenho do script 24 (pistas temporais), para os
três modelos escolhidos, no split oficial:

  original       treino e teste com o texto atual (referência, retreinada aqui)
  sensitivity    o MESMO modelo da condição original avaliado no teste mascarado
  retrain        treino e teste mascarados

Saídas:
    outputs/metrics/30_entity_masking.csv            modelo × condição × Acc/F1/Δ
    outputs/metrics/30_entity_masking_coverage.csv   cobertura por partição e classe (e por tipo)
    outputs/metrics/predictions/preds_entity_masking.csv

O NER sobre ~52 mil textos leva 10–20 min em CPU. GPU recomendada para o
restante (~2–3 h com BERT). `--skip-ensemble --skip-bert` roda só o baseline.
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
    cached_texts,
    in_run_mode,
    prepare_through_preprocessing,
    run_pred_dir,
    train_seed_of,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", nargs="+", default=["PER", "ORG", "LOC"],
                   help="tipos de entidade a mascarar (spaCy)")
    p.add_argument("--token", default="entmask")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bert-epochs", type=int, default=10)
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    add_run_args(p)
    args = p.parse_args()

    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation.temporal_window import tfidf_logreg_eval
    from fakerecogna2.preprocessing.entity_masking import mask_entities_corpus
    from fakerecogna2.preprocessing.text_cleaning import preprocess_base
    from fakerecogna2.utils import get_logger, save_table

    log = get_logger()
    ctx = prepare_through_preprocessing(train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, "29_entity_masking", args)
    tseed = train_seed_of(ctx)  # semente do treinamento; a partição usa ctx.seed
    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    y = df["label_enc"].to_numpy()
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]

    raw = df["text"].astype(str).tolist()
    labels = tuple(args.labels)
    if in_run_mode(ctx):
        # Execução por semente: o reconhecimento de entidades roda uma vez e é
        # reutilizado, para os textos mascarados serem os mesmos em todas.
        from fakerecogna2.utils.runs import sha256_texts
        payload, cinfo = cached_texts(
            "entidades_mascaradas",
            {"labels": list(labels), "token": args.token, "sha256_textos": sha256_texts(raw)},
            lambda: dict(zip(("masked_raw", "cov_all", "counts"),
                             mask_entities_corpus(raw, labels=labels, token=args.token))),
        )
        masked_raw, cov_all, counts = payload["masked_raw"], payload["cov_all"], payload["counts"]
        man.note("cache_de_textos", cinfo)
    else:
        masked_raw, cov_all, counts = mask_entities_corpus(raw, labels=labels, token=args.token)
    masked_proc = [preprocess_base(t) for t in masked_raw]
    orig_proc = df["text_proc"].astype(str).tolist()
    log.info(f"[ent] cobertura global: {cov_all}")

    # Cobertura por partição × classe ---------------------------------------
    counts = np.asarray(counts)
    cov_rows = []
    for pname, idxs in (("train", idx_tr), ("val", idx_vl), ("test", idx_te)):
        for lab, cname in ((0, "real"), (1, "fake")):
            sel = np.asarray([i for i in idxs if y[i] == lab])
            c = counts[sel]
            cov_rows.append({"particao": pname, "classe": cname, "n_docs": len(sel),
                             "docs_com_entidade": int((c > 0).sum()),
                             "pct_docs_com_entidade": round(100 * float((c > 0).mean()), 2),
                             "entidades_por_doc": round(float(c.mean()), 3)})
    cov_tab = pd.DataFrame(cov_rows)
    for k, v in cov_all.items():
        if k.startswith("n_"):
            cov_tab[k + "_global"] = v
    save_table(cov_tab, "30_entity_masking_coverage")
    print("\n=== Cobertura do NER (texto bruto) ===\n" + cov_tab.to_string(index=False))

    def sl(lst, idxs):
        return [lst[i] for i in idxs]

    X = {"orig": (sl(orig_proc, idx_tr), sl(orig_proc, idx_vl), sl(orig_proc, idx_te)),
         "mask": (sl(masked_proc, idx_tr), sl(masked_proc, idx_vl), sl(masked_proc, idx_te))}
    for vname, parts in X.items():
        for pname, txts in zip(("treino", "validacao", "teste"), parts):
            man.hash_texts(f"{vname}_{pname}", txts)
    man.hash_labels("rotulos_teste", y_te)
    epochs: dict = {}
    preds = pd.DataFrame({"pos_full": idx_te, "y_true": y_te, "n_entidades": counts[idx_te]})
    rows: list[dict] = []

    def _metrics(yp):
        return {"Accuracy": float(accuracy_score(y_te, yp)),
                "F1": float(f1_score(y_te, yp, average="macro", zero_division=0))}

    # Baseline ----------------------------------------------------------------
    from sklearn.linear_model import LogisticRegression
    from fakerecogna2.features.vectorization import fit_tfidf
    vec = fit_tfidf(X["orig"][0])
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=ctx.seed).fit(
        vec.transform(X["orig"][0]), y_tr)
    yp_o = clf.predict(vec.transform(X["orig"][2]))
    yp_s = clf.predict(vec.transform(X["mask"][2]))
    pf_o = clf.predict_proba(vec.transform(X["orig"][2]))[:, 1]
    pf_s = clf.predict_proba(vec.transform(X["mask"][2]))[:, 1]
    r_r = tfidf_logreg_eval(X["mask"][0], y_tr, X["mask"][2], y_te, seed=ctx.seed)
    for cond, yp, pf in (("original", yp_o, pf_o), ("sensitivity", yp_s, pf_s),
                         ("retrain", r_r["y_pred"], r_r["y_prob"])):
        rows.append({"modelo": "TFIDF+LogReg", "condicao": cond, **_metrics(yp)})
        preds[f"pred_tfidf_logreg_{cond}"] = yp
        preds[f"prob_fake_tfidf_logreg_{cond}"] = pf
    log.info(f"[ent] baseline: {[(r['condicao'], round(r['F1'], 4)) for r in rows]}")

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
        cnn_kw = dict(embed_dim=ed, num_classes=num_classes, dropout=0.5)
        lstm_kw = dict(embed_dim=ed, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.4)

        emb_tr, emb_vl, emb_te = (extractor.extract_token_embs(s) for s in X["orig"])
        emb_te_m = extractor.extract_token_embs(X["mask"][2])
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)
        ld_te_m = make_loaders(emb_tr, emb_vl, emb_te_m, y_tr, y_vl, y_te)[2]
        man.note_rng("antes_ens2_original")
        r = train_ensemble_on_variant(
            TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
            device=ctx.device, epochs=args.epochs, suffix="em_orig", seed=tseed,
            extra_eval={"masked_test": (ld_te_m, y_te)},
        )
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "original", **_metrics(np.asarray(r["y_pred"]))})
        preds["pred_ens2_original"] = np.asarray(r["y_pred"])
        preds["prob_fake_ens2_original"] = r["probs"].numpy()[:, 1]
        epochs["ens2_original"] = r["epochs_run"]
        ex = r["extra"]["masked_test"]
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "sensitivity", **_metrics(np.asarray(ex["y_pred"]))})
        preds["pred_ens2_sensitivity"] = np.asarray(ex["y_pred"])
        preds["prob_fake_ens2_sensitivity"] = ex["probs"].numpy()[:, 1]
        del emb_tr, emb_vl, emb_te, ld_tr, ld_vl, ld_te, ld_te_m

        emb_tr_m, emb_vl_m = (extractor.extract_token_embs(s) for s in X["mask"][:2])
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr_m, emb_vl_m, emb_te_m, y_tr, y_vl, y_te)
        man.note_rng("antes_ens2_retreino")
        r = train_ensemble_on_variant(
            TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
            device=ctx.device, epochs=args.epochs, suffix="em_mask", seed=tseed,
        )
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "retrain", **_metrics(np.asarray(r["y_pred"]))})
        preds["pred_ens2_retrain"] = np.asarray(r["y_pred"])
        preds["prob_fake_ens2_retrain"] = r["probs"].numpy()[:, 1]
        epochs["ens2_retrain"] = r["epochs_run"]
        del emb_tr_m, emb_vl_m, emb_te_m, ld_tr, ld_vl, ld_te
        log.info("[ent] ensemble concluído")

    # BERTimbau FT ------------------------------------------------------------
    if not args.skip_bert:
        import gc
        import torch
        from _training import make_predict_bert_ft
        from fakerecogna2.models import train_bertimbau_finetune
        ctx.tokenizer = extractor.tokenizer
        for variant, conds in (("orig", ("original", "sensitivity")), ("mask", ("retrain",))):
            X_tr, X_vl, X_te = X[variant]
            clf_b, probs = train_bertimbau_finetune(
                extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
                max_seq_len=ctx.max_seq_len, device=ctx.device, seed=tseed,
                result_key=f"BERTimbau FT [em:{variant}]",
            )
            yp = probs.argmax(1).numpy()
            rows.append({"modelo": "BERTimbau FT", "condicao": conds[0], **_metrics(yp)})
            preds[f"pred_bert_ft_{conds[0]}"] = yp
            preds[f"prob_fake_bert_ft_{conds[0]}"] = probs[:, 1].numpy()
            epochs[f"bert_ft_{conds[0]}"] = getattr(clf_b, "epochs_run", None)
            if len(conds) > 1:
                ctx.bert_clf = clf_b
                pr = make_predict_bert_ft(ctx, batch_size=32)(X["mask"][2])
                yp_m = pr.argmax(1)
                rows.append({"modelo": "BERTimbau FT", "condicao": conds[1], **_metrics(yp_m)})
                preds[f"pred_bert_ft_{conds[1]}"] = yp_m
                preds["prob_fake_bert_ft_sensitivity"] = pr[:, 1]
            ctx.bert_clf = None
            del clf_b; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log.info("[ent] BERT FT concluído")

    out = pd.DataFrame(rows)
    ref = out[out["condicao"] == "original"].set_index("modelo")["F1"]
    out["Δ F1 vs original"] = (out["F1"] - out["modelo"].map(ref)).round(4)
    out[["Accuracy", "F1"]] = out[["Accuracy", "F1"]].round(4)
    out["labels"] = "+".join(labels)
    save_table(out, "30_entity_masking")
    preds.to_csv(run_pred_dir() / "preds_entity_masking.csv", index=False)
    man.note("epocas_rodadas", epochs)
    print("\n=== Mascaramento de entidades: modelo × condição ===\n" + out.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
