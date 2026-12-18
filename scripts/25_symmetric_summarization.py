"""Etapa 25 — Sumarização simétrica das duas classes.

No FakeRecogna 2.0 apenas a classe verdadeira passa por sumarização
(abstrativa, por construção do corpus); a classe falsa entra crua. Este
experimento aplica sumarização extrativa (TextRank) à classe falsa, com o
número de sentenças estimado no treino para aproximar os comprimentos
médios, e mede o efeito nos três modelos escolhidos, no split oficial e
com as linhas preservadas (comparação pareada):

  original       treino e teste com o texto atual (referência, retreinada aqui)
  sensitivity    o MESMO modelo da condição original avaliado no teste simetrizado
  retrain        treino e teste simetrizados

Difere do script 11 em três pontos: não filtra nem reindexa
linhas (partições idênticas às oficiais), roda os três modelos e inclui a
condição de sensibilidade. Ressalva a declarar no texto: a sumarização da
classe falsa é extrativa, e a da verdadeira é abstrativa; o controle remove
a assimetria de comprimento e de compressão, e não a de procedimento.

Saídas:
    outputs/metrics/28_symmetric_summarization.csv          modelo × condição × Acc/F1/Δ
    outputs/metrics/28_symmetric_summarization_lengths.csv  comprimento por classe antes/depois
    outputs/metrics/predictions/preds_symmetric_summarization.csv

GPU recomendada (~2–3 h com BERT). `--skip-ensemble --skip-bert` roda só o
baseline em CPU (a sumarização de ~26 mil textos leva alguns minutos).

Execução por semente: `--train-seed S` troca só o sorteio do treinamento (a
partição continua na semente 42) e grava tudo em
`outputs/metrics/cinco_execucoes/seed_S/`, com manifesto da execução.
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
    p.add_argument("--n-sentences", type=int, default=None,
                   help="sentenças por resumo (default: estimado no treino)")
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
    from tqdm.auto import tqdm

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation.temporal_window import tfidf_logreg_eval
    from fakerecogna2.preprocessing.paraphrasing import estimate_n_sentences, extractive_summarize
    from fakerecogna2.preprocessing.text_cleaning import preprocess_base
    from fakerecogna2.utils import get_logger, save_table

    log = get_logger()
    ctx = prepare_through_preprocessing(train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, "25_symmetric_summarization", args)
    tseed = train_seed_of(ctx)  # semente do treinamento; a partição usa ctx.seed
    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    y = df["label_enc"].to_numpy()
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]
    fake = y == 1

    # Sumarização da classe falsa, linhas preservadas ----------------------------
    n_sent = args.n_sentences or estimate_n_sentences(df, train_idx=idx_tr)
    raw = df["text"].astype(str).tolist()
    def _summarize_fake() -> list[str]:
        out_ = list(raw)
        for i in tqdm(np.flatnonzero(fake), desc="TextRank (classe falsa)"):
            out_[i] = extractive_summarize(raw[i], n_sent)
        return out_

    if in_run_mode(ctx):
        # Execução por semente: o resumo roda uma vez e é reutilizado, para os
        # textos resumidos serem os mesmos em todas.
        from fakerecogna2.utils.runs import sha256_array, sha256_texts
        payload, cinfo = cached_texts(
            "resumo_classe_falsa",
            {"n_sentences": int(n_sent), "sha256_textos": sha256_texts(raw),
             "sha256_classe_falsa": sha256_array(np.flatnonzero(fake))},
            lambda: {"sym_raw": _summarize_fake()},
        )
        sym_raw = payload["sym_raw"]
        man.note("cache_de_textos", cinfo)
    else:
        sym_raw = _summarize_fake()
    sym_proc = [preprocess_base(t) for t in sym_raw]
    orig_proc = df["text_proc"].astype(str).tolist()
    n_empty = sum(1 for i in np.flatnonzero(fake) if len(sym_proc[i]) < 10)
    log.info(f"[sym] n_sentences={n_sent}; textos falsos quase vazios após resumo: {n_empty}")

    def _len(lst, idxs):
        return float(np.mean([len(lst[i].split()) for i in idxs]))

    len_rows = []
    for pname, idxs in (("train", idx_tr), ("test", idx_te)):
        for lab, cname in ((0, "real"), (1, "fake")):
            sel = [i for i in idxs if y[i] == lab]
            len_rows.append({"particao": pname, "classe": cname, "N": len(sel),
                             "tokens_bruto_original": round(_len(raw, sel), 1),
                             "tokens_bruto_simetrico": round(_len(sym_raw, sel), 1),
                             "tokens_proc_original": round(_len(orig_proc, sel), 1),
                             "tokens_proc_simetrico": round(_len(sym_proc, sel), 1)})
    len_tab = pd.DataFrame(len_rows)
    len_tab.attrs["n_sentences"] = n_sent
    save_table(len_tab, "28_symmetric_summarization_lengths")
    print(f"\n=== Comprimentos (n_sentences={n_sent}) ===\n" + len_tab.to_string(index=False))

    def sl(lst, idxs):
        return [lst[i] for i in idxs]

    X = {"orig": (sl(orig_proc, idx_tr), sl(orig_proc, idx_vl), sl(orig_proc, idx_te)),
         "sym": (sl(sym_proc, idx_tr), sl(sym_proc, idx_vl), sl(sym_proc, idx_te))}
    for vname, parts in X.items():
        for pname, txts in zip(("treino", "validacao", "teste"), parts):
            man.hash_texts(f"{vname}_{pname}", txts)
    man.hash_labels("rotulos_teste", y_te)
    epochs: dict = {}
    preds = pd.DataFrame({"pos_full": idx_te, "y_true": y_te})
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
    yp_s = clf.predict(vec.transform(X["sym"][2]))
    pf_o = clf.predict_proba(vec.transform(X["orig"][2]))[:, 1]
    pf_s = clf.predict_proba(vec.transform(X["sym"][2]))[:, 1]
    r_r = tfidf_logreg_eval(X["sym"][0], y_tr, X["sym"][2], y_te, seed=ctx.seed)
    for cond, yp, pf in (("original", yp_o, pf_o), ("sensitivity", yp_s, pf_s),
                         ("retrain", r_r["y_pred"], r_r["y_prob"])):
        rows.append({"modelo": "TFIDF+LogReg", "condicao": cond, **_metrics(yp)})
        preds[f"pred_tfidf_logreg_{cond}"] = yp
        preds[f"prob_fake_tfidf_logreg_{cond}"] = pf
    log.info(f"[sym] baseline: {[(r['condicao'], round(r['F1'], 4)) for r in rows]}")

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
        emb_te_s = extractor.extract_token_embs(X["sym"][2])
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)
        ld_te_s = make_loaders(emb_tr, emb_vl, emb_te_s, y_tr, y_vl, y_te)[2]
        man.note_rng("antes_ens2_original")
        r = train_ensemble_on_variant(
            TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
            device=ctx.device, epochs=args.epochs, suffix="ss_orig", seed=tseed,
            extra_eval={"sym_test": (ld_te_s, y_te)},
        )
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "original", **_metrics(np.asarray(r["y_pred"]))})
        preds["pred_ens2_original"] = np.asarray(r["y_pred"])
        preds["prob_fake_ens2_original"] = r["probs"].numpy()[:, 1]
        epochs["ens2_original"] = r["epochs_run"]
        ex = r["extra"]["sym_test"]
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "sensitivity", **_metrics(np.asarray(ex["y_pred"]))})
        preds["pred_ens2_sensitivity"] = np.asarray(ex["y_pred"])
        preds["prob_fake_ens2_sensitivity"] = ex["probs"].numpy()[:, 1]
        del emb_tr, emb_vl, emb_te, ld_tr, ld_vl, ld_te, ld_te_s

        emb_tr_s, emb_vl_s = (extractor.extract_token_embs(s) for s in X["sym"][:2])
        ld_tr, ld_vl, ld_te = make_loaders(emb_tr_s, emb_vl_s, emb_te_s, y_tr, y_vl, y_te)
        man.note_rng("antes_ens2_retreino")
        r = train_ensemble_on_variant(
            TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
            device=ctx.device, epochs=args.epochs, suffix="ss_sym", seed=tseed,
        )
        rows.append({"modelo": "Ens2 (CNN+LSTM)", "condicao": "retrain", **_metrics(np.asarray(r["y_pred"]))})
        preds["pred_ens2_retrain"] = np.asarray(r["y_pred"])
        preds["prob_fake_ens2_retrain"] = r["probs"].numpy()[:, 1]
        epochs["ens2_retrain"] = r["epochs_run"]
        del emb_tr_s, emb_vl_s, emb_te_s, ld_tr, ld_vl, ld_te
        log.info("[sym] ensemble concluído")

    # BERTimbau FT ------------------------------------------------------------
    if not args.skip_bert:
        import gc
        import torch
        from _training import make_predict_bert_ft
        from fakerecogna2.models import train_bertimbau_finetune
        ctx.tokenizer = extractor.tokenizer
        for variant, conds in (("orig", ("original", "sensitivity")), ("sym", ("retrain",))):
            X_tr, X_vl, X_te = X[variant]
            clf, probs = train_bertimbau_finetune(
                extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
                max_seq_len=ctx.max_seq_len, device=ctx.device, seed=tseed,
                result_key=f"BERTimbau FT [ss:{variant}]",
            )
            yp = probs.argmax(1).numpy()
            rows.append({"modelo": "BERTimbau FT", "condicao": conds[0], **_metrics(yp)})
            preds[f"pred_bert_ft_{conds[0]}"] = yp
            preds[f"prob_fake_bert_ft_{conds[0]}"] = probs[:, 1].numpy()
            epochs[f"bert_ft_{conds[0]}"] = getattr(clf, "epochs_run", None)
            if len(conds) > 1:
                ctx.bert_clf = clf
                pr = make_predict_bert_ft(ctx, batch_size=32)(X["sym"][2])
                yp_s = pr.argmax(1)
                rows.append({"modelo": "BERTimbau FT", "condicao": conds[1], **_metrics(yp_s)})
                preds[f"pred_bert_ft_{conds[1]}"] = yp_s
                preds["prob_fake_bert_ft_sensitivity"] = pr[:, 1]
            ctx.bert_clf = None
            del clf; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log.info("[sym] BERT FT concluído")

    out = pd.DataFrame(rows)
    ref = out[out["condicao"] == "original"].set_index("modelo")["F1"]
    out["Δ F1 vs original"] = (out["F1"] - out["modelo"].map(ref)).round(4)
    out[["Accuracy", "F1"]] = out[["Accuracy", "F1"]].round(4)
    out["n_sentences"] = n_sent
    save_table(out, "28_symmetric_summarization")
    preds.to_csv(run_pred_dir() / "preds_symmetric_summarization.csv", index=False)
    man.note("epocas_rodadas", epochs)
    man.note("n_sentences", int(n_sent))
    print("\n=== Sumarização simétrica: modelo × condição ===\n" + out.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
