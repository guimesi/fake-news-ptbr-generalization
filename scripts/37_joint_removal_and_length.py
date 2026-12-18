"""Etapa 37 — Retirada conjunta das três regularidades e comprimento igualado.

Dois complementos dos experimentos de remoção (scripts 24, 25 e 29), para os
mesmos três classificadores, na partição oficial e com as linhas preservadas:

  joint    as três regularidades saem do mesmo texto: resumo da classe falsa
           (TextRank, o mesmo do script 25), depois nomes de pessoas,
           organizações e locais (script 29) e depois pistas temporais
           (script 24), tudo sobre o texto bruto, antes do pré-processamento
  length   comprimento igualado: em cada partição, as notícias são truncadas
           até as duas classes terem a mesma distribuição de número de
           palavras (corte por quantil, sem sorteio)

Condições, por classificador:

  original              treino e teste com o texto atual (referência,
                        treinada aqui de novo)
  sensitivity_<v>       o MESMO classificador original no teste transformado
  retrain_<v>           treino e teste transformados

Com `length`, o classificador original e o treinado com o comprimento igualado
são avaliados também no Fake.Br Corpus inteiro (7.200 notícias, textos como no
script 30, sem transformação).

Saídas em outputs/metrics/<run-root>/seed_<S>/:
    37_joint_length.csv            modelo × condição × avaliação × Acc/F1/Δ
    37_joint_coverage.csv          nomes e pistas temporais por partição e classe
    37_length_equalization.csv     comprimento por partição e classe, antes e depois
    37_length_probe.csv            sonda de comprimento antes e depois do corte
    predictions/preds_joint_length.csv, preds_joint_length_fakebr.csv

A pasta-raiz padrão deste script é `cinco_execucoes_grupo3`; a das cinco
execuções só é lida, na agregação. O reconhecimento de nomes sobre ~52 mil
textos leva 10 a 20 min em CPU na primeira execução e depois vem do cache.
GPU para o restante (cerca de 1 h por semente). `--skip-ensemble --skip-bert`
roda só a regressão logística, em CPU.

Agregação (CPU), depois das execuções por semente:
    python scripts/37_joint_removal_and_length.py --aggregate
lê as pastas seed_<S> de --run-root e as predições das cinco execuções em
--reference-root, e grava em outputs/metrics/<run-root>/agregado/.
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
    add_run_args,
    cached_texts,
    prepare_through_preprocessing,
    run_pred_dir,
    train_seed_of,
)

SCRIPT = "37_joint_removal_and_length"
RUN_ROOT = "cinco_execucoes_grupo3"
VARIANTS = ("joint", "length")
MODELS = {"tfidf_logreg": "TFIDF+LogReg", "ens2": "Ens2 (CNN+LSTM)", "bert_ft": "BERTimbau FT"}


def run(args) -> int:
    """Uma execução: monta os textos, treina e grava as predições por notícia."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation.joint_length import FAKEBR, MAIN_TEST
    from fakerecogna2.features.vectorization import fit_tfidf
    from fakerecogna2.preprocessing.length_equalization import CLASS_NAMES, word_counts
    from fakerecogna2.preprocessing.text_cleaning import preprocess_base
    from fakerecogna2.utils import get_logger, save_table
    from fakerecogna2.utils.runs import sha256_array, sha256_texts

    log = get_logger()
    variants = [v for v in VARIANTS if v in args.only]
    do_joint, do_length = "joint" in variants, "length" in variants
    # Execução com uma variante só: nomes próprios, para não sobrescrever a completa.
    tag = "" if len(variants) == len(VARIANTS) else "_only_" + "_".join(variants)

    ctx = prepare_through_preprocessing(
        do_fakebr=do_length, train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, SCRIPT, args, part=tag.strip("_") or None)
    tseed = train_seed_of(ctx)  # semente do treinamento; a partição usa ctx.seed
    df = ctx.df
    idx_tr, idx_vl, idx_te = (np.asarray(i) for i in official_split_indices(df, seed=ctx.seed))
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    y = df["label_enc"].to_numpy()
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]
    parts = {"train": idx_tr, "val": idx_vl, "test": idx_te}
    orig_proc = df["text_proc"].astype(str).tolist()
    proc: dict[str, list[str]] = {"orig": orig_proc}
    preds = pd.DataFrame({"pos_full": idx_te, "y_true": y_te})
    preds_fbr = None

    def sl(lst, idxs):
        return [lst[i] for i in idxs]

    # Fake.Br Corpus: mesma preparação do script 30 --------------------------------
    fbr_texts, y_fbr = None, None
    if do_length:
        from fakerecogna2.evaluation.cross_dataset import encode_external_labels

        df_fbr = ctx.extras.get("df_fakebr")
        if df_fbr is None:
            log.error("Fake.Br Corpus não carregado; ajuste data.fakebr_local_path no config.")
            return man.finish(1)
        fbr_texts = [preprocess_base(t) for t in df_fbr["text"].astype(str).tolist()]
        y_fbr, mask = encode_external_labels(
            df_fbr["label"].astype(str).values, encoder=ctx.extras.get("label_encoder"))
        fbr_texts = [t for t, m in zip(fbr_texts, mask) if m]
        keep = [i for i, t in enumerate(fbr_texts) if len(t) >= 10]
        fbr_texts = [fbr_texts[i] for i in keep]
        y_fbr = np.asarray(y_fbr)[keep]
        man.hash_texts("fakebr_avaliado", fbr_texts)
        preds_fbr = pd.DataFrame({"y_true": y_fbr})

    # Retirada conjunta: resumo, nomes e pistas temporais, linhas preservadas ------
    if do_joint:
        from tqdm.auto import tqdm

        from fakerecogna2.preprocessing.joint_removal import mask_entities_then_dates
        from fakerecogna2.preprocessing.paraphrasing import (
            estimate_n_sentences,
            extractive_summarize,
        )

        raw = df["text"].astype(str).tolist()
        fake = y == 1
        n_sent = args.n_sentences or estimate_n_sentences(df, train_idx=idx_tr)

        def _summarize_fake() -> list[str]:
            out_ = list(raw)
            for i in tqdm(np.flatnonzero(fake), desc="TextRank (classe falsa)"):
                out_[i] = extractive_summarize(raw[i], n_sent)
            return out_

        # Mesma chamada do script 25: o resumo das cinco execuções é reaproveitado.
        payload, c_sum = cached_texts(
            "resumo_classe_falsa",
            {"n_sentences": int(n_sent), "sha256_textos": sha256_texts(raw),
             "sha256_classe_falsa": sha256_array(np.flatnonzero(fake))},
            lambda: {"sym_raw": _summarize_fake()},
        )
        sym_raw = payload["sym_raw"]
        labels = tuple(args.labels)
        payload, c_mask = cached_texts(
            "conjunta_nomes_e_pistas",
            {"labels": list(labels), "token_nomes": args.entity_token,
             "token_pistas": args.date_token, "sha256_textos": sha256_texts(sym_raw)},
            lambda: mask_entities_then_dates(
                sym_raw, labels=labels, entity_token=args.entity_token, date_token=args.date_token),
        )
        man.note("cache_de_textos", {"resumo": c_sum, "nomes_e_pistas": c_mask})
        ent_counts = np.asarray(payload["ent_counts"])
        date_counts = np.asarray(payload["date_counts"])
        proc["joint"] = [preprocess_base(t) for t in payload["masked"]]
        # Etapa intermediária (só o resumo), para comparar com o manifesto do script 25.
        sym_proc = [preprocess_base(t) for t in sym_raw]
        for pname, idxs in (("treino", idx_tr), ("validacao", idx_vl), ("teste", idx_te)):
            man.hash_texts(f"resumo_{pname}", sl(sym_proc, idxs))
        n_empty = sum(1 for t in proc["joint"] if len(t) < 10)
        log.info(f"[conjunta] n_sentences={n_sent}; cobertura dos nomes: {payload['ent_coverage']}; "
                 f"textos quase vazios depois das três retiradas: {n_empty}")

        w_orig, w_sym, w_joint = word_counts(orig_proc), word_counts(sym_proc), word_counts(proc["joint"])
        cov_rows = []
        for pname, idxs in parts.items():
            for lab, cname in CLASS_NAMES.items():
                sel = idxs[y[idxs] == lab]
                e, d = ent_counts[sel], date_counts[sel]
                cov_rows.append({
                    "particao": pname, "classe": cname, "n_docs": int(len(sel)),
                    "pct_docs_com_nome": round(100 * float((e > 0).mean()), 2),
                    "nomes_por_doc": round(float(e.mean()), 3),
                    "pct_docs_com_pista_temporal": round(100 * float((d > 0).mean()), 2),
                    "pistas_temporais_por_doc": round(float(d.mean()), 3),
                    "palavras_media_original": round(float(w_orig[sel].mean()), 1),
                    "palavras_media_resumo": round(float(w_sym[sel].mean()), 1),
                    "palavras_media_conjunta": round(float(w_joint[sel].mean()), 1),
                })
        cov_tab = pd.DataFrame(cov_rows)
        save_table(cov_tab, "37_joint_coverage")
        man.note("retirada_conjunta", {"n_sentences": int(n_sent), "textos_quase_vazios": int(n_empty),
                                       "cobertura_dos_nomes": payload["ent_coverage"]})
        preds["n_nomes"] = ent_counts[idx_te]
        preds["n_pistas_temporais"] = date_counts[idx_te]
        print("\n=== Retirada conjunta: cobertura por partição e classe ===\n" + cov_tab.to_string(index=False))
        del sym_proc, sym_raw, raw

    # Comprimento igualado, em cada partição separadamente ----------------------------
    if do_length:
        from fakerecogna2.preprocessing.length_equalization import (
            equalize_lengths_by_partition,
            length_probe,
            length_table,
        )

        proc["length"], len_before, len_after = equalize_lengths_by_partition(orig_proc, y, parts)
        len_tab = length_table(len_before, len_after, y, parts)
        save_table(len_tab, "37_length_equalization")
        probe = pd.DataFrame([
            {"texto": "original",
             **length_probe(len_before[idx_tr], y_tr, len_before[idx_te], y_te, seed=ctx.seed)},
            {"texto": "comprimento igualado",
             **length_probe(len_after[idx_tr], y_tr, len_after[idx_te], y_te, seed=ctx.seed)},
        ])
        save_table(probe, "37_length_probe")
        man.note("sonda_de_comprimento", probe.to_dict(orient="records"))
        preds["palavras_original"] = len_before[idx_te]
        preds["palavras_igualado"] = len_after[idx_te]
        print("\n=== Comprimento igualado ===\n" + len_tab.round(2).to_string(index=False)
              + "\n\n=== Sonda de comprimento ===\n" + probe.round(4).to_string(index=False))

    X = {v: (sl(t, idx_tr), sl(t, idx_vl), sl(t, idx_te)) for v, t in proc.items()}
    for vname, parts_v in X.items():
        for pname, txts in zip(("treino", "validacao", "teste"), parts_v):
            man.hash_texts(f"{vname}_{pname}", txts)
    man.hash_labels("rotulos_teste", y_te)
    epochs: dict = {}
    rows: list[dict] = []

    def record(slug: str, cond: str, yp, pf, fakebr: bool = False) -> None:
        """Guarda as predições de uma condição e a linha da tabela."""
        frame, yt, label = (preds_fbr, y_fbr, FAKEBR) if fakebr else (preds, y_te, MAIN_TEST)
        yp = np.asarray(yp).astype(int)
        frame[f"pred_{slug}_{cond}"] = yp
        frame[f"prob_fake_{slug}_{cond}"] = np.asarray(pf)
        rows.append({"modelo": MODELS[slug], "condicao": cond, "avaliacao": label, "N": int(len(yt)),
                     "Accuracy": float(accuracy_score(yt, yp)),
                     "F1": float(f1_score(yt, yp, average="macro", zero_division=0))})

    # Regressão logística -------------------------------------------------------------
    def fit_lr(X_train):
        vec = fit_tfidf(X_train)
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=ctx.seed).fit(
            vec.transform(X_train), y_tr)
        col = list(clf.classes_).index(1)

        def predict(texts):
            M = vec.transform(list(texts))
            return clf.predict(M), clf.predict_proba(M)[:, col]

        return predict

    lr = fit_lr(X["orig"][0])
    record("tfidf_logreg", "original", *lr(X["orig"][2]))
    for v in variants:
        record("tfidf_logreg", f"sensitivity_{v}", *lr(X[v][2]))
    if do_length:
        record("tfidf_logreg", "original", *lr(fbr_texts), fakebr=True)
    for v in variants:
        lr_v = fit_lr(X[v][0])
        record("tfidf_logreg", f"retrain_{v}", *lr_v(X[v][2]))
        if v == "length":
            record("tfidf_logreg", "retrain_length", *lr_v(fbr_texts), fakebr=True)
    log.info(f"[37] regressão logística: {[(r['condicao'], r['avaliacao'], round(r['F1'], 4)) for r in rows]}")
    man.note_rng("depois_da_preparacao")

    extractor = None
    if not (args.skip_ensemble and args.skip_bert):
        from fakerecogna2.features import EmbeddingExtractor
        extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))

    # Ensemble CNN+LSTM -----------------------------------------------------------------
    if not args.skip_ensemble:
        import gc

        import torch
        from torch.utils.data import DataLoader, TensorDataset

        from fakerecogna2.config import BATCH_SIZE
        from fakerecogna2.features import make_loaders
        from fakerecogna2.models import TextCNN, TextLSTM
        from fakerecogna2.models.ensemble_reuse import (
            capture_cpu_rng,
            eval_cnn_lstm,
            release_models,
            restore_cpu_rng,
            train_cnn_lstm_keep,
        )

        ed = extractor.embed_dim
        cnn_kw = dict(embed_dim=ed, num_classes=num_classes, dropout=0.5)
        lstm_kw = dict(embed_dim=ed, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.4)

        def eval_on(models, texts, y_eval, name):
            """Extrai, avalia e libera: um conjunto por vez na memória."""
            emb = extractor.extract_token_embs(texts)
            loader = DataLoader(
                TensorDataset(emb, torch.tensor(np.asarray(y_eval), dtype=torch.long)),
                batch_size=BATCH_SIZE)
            r_ = eval_cnn_lstm(models, loader, y_eval, device=ctx.device, name=name)
            del emb, loader
            gc.collect()
            return r_["y_pred"], r_["probs"].numpy()[:, 1]

        def loaders_for(variant: str):
            emb_tr, emb_vl, emb_te = (extractor.extract_token_embs(s) for s in X[variant])
            return make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)

        # Condição original: mesmas chamadas, na mesma ordem, dos scripts 24, 25 e 29.
        ld_tr, ld_vl, ld_te = loaders_for("orig")
        man.note_rng("antes_ens2_original")
        r = train_cnn_lstm_keep(TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
                                device=ctx.device, epochs=args.epochs, suffix="g3_orig", seed=tseed)
        record("ens2", "original", r["y_pred"], r["probs"].numpy()[:, 1])
        epochs["ens2_original"] = r["epochs_run"]
        del ld_tr, ld_vl, ld_te
        gc.collect()
        rng_retrain_start = None
        for v in variants:
            record("ens2", f"sensitivity_{v}", *eval_on(r["models"], X[v][2], y_te, f"g3_orig_{v}"))
            if rng_retrain_start is None:
                # Nos scripts 24, 25 e 29 o retreino começa depois do treinamento original
                # e de UMA avaliação adicional (cada passagem por um DataLoader tira um
                # número do gerador do torch). O estado é guardado no mesmo ponto.
                rng_retrain_start = capture_cpu_rng()
                man.note_rng("depois_ens2_original")
        if do_length:
            record("ens2", "original", *eval_on(r["models"], fbr_texts, y_fbr, "g3_orig_fakebr"),
                   fakebr=True)
        release_models(r)
        del r

        for v in variants:
            ld_tr, ld_vl, ld_te = loaders_for(v)
            # Cada retreino parte do mesmo estado, qualquer que seja a ordem das variantes.
            restore_cpu_rng(rng_retrain_start)
            man.note_rng(f"antes_ens2_retreino_{v}")
            r = train_cnn_lstm_keep(TextCNN, TextLSTM, cnn_kw, lstm_kw, ld_tr, ld_vl, ld_te, y_te,
                                    device=ctx.device, epochs=args.epochs, suffix=f"g3_{v}", seed=tseed)
            record("ens2", f"retrain_{v}", r["y_pred"], r["probs"].numpy()[:, 1])
            epochs[f"ens2_retrain_{v}"] = r["epochs_run"]
            del ld_tr, ld_vl, ld_te
            gc.collect()
            if v == "length":
                record("ens2", "retrain_length",
                       *eval_on(r["models"], fbr_texts, y_fbr, "g3_length_fakebr"), fakebr=True)
            release_models(r)
            del r
        log.info("[37] ensemble concluído")

    # BERTimbau FT ----------------------------------------------------------------------
    if not args.skip_bert:
        import gc

        import torch
        from _training import make_predict_bert_ft

        from fakerecogna2.models import train_bertimbau_finetune

        ctx.tokenizer = extractor.tokenizer
        for v in ["orig", *variants]:
            cond = "original" if v == "orig" else f"retrain_{v}"
            X_tr, X_vl, X_te = X[v]
            clf_b, probs = train_bertimbau_finetune(
                extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
                max_seq_len=ctx.max_seq_len, device=ctx.device, seed=tseed,
                result_key=f"BERTimbau FT [g3:{v}]",
            )
            record("bert_ft", cond, probs.argmax(1).numpy(), probs[:, 1].numpy())
            epochs[f"bert_ft_{cond}"] = getattr(clf_b, "epochs_run", None)
            ctx.bert_clf = clf_b
            predict = make_predict_bert_ft(ctx, batch_size=32)
            if v == "orig":
                for w in variants:
                    pr = predict(X[w][2])
                    record("bert_ft", f"sensitivity_{w}", pr.argmax(1), pr[:, 1])
            if do_length and v in ("orig", "length"):
                pr = predict(fbr_texts)
                record("bert_ft", cond, pr.argmax(1), pr[:, 1], fakebr=True)
            ctx.bert_clf = None
            del clf_b, predict
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log.info("[37] BERT FT concluído")

    out = pd.DataFrame(rows)
    ref = out[out["condicao"] == "original"].set_index(["modelo", "avaliacao"])["F1"]
    out["Δ F1 vs original"] = [round(f - ref[(m, a)], 4)
                               for m, a, f in zip(out["modelo"], out["avaliacao"], out["F1"])]
    out[["Accuracy", "F1"]] = out[["Accuracy", "F1"]].round(4)
    save_table(out, f"37_joint_length{tag}")
    pred_dir = run_pred_dir()
    preds.to_csv(pred_dir / f"preds_joint_length{tag}.csv", index=False)
    if preds_fbr is not None:
        preds_fbr.to_csv(pred_dir / f"preds_joint_length_fakebr{tag}.csv", index=False)
    man.note("epocas_rodadas", epochs)
    print("\n=== Retirada conjunta e comprimento igualado: modelo × condição ===\n"
          + out.to_string(index=False))
    return man.finish(0)


def aggregate(args) -> int:
    """Agregação entre execuções (CPU): lê as predições gravadas e compara."""
    import pandas as pd

    from fakerecogna2.config import TABLES_DIR
    from fakerecogna2.evaluation import joint_length as jl
    from fakerecogna2.evaluation.limitation_checks import paired_difference, summarize_by
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir

    set_run_subdir(f"{args.run_root}/agregado")
    log = get_logger()
    values, drops, checks, epochs, rng, runs = [], [], [], [], [], []
    for s in args.seeds:
        d = TABLES_DIR / args.run_root / f"seed_{s}"
        ref = TABLES_DIR / args.reference_root / f"seed_{s}"
        f_main = d / "predictions" / "preds_joint_length.csv"
        if not f_main.exists():
            log.warning(f"[37] semente {s}: sem predições em {d}; fica de fora.")
            continue
        main = pd.read_csv(f_main)
        values += jl.condition_rows(main, s, jl.MAIN_TEST)
        f_fbr = d / "predictions" / "preds_joint_length_fakebr.csv"
        if f_fbr.exists():
            fbr = pd.read_csv(f_fbr)
            values += jl.condition_rows(fbr, s, jl.FAKEBR)
            checks += jl.fakebr_original_check(fbr, ref / "predictions", s)
        frames = jl.load_reference_frames(ref / "predictions")
        if len(frames) < len(jl.REFERENCE_FILES):
            log.warning(f"[37] semente {s}: faltam predições das cinco execuções em {ref}.")
        drops += jl.individual_drops(frames, s)
        checks += jl.original_check(main, frames, s)
        m = jl.read_manifest(d / f"manifest_{SCRIPT}.json")
        if m is not None:
            runs.append({
                "semente": int(s), "estado": m.get("estado"),
                "codigo_sha256": (m.get("codigo_sha256") or "")[:12],
                "git_commit": (m.get("git_commit") or "")[:12],
                "codigo_alterado_sem_commit": len(m.get("codigo_alterado_sem_commit") or []),
                "duracao_min": m.get("duracao_min"),
            })
            epochs += jl.epochs_rows(m.get("valores", {}).get("epocas_rodadas", {}), s)
            rng += jl.rng_rows(
                m, {name: jl.read_manifest(ref / fname)
                    for name, fname in jl.REFERENCE_MANIFESTS.items()}, s)
    if not values:
        log.error(f"[37] nenhuma execução encontrada em {TABLES_DIR / args.run_root}.")
        return 1

    vals = pd.DataFrame(values)
    save_table(vals, "37_values_by_seed")
    measures = ["F1_macro", "acuracia", "revocacao_verdadeira", "revocacao_falsa"]
    summ = summarize_by(vals, ["classificador", "avaliacao", "condicao"], measures)
    save_table(summ, "37_values")
    pieces = [paired_difference(vals, ["classificador", "avaliacao"], "condicao", cond, "original", m)
              for cond in jl.CONDITIONS[1:] for m in ("F1_macro", "revocacao_verdadeira", "revocacao_falsa")]
    pieces = [d for d in pieces if len(d)]
    diffs = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    if len(diffs):
        save_table(diffs, "37_differences")

    drops_tab = pd.DataFrame(drops)
    jvs = jl.joint_vs_sum(vals, drops_tab) if len(drops_tab) else pd.DataFrame()
    if len(drops_tab):
        save_table(drops_tab, "37_individual_drops_by_seed")
    jvs_summ = jl.joint_vs_sum_summary(jvs) if len(jvs) else pd.DataFrame()
    if len(jvs):
        save_table(jvs, "37_joint_vs_sum_by_seed")
        save_table(jvs_summ, "37_joint_vs_sum")
    transfer = jl.length_transfer(vals)
    transfer_summ = jl.length_transfer_summary(transfer)
    if len(transfer):
        save_table(transfer, "37_length_fakebr_by_seed")
        save_table(transfer_summ, "37_length_fakebr")

    checks_tab = pd.DataFrame(checks)
    if len(checks_tab):
        save_table(checks_tab, "37_original_check")
    if epochs:
        save_table(pd.DataFrame(epochs), "37_epochs")
    if rng:
        save_table(pd.DataFrame(rng), "37_rng")
    runs_tab = pd.DataFrame(runs)
    if len(runs_tab):
        save_table(runs_tab, "37_runs")

    print("\n=== Valores (média e desvio-padrão entre execuções) ===\n" + summ.round(4).to_string(index=False))
    if len(diffs):
        print("\n=== Diferenças contra a condição original ===\n"
              + diffs[diffs["medida"] == "F1_macro"].round(4).to_string(index=False))
    if len(jvs):
        print("\n=== Retirada conjunta × soma das três em separado ===\n"
              + jvs_summ.round(4).to_string(index=False))
    if len(transfer):
        print("\n=== Comprimento igualado: Fake.Br Corpus ===\n"
              + transfer_summ.round(4).to_string(index=False))

    # Conferências: o que precisa de atenção antes de usar os números.
    problems = []
    if len(checks_tab):
        cmp_ = checks_tab[checks_tab["situacao"] == "comparada"]
        # Sem nenhuma comparação feita, a coluna das diferenças não existe.
        bad = cmp_[cmp_["n_predicoes_diferentes"] > 0] if len(cmp_) else cmp_
        print("\n=== Condição original × cinco execuções (predições diferentes) ===\n"
              + checks_tab.to_string(index=False))
        if len(bad):
            problems.append(f"{len(bad)} comparação(ões) da condição original com predições diferentes")
        if (checks_tab["situacao"] != "comparada").any():
            problems.append("há referência das cinco execuções que não pôde ser comparada")
    if len(runs_tab):
        if (runs_tab["estado"] != "ok").any():
            problems.append("há execução com manifesto diferente de 'ok'")
        if runs_tab["codigo_sha256"].nunique() > 1:
            problems.append("as execuções não têm a mesma impressão do código")
        if (runs_tab["codigo_alterado_sem_commit"] > 0).any():
            problems.append("há execução com código alterado sem commit")
    if rng and any(r["igual"] is False for r in rng):
        problems.append("há treinamento do ensemble que partiu de estado diferente do das cinco execuções")
    n_runs = vals["semente"].nunique()
    if n_runs < len(args.seeds):
        problems.append(f"{n_runs} de {len(args.seeds)} execuções encontradas")
    for msg in problems:
        log.warning(f"[37] atenção: {msg}")
    print(f"\nExecuções agregadas: {n_runs}. Pontos de atenção: {len(problems)}"
          + ("" if not problems else " (" + "; ".join(problems) + ")"))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS),
                   help="variantes a rodar (default: as duas)")
    p.add_argument("--labels", nargs="+", default=["PER", "ORG", "LOC"],
                   help="tipos de entidade a mascarar (spaCy)")
    p.add_argument("--entity-token", default="entmask")
    p.add_argument("--date-token", default="datamask")
    p.add_argument("--n-sentences", type=int, default=None,
                   help="sentenças por resumo (default: estimado no treino, como no script 25)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bert-epochs", type=int, default=10)
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    g = p.add_argument_group("agregação")
    g.add_argument("--aggregate", action="store_true",
                   help="só agrega (CPU): lê as execuções por semente já gravadas")
    g.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024, 123, 999],
                   help="execuções por semente lidas na agregação")
    g.add_argument("--reference-root", default=RUN_ROOT_DEFAULT,
                   help="pasta-raiz das cinco execuções, de onde saem as três quedas individuais "
                        f"e a condição original de referência (default: {RUN_ROOT_DEFAULT})")
    add_run_args(p)
    # Pasta-raiz própria: a das cinco execuções fica só para leitura.
    p.add_argument("--run-root", default=RUN_ROOT,
                   help=f"pasta-raiz das execuções deste script (default: {RUN_ROOT})")
    args = p.parse_args()
    return aggregate(args) if args.aggregate else run(args)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
