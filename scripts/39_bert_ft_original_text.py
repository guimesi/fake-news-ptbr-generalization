"""Etapa 39 — BERTimbau ajustado com o texto original (conferência do pré-processamento).

Todos os classificadores do trabalho recebem o texto depois de
`preprocess_base` (minúsculas, sem números, pontuação e *stopwords*). Esta
etapa treina o BERTimbau ajustado com o texto como o corpus o traz, com
pontuação, números e *stopwords* (só as marcas do resumidor, como `</s>`, são
retiradas), e mede o F1 macro no teste principal e no Fake.Br Corpus. A
pergunta é se a queda entre corpora depende do pré-processamento.

Mesma partição, mesma função de treinamento e mesmos limites do BERTimbau
ajustado dos outros experimentos (até 10 épocas, lote de 16, até 200 *tokens*).
O Fake.Br Corpus entra em minúsculas, porque o FakeRecogna 2.0 vem todo em
minúsculas. É uma conferência de um classificador: os demais classificadores
e os experimentos de remoção continuam com o texto pré-processado.

Uso:
    python scripts/39_bert_ft_original_text.py --train-seed 42 --run-root cinco_execucoes_grupo3
    python scripts/39_bert_ft_original_text.py --aggregate --run-root cinco_execucoes_grupo3

Saídas na pasta da execução (outputs/metrics/<run-root>/seed_S/):
    39_original_text.csv                 avaliação × F1 macro, medidas por classe e calibração
    39_original_text_tokens.csv          comprimento em tokens e fração cortada, por texto e classe
    predictions/preds_original_text_main_test.csv
    predictions/preds_original_text_fakebr.csv
    manifest_39_bert_ft_original_text.json

Com `--aggregate` (CPU, sem treinar), em outputs/metrics/<run-root>/agregado/:
comparação, semente a semente, com o BERTimbau ajustado das cinco execuções
(texto pré-processado), lido de `--reference-root`.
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

MAIN, FBR = "teste principal", "Fake.Br Corpus"
PREP, ORIG = "texto pré-processado", "texto original"


def aggregate(args) -> int:
    """Compara o texto original com o pré-processado nas execuções já rodadas (CPU)."""
    import numpy as np
    import pandas as pd

    from fakerecogna2.config import TABLES_DIR
    from fakerecogna2.evaluation import limitation_checks as lc
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir

    log = get_logger()
    set_run_subdir(f"{args.run_root}/agregado")
    rows, missing = [], []
    for s in args.seeds:
        new = TABLES_DIR / args.run_root / f"seed_{s}" / "predictions"
        ref = TABLES_DIR / args.reference_root / f"seed_{s}" / "predictions"
        files = {(ORIG, MAIN): new / "preds_original_text_main_test.csv",
                 (ORIG, FBR): new / "preds_original_text_fakebr.csv",
                 (PREP, MAIN): ref / "preds_bert_ft_clean_iid.csv",
                 (PREP, FBR): ref / "preds_bert_ft_clean_ood_fakebr.csv"}
        if not all(f.exists() for f in files.values()):
            missing.append(s)
            continue
        tabs = {k: pd.read_csv(f) for k, f in files.items()}
        for ev in (MAIN, FBR):
            a, b = tabs[(ORIG, ev)], tabs[(PREP, ev)]
            if not np.array_equal(a["y_true"].to_numpy().astype(int), b["y_true"].to_numpy().astype(int)):
                raise SystemExit(f"semente {s}, {ev}: as notícias não são as mesmas nas duas execuções")
            rows.append({"semente": int(s), "texto": ORIG, "avaliacao": ev,
                         **lc.performance_row(a["y_true"], a["pred_bert_ft"]),
                         **lc.calibration_row(a["y_true"], a["prob_fake_bert_ft"])})
            rows.append({"semente": int(s), "texto": PREP, "avaliacao": ev,
                         **lc.performance_row(b["y_true"], b["y_pred"]),
                         **lc.calibration_row(b["y_true"], b["p_fake"])})
    if missing:
        log.warning(f"[39] sementes sem as quatro tabelas de predições, fora da agregação: {missing}")
    if not rows:
        log.error("[39] nenhuma execução completa encontrada.")
        return 1
    by_seed = pd.DataFrame(rows)
    save_table(by_seed, "39_original_text_by_seed")
    summ = lc.summarize_by(by_seed, ["texto", "avaliacao"],
                           ["F1_macro", "ECE", "confianca_media_nos_erros",
                            "revocacao_verdadeira", "revocacao_falsa"])
    save_table(summ, "39_original_text")
    diffs = [lc.paired_difference(by_seed, ["avaliacao"], "texto", ORIG, PREP, m) for m in ("F1_macro", "ECE")]
    diffs.append(lc.paired_difference(by_seed, ["texto"], "avaliacao", MAIN, FBR, "F1_macro"))
    # Queda entre corpora de cada texto, e a diferença entre as duas quedas.
    wide = by_seed.pivot_table(index=["semente", "texto"], columns="avaliacao", values="F1_macro").reset_index()
    wide["queda"] = wide[MAIN] - wide[FBR]
    wide["medida_da_linha"] = "queda entre corpora"
    diffs.append(lc.paired_difference(wide, ["medida_da_linha"], "texto", ORIG, PREP, "queda"))
    dif = pd.concat(diffs, ignore_index=True)
    save_table(dif, "39_original_text_differences")
    print("\n=== BERTimbau ajustado: texto original e texto pré-processado ===\n"
          + summ.round(4).to_string(index=False))
    print("\n=== Diferenças pareadas ===\n" + dif.round(4).to_string(index=False))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bert-epochs", type=int, default=10)
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--aggregate", action="store_true",
                   help="só compara as execuções já rodadas com as de --reference-root (CPU)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024, 123, 999],
                   help="com --aggregate: execuções por semente a ler")
    p.add_argument("--reference-root", default="cinco_execucoes",
                   help="com --aggregate: execuções do BERTimbau ajustado com o texto pré-processado")
    add_run_args(p)
    args = p.parse_args()
    if args.aggregate:
        return aggregate(args)

    import numpy as np
    import pandas as pd

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation import limitation_checks as lc
    from fakerecogna2.preprocessing.original_text import (
        clean_original_text,
        count_special_marks,
        truncation_stats,
    )
    from fakerecogna2.utils import get_logger, save_table

    log = get_logger()
    ctx = prepare_through_preprocessing(train_seed=args.train_seed, run_root=args.run_root,
                                        do_fakebr=True)
    dfb = ctx.extras.get("df_fakebr")
    if dfb is None:
        log.error("[39] Fake.Br Corpus não carregado; ajuste data.fakebr_local_path no config.")
        return 1
    man = RunManifest(ctx, "39_bert_ft_original_text", args)
    tseed = train_seed_of(ctx)  # semente do treinamento; a partição usa ctx.seed
    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    y = df["label_enc"].to_numpy().astype(int)
    y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]

    # Texto original do corpus principal: só saem as marcas do resumidor.
    raw = df["text"].astype(str).tolist()
    marks = count_special_marks(raw)
    orig = [clean_original_text(t) for t in raw]
    proc = df["text_proc"].astype(str).tolist()
    X_tr, X_vl, X_te = ([orig[i] for i in idx] for idx in (idx_tr, idx_vl, idx_te))
    for pname, txts in (("treino", X_tr), ("validacao", X_vl), ("teste", X_te)):
        man.hash_texts(f"original_{pname}", txts)
    man.hash_labels("rotulos_teste", y_te)
    man.note("marcas_retiradas_n_textos", marks)
    log.info(f"[39] marcas do resumidor retiradas (número de textos): {marks}")

    # Fake.Br Corpus: texto original em minúsculas, na ordem das outras avaliações.
    fbr_raw, y_fbr, pair = lc.fakebr_prepare(dfb, apply_preprocessing=False)
    fbr_proc, _, _ = lc.fakebr_prepare(dfb, apply_preprocessing=True)
    X_fbr = [clean_original_text(t, lowercase=True) for t in fbr_raw]
    man.hash_texts("fakebr_original", X_fbr)

    from fakerecogna2.features import EmbeddingExtractor

    extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))

    # Comprimento em tokens: quanto do texto cabe no limite, com e sem pré-processamento.
    tok_rows = []
    for corpus, labels, sel, variants in (
        (MAIN, y_te, idx_te, ((ORIG, orig), (PREP, proc))),
        (FBR, y_fbr, np.arange(len(y_fbr)), ((ORIG, X_fbr), (PREP, fbr_proc))),
    ):
        for vname, texts in variants:
            for lab, cname in ((0, "verdadeira"), (1, "falsa")):
                pick = [texts[i] for i, yy in zip(sel, labels) if yy == lab]
                tok_rows.append({"corpus": corpus, "texto": vname, "classe": cname,
                                 **truncation_stats(extractor.tokenizer, pick, ctx.max_seq_len)})
    tok_tab = pd.DataFrame(tok_rows)
    save_table(tok_tab, "39_original_text_tokens")
    print(f"\n=== Comprimento em tokens (limite de {ctx.max_seq_len}) ===\n" + tok_tab.round(3).to_string(index=False))

    # Treinamento: a mesma função e os mesmos limites do BERTimbau ajustado.
    import gc

    import torch
    from _training import make_predict_bert_ft
    from fakerecogna2.models import train_bertimbau_finetune

    man.note_rng("antes_bert_ft_texto_original")
    clf_b, probs = train_bertimbau_finetune(
        extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
        num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
        max_seq_len=ctx.max_seq_len, device=ctx.device, seed=tseed,
        result_key="BERTimbau FT [texto original]",
    )
    p_te = probs[:, 1].numpy()
    yp_te = probs.argmax(1).numpy()
    ctx.tokenizer = extractor.tokenizer
    ctx.bert_clf = clf_b
    pr_fbr = make_predict_bert_ft(ctx, batch_size=32)(X_fbr)
    p_fbr, yp_fbr = pr_fbr[:, 1], pr_fbr.argmax(1)

    rows = []
    for ev, yt, yp, pf in ((MAIN, y_te, yp_te, p_te), (FBR, y_fbr, yp_fbr, p_fbr)):
        rows.append({"modelo": "BERTimbau FT", "texto": ORIG, "avaliacao": ev,
                     **lc.performance_row(yt, yp), **lc.calibration_row(yt, pf)})
    out = pd.DataFrame(rows)
    out["queda_pontos"] = [np.nan, 100.0 * (out["F1_macro"][0] - out["F1_macro"][1])]
    save_table(out, "39_original_text")

    pred_dir = run_pred_dir()
    pd.DataFrame({"pos_full": idx_te, "y_true": y_te, "pred_bert_ft": yp_te,
                  "prob_fake_bert_ft": p_te}).to_csv(pred_dir / "preds_original_text_main_test.csv", index=False)
    pd.DataFrame({"par": pair, "y_true": y_fbr, "pred_bert_ft": yp_fbr,
                  "prob_fake_bert_ft": p_fbr}).to_csv(pred_dir / "preds_original_text_fakebr.csv", index=False)
    man.note("epocas_rodadas", {"bert_ft_texto_original": getattr(clf_b, "epochs_run", None)})
    man.note("limite_de_epocas", int(args.bert_epochs))
    man.note("f1_macro", {r["avaliacao"]: round(float(r["F1_macro"]), 6) for _, r in out.iterrows()})

    ctx.bert_clf = None
    del clf_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("\n=== BERTimbau ajustado com o texto original ===\n" + out.round(4).to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
