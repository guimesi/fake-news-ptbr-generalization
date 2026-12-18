"""Etapa 36 — Conferências das limitações declaradas no texto (CPU).

Cada parte responde a uma limitação das Seções 4.9 e 6.3 com uma medida
calculada das predições gravadas pelas execuções por semente ou com um ajuste
de regressão logística. Nenhuma parte treina rede nem usa GPU.

Partes (escolha com --only; sem a opção, rodam todas, nesta ordem):

  inverse_logreg     regressão logística treinada no Fake.Br Corpus (mesma
                     divisão 70/10/20 do script 17) e avaliada no teste do
                     próprio corpus e no teste principal do FakeRecogna 2.0
  fakebr_indomain    sentido inverso: calibração em distribuição no Fake.Br
                     Corpus e F1 conforme a parte em que ficou o par de cada
                     notícia de teste
  shared_source      teste principal sem as notícias que dividem o endereço de
                     origem (a mesma checagem) com o treinamento ou a validação
  year_probe         sonda do ano de publicação como categoria
  window_resampling  janela temporal com sorteios repetidos das amostras, só
                     na regressão logística
  inverse_epochs     sentido inverso com outro limite de épocas: compara
                     --run-root com --epochs-run-root (script 17 rodado com
                     --epochs-deep 30 --epochs-bert 10)

Saídas em outputs/metrics/<run-root>/complementos/: tabelas `36_*.csv`,
`predictions/preds_inverse_logreg_*.csv` e um manifesto por parte.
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
    prepare_through_preprocessing,
    run_pred_dir,
)

PARTS = ("inverse_logreg", "fakebr_indomain", "shared_source", "year_probe",
         "window_resampling", "inverse_epochs")
ALL_TEST = "todas as notícias do teste"
PAIR_IN = "par no treinamento"
PAIR_OUT = "par fora do treinamento"
NO_SHARED = "sem endereço em comum com treinamento e validação"
LIMITS_OLD = "limites originais"
LIMITS_NEW = "limites do teste principal"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024, 123, 999],
                   help="execuções por semente cujas predições são lidas")
    p.add_argument("--run-root", default=RUN_ROOT_DEFAULT,
                   help="pasta-raiz das execuções por semente")
    p.add_argument("--epochs-run-root", default="cinco_execucoes_epocas",
                   help="pasta-raiz do sentido inverso rodado com outro limite de épocas")
    p.add_argument("--out-subdir", default="complementos")
    p.add_argument("--draws", type=int, default=50,
                   help="número de sorteios da janela temporal (sementes 0 a N-1, mais a 42)")
    args = p.parse_args()

    import numpy as np
    import pandas as pd

    from fakerecogna2.config import TABLES_DIR
    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation import limitation_checks as lc
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir
    from fakerecogna2.utils.runs import sha256_texts

    # Tudo o que este script grava vai para a subpasta de complementos.
    set_run_subdir(f"{args.run_root}/{args.out_subdir}")
    ctx = prepare_through_preprocessing(do_fakebr=True)
    log = get_logger()

    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    y_main = df["label_enc"].to_numpy().astype(int)
    y_te = y_main[idx_te]
    proc = df["text_proc"].astype(str).tolist()
    X_te = [proc[i] for i in idx_te]
    seed_dirs = {s: TABLES_DIR / args.run_root / f"seed_{s}" for s in args.seeds}
    IN, OOD = lc.INVERSE_EVALS["fakebr_teste"], lc.INVERSE_EVALS["teste_principal"]

    def manifest(part: str) -> RunManifest:
        man = RunManifest(ctx, "36_limitation_checks", args, part=part, active=True)
        man.check_partition(df, idx_tr, idx_vl, idx_te)
        return man

    _fbr: dict = {}

    def fakebr() -> dict:
        if not _fbr:
            dfb = ctx.extras.get("df_fakebr")
            if dfb is None:
                raise SystemExit("Fake.Br Corpus não carregado; ajuste data.fakebr_local_path no config.")
            texts, y, pair = lc.fakebr_prepare(dfb)
            tr, vl, te = lc.fakebr_split_positions(y, split_seed=ctx.seed)
            _fbr.update(texts=texts, y=y, pair=pair, tr=tr, vl=vl, te=te,
                        X_te=[texts[i] for i in te], y_te=y[te])
        return _fbr

    def check_same_split(run: dict, seed: int) -> dict:
        """A divisão refeita aqui é a que o script 17 usou naquela execução?"""
        f = fakebr()
        sha = (run.get("textos_sha256", {}).get("fakebr_test") or {}).get("sha256")
        res = {
            "rotulos_do_teste_iguais": bool(np.array_equal(
                run["fakebr_teste"]["y_true"].to_numpy().astype(int), f["y_te"])),
            "textos_do_teste_iguais": (sha == sha256_texts(f["X_te"])) if sha else None,
            "teste_principal_igual": bool(
                np.array_equal(run["teste_principal"]["pos_full"].to_numpy(), idx_te)
                and np.array_equal(run["teste_principal"]["y_true"].to_numpy().astype(int), y_te)),
        }
        if not (res["rotulos_do_teste_iguais"] and res["teste_principal_igual"]) \
                or res["textos_do_teste_iguais"] is False:
            raise SystemExit(f"semente {seed}: a divisão do Fake.Br Corpus não confere com a do script 17: {res}")
        return res

    def logreg_run() -> dict | None:
        """Predições da regressão logística no sentido inverso, se a parte já rodou."""
        d = run_pred_dir()
        f_in, f_out = d / "preds_inverse_logreg_fakebr_indomain.csv", d / "preds_inverse_logreg_main_test.csv"
        if not (f_in.exists() and f_out.exists()):
            return None
        return {"fakebr_teste": pd.read_csv(f_in), "teste_principal": pd.read_csv(f_out)}

    # -- regressão logística no sentido inverso -----------------------------------
    if "inverse_logreg" in args.only:
        man = manifest("inverse_logreg")
        f = fakebr()
        for name, idx in (("fakebr_train", f["tr"]), ("fakebr_val", f["vl"]), ("fakebr_test", f["te"])):
            man.hash_texts(name, [f["texts"][i] for i in idx])
        man.hash_texts("abstrativa_teste", X_te)
        conf = {}
        for s, d in seed_dirs.items():
            run = lc.load_inverse_run(d)
            if run is not None:
                conf[str(s)] = check_same_split(run, s)
        man.note("mesma_divisao_do_script_17", conf)
        res = lc.logreg_inverse(f["texts"], f["y"], f["tr"], f["te"], X_te, seed=ctx.seed)
        rows = []
        for label, yt, pr in ((IN, f["y_te"], res["prob_fake_fakebr_teste"]),
                              (OOD, y_te, res["prob_fake_teste_principal"])):
            rows.append({"classificador": "tfidf_logreg", "avaliacao": label,
                         **lc.performance_row(yt, lc.pred_from_prob(pr)),
                         **lc.calibration_row(yt, pr)})
        tab = pd.DataFrame(rows)
        tab["queda_pontos"] = [np.nan, 100.0 * (tab["F1_macro"][0] - tab["F1_macro"][1])]
        save_table(tab, "36_inverse_logreg")
        pred_dir = run_pred_dir()
        pd.DataFrame({
            "par": f["pair"][f["te"]], "y_true": f["y_te"],
            "pred_tfidf_logreg": lc.pred_from_prob(res["prob_fake_fakebr_teste"]),
            "prob_fake_tfidf_logreg": res["prob_fake_fakebr_teste"],
        }).to_csv(pred_dir / "preds_inverse_logreg_fakebr_indomain.csv", index=False)
        pd.DataFrame({
            "pos_full": idx_te, "y_true": y_te,
            "pred_tfidf_logreg": lc.pred_from_prob(res["prob_fake_teste_principal"]),
            "prob_fake_tfidf_logreg": res["prob_fake_teste_principal"],
        }).to_csv(pred_dir / "preds_inverse_logreg_main_test.csv", index=False)
        man.note("treinamento", {"n_treino": res["n_treino"], "n_termos": res["n_termos"],
                                 "n_execucoes_conferidas": len(conf)})
        print("\n=== Regressão logística, sentido inverso ===\n" + tab.round(4).to_string(index=False))
        man.finish(0)

    # -- Fake.Br Corpus em distribuição: calibração e pares -----------------------
    if "fakebr_indomain" in args.only:
        man = manifest("fakebr_indomain")
        f = fakebr()
        expo = lc.pair_exposure(f["pair"], f["y"], f["tr"], f["vl"], f["te"])
        in_train = (expo["par_em"] == "treinamento").to_numpy()
        groups = {ALL_TEST: np.ones(len(expo), dtype=bool), PAIR_IN: in_train, PAIR_OUT: ~in_train}
        counts = (expo.groupby(["par_em", "y_true"]).size().unstack(fill_value=0)
                  .rename(columns={0: "N_verdadeiras", 1: "N_falsas"}).reset_index())
        counts["N"] = counts.drop(columns="par_em").sum(axis=1)
        save_table(counts, "36_fakebr_pairs_counts")
        rows_cal, rows_pair, conf = [], [], {}
        runs: list[tuple[int, dict, tuple[str, ...]]] = []
        for s, d in seed_dirs.items():
            run = lc.load_inverse_run(d)
            if run is None:
                log.warning(f"[36] semente {s}: sentido inverso ainda não rodou; fica de fora.")
                continue
            conf[str(s)] = check_same_split(run, s)
            runs.append((s, run, lc.INVERSE_CLASSIFIERS))
        lr = logreg_run()
        if lr is not None:
            runs.append((ctx.seed, lr, ("tfidf_logreg",)))
        else:
            log.warning("[36] regressão logística do sentido inverso ainda não rodou (parte inverse_logreg).")
        for s, run, clfs in runs:
            rows_cal += lc.inverse_rows(run, s, classifiers=clfs)
            for clf in clfs:
                yp = run["fakebr_teste"][f"pred_{clf}"].to_numpy().astype(int)
                rows_pair += [{"semente": int(s), "classificador": clf, **r}
                              for r in lc.rows_by_group(f["y_te"], yp, groups)]
        man.note("mesma_divisao_do_script_17", conf)
        if not rows_cal:
            log.error("[36] nenhuma execução do sentido inverso encontrada.")
            return man.finish(1)
        cal, pairs = pd.DataFrame(rows_cal), pd.DataFrame(rows_pair)
        measures = ["F1_macro", "ECE", "Brier", "confianca_media", "confianca_media_nos_erros"]
        save_table(cal, "36_fakebr_calibration_by_seed")
        cal_s = lc.summarize_by(cal, ["classificador", "avaliacao"], measures)
        save_table(cal_s, "36_fakebr_calibration")
        save_table(pd.concat([lc.paired_difference(cal, ["classificador"], "avaliacao", OOD, IN, m)
                              for m in ("ECE", "confianca_media_nos_erros")], ignore_index=True),
                   "36_fakebr_calibration_differences")
        save_table(pairs, "36_fakebr_pairs_by_seed")
        pairs_s = lc.summarize_by(pairs, ["classificador", "grupo"], ["N", "F1_macro", "acuracia"])
        save_table(pairs_s, "36_fakebr_pairs")
        save_table(lc.paired_difference(pairs, ["classificador"], "grupo", PAIR_IN, PAIR_OUT, "F1_macro"),
                   "36_fakebr_pairs_differences")
        print("\n=== Calibração no sentido inverso ===\n" + cal_s.round(4).to_string(index=False))
        print("\n=== Pares do Fake.Br Corpus ===\n" + counts.to_string(index=False)
              + "\n" + pairs_s.round(4).to_string(index=False))
        man.finish(0)

    # -- mesma checagem no treinamento e no teste ---------------------------------
    if "shared_source" in args.only:
        man = manifest("shared_source")
        if "url" not in df.columns:
            log.error("[36] o corpus principal não tem a coluna do endereço de origem.")
            return man.finish(1)
        flags = lc.shared_source_flags(df["url"].tolist(), idx_tr, idx_vl, idx_te)
        flags["y_true"] = y_te
        shared = flags["checagem_em_comum"].to_numpy()
        counts = pd.DataFrame([{
            "classe": name, "N_teste": int((y_te == lab).sum()),
            "com_endereco": int((flags["tem_endereco"].to_numpy() & (y_te == lab)).sum()),
            "com_endereco_em_comum_com_o_treinamento": int(((flags["n_no_treinamento"] > 0).to_numpy() & (y_te == lab)).sum()),
            "com_endereco_em_comum_so_com_a_validacao": int((((flags["n_no_treinamento"] == 0) & (flags["n_na_validacao"] > 0)).to_numpy() & (y_te == lab)).sum()),
            "com_endereco_em_comum": int((shared & (y_te == lab)).sum()),
        } for lab, name in ((0, "verdadeira"), (1, "falsa"))])
        save_table(counts, "36_shared_source_counts")
        save_table(flags, "36_shared_source_flags")
        groups = {ALL_TEST: np.ones(len(y_te), dtype=bool), NO_SHARED: ~shared}
        fake_groups = {"falsas com endereço em comum": shared & (y_te == 1),
                       "falsas sem endereço em comum": ~shared & (y_te == 1)}
        rows, rows_rec = [], []
        for s, d in seed_dirs.items():
            yt, preds = lc.load_iid_predictions(d / "predictions", idx_te)
            if not preds:
                log.warning(f"[36] semente {s}: sem predições em distribuição; fica de fora.")
                continue
            if not np.array_equal(yt, y_te):
                raise SystemExit(f"semente {s}: rótulos do teste diferentes dos da partição")
            for clf, yp in preds.items():
                rows += [{"semente": int(s), "classificador": clf, **r}
                         for r in lc.rows_by_group(y_te, yp, groups)]
                for gname, mask in fake_groups.items():
                    if mask.sum():
                        rows_rec.append({"semente": int(s), "classificador": clf, "grupo": gname,
                                         "N": int(mask.sum()), "revocacao_falsa": float((yp[mask] == 1).mean())})
        if not rows:
            log.error("[36] nenhuma execução com predições em distribuição encontrada.")
            return man.finish(1)
        by_seed, rec = pd.DataFrame(rows), pd.DataFrame(rows_rec)
        save_table(by_seed, "36_shared_source_by_seed")
        summ = lc.summarize_by(by_seed, ["classificador", "grupo"], ["N", "F1_macro", "acuracia", "revocacao_falsa"])
        save_table(summ, "36_shared_source")
        save_table(lc.paired_difference(by_seed, ["classificador"], "grupo", ALL_TEST, NO_SHARED, "F1_macro"),
                   "36_shared_source_differences")
        if len(rec):
            save_table(rec, "36_shared_source_recall_by_seed")
            save_table(lc.summarize_by(rec, ["classificador", "grupo"], ["N", "revocacao_falsa"]),
                       "36_shared_source_recall")
        man.note("contagens", counts.to_dict(orient="records"))
        print("\n=== Mesma checagem no treinamento e no teste ===\n" + counts.to_string(index=False)
              + "\n" + summ.round(4).to_string(index=False))
        man.finish(0)

    # -- sonda do ano ---------------------------------------------------------------
    if "year_probe" in args.only:
        man = manifest("year_probe")
        if "date_parsed" not in df.columns:
            log.error("[36] o corpus principal não tem a coluna da data lida.")
            return man.finish(1)
        years = pd.to_datetime(df["date_parsed"], errors="coerce").dt.year
        tab = lc.year_probe(years, y_main, idx_tr, idx_te, seed=ctx.seed)
        save_table(tab, "36_year_probe")
        print("\n=== Sonda do ano de publicação ===\n" + tab.round(4).to_string(index=False))
        man.finish(0)

    # -- janela temporal: sorteios repetidos ----------------------------------------
    if "window_resampling" in args.only:
        man = manifest("window_resampling")
        draws = list(range(args.draws))
        if ctx.seed not in draws:
            draws.append(ctx.seed)
        per = lc.window_resampling_logreg(df, draws=draws)
        save_table(per, "36_window_resampling_draws")
        summ = lc.window_resampling_summary(per)
        save_table(summ, "36_window_resampling")
        ref_path = seed_dirs.get(ctx.seed, TABLES_DIR / args.run_root / f"seed_{ctx.seed}") / "26_temporal_window.csv"
        conf = {"arquivo_do_script_23": ref_path.exists()}
        if ref_path.exists():
            ref = pd.read_csv(ref_path)
            ref = ref[ref["modelo"] == "TFIDF+LogReg"].set_index("condicao")["F1"]
            mine = per[per["sorteio"] == ctx.seed].set_index("condicao")["F1"]
            dif = {c: float(abs(mine[c] - ref[c])) for c in mine.index if c in ref.index}
            conf.update(maior_diferenca=max(dif.values()) if dif else None,
                        igual_ao_script_23=bool(dif) and max(dif.values()) < 1e-4)
        man.note("conferencia_sorteio_42", conf)
        print("\n=== Janela temporal, sorteios repetidos ===\n" + summ.round(4).to_string(index=False))
        print(f"conferência com o script 23 (sorteio {ctx.seed}): {conf}")
        man.finish(0)

    # -- sentido inverso com outro limite de épocas --------------------------------
    if "inverse_epochs" in args.only:
        man = manifest("inverse_epochs")
        rows, found = [], {LIMITS_OLD: 0, LIMITS_NEW: 0}
        for label, root in ((LIMITS_OLD, args.run_root), (LIMITS_NEW, args.epochs_run_root)):
            for s in args.seeds:
                run = lc.load_inverse_run(TABLES_DIR / root / f"seed_{s}")
                if run is None:
                    continue
                found[label] += 1
                extra = {**lc.epochs_flat(run["epocas"]),
                         "limite_redes": run["argumentos"].get("epochs_deep"),
                         "limite_bert_ft": run["argumentos"].get("epochs_bert"),
                         "codigo_sha256": (run.get("codigo_sha256") or "")[:12]}
                rows += [{"limites": label, **r, **extra} for r in lc.inverse_rows(run, s)]
        man.note("execucoes_encontradas", found)
        if found[LIMITS_NEW] == 0:
            log.warning(f"[36] nenhuma execução em {args.epochs_run_root}; rode o script 17 com "
                        "--epochs-deep 30 --epochs-bert 10 --run-root " + args.epochs_run_root)
            man.finish(0)
        else:
            tab = pd.DataFrame(rows)
            save_table(tab, "36_inverse_epochs_by_seed")
            summ = lc.summarize_by(tab, ["limites", "classificador", "avaliacao"],
                                   ["F1_macro", "ECE", "epocas_cnn", "epocas_lstm", "epocas_bert_ft"])
            save_table(summ, "36_inverse_epochs")
            diffs = [lc.paired_difference(tab, ["classificador", "avaliacao"], "limites", LIMITS_NEW, LIMITS_OLD, m)
                     for m in ("F1_macro", "ECE")]
            diffs.append(lc.paired_difference(tab, ["limites", "classificador"], "avaliacao", IN, OOD, "F1_macro"))
            save_table(pd.concat(diffs, ignore_index=True), "36_inverse_epochs_differences")
            print("\n=== Sentido inverso com outro limite de épocas ===\n" + summ.round(4).to_string(index=False))
            man.finish(0)

    return 0


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
