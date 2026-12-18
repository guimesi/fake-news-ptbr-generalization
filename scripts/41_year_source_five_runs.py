"""Etapa 41 — Desempenho por ano de publicação e por fonte nas cinco execuções (CPU).

Refaz as tabelas de erros por ano e por fonte do teste principal com as
predições gravadas de cada execução por semente (`preds_iid_*.csv` e
`preds_bert_ft_clean_iid.csv`, em
outputs/metrics/<run-root>/seed_S/predictions/), no lugar da execução única
de que elas vinham. Nada é treinado, e a pasta das execuções só é lida.

As definições são as da análise anterior: entra o ano ou a fonte com pelo
menos --min-n notícias no teste, e o F1 macro é calculado sobre as classes
que aparecem no grupo. Os anos de --merge-years formam um grupo só.

Saídas em outputs/metrics/<out-root>/:

  41_by_year_by_seed.csv     uma linha por execução, classificador e ano
  41_by_year.csv             média, desvio-padrão, mínimo e máximo entre as execuções
  41_by_source_by_seed.csv   o mesmo, por fonte
  41_by_source.csv
  41_coverage.csv            notícias do teste com data lida e com fonte, dentro e fora dos grupos
  41_single_years.csv        os anos de --merge-years um a um (média entre as execuções)
  41_test_news.csv           ano, fonte e grupos de cada notícia do teste (uma linha por notícia)
  manifest_41_year_source_five_runs.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import RUN_ROOT_DEFAULT, RunManifest, prepare_through_preprocessing


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024, 123, 999],
                   help="execuções por semente cujas predições são lidas")
    p.add_argument("--run-root", default=RUN_ROOT_DEFAULT,
                   help="pasta-raiz das execuções por semente (só leitura)")
    p.add_argument("--out-root", default="cinco_execucoes_ano_fonte",
                   help="pasta de saída, em outputs/metrics/")
    p.add_argument("--min-n", type=int, default=10,
                   help="mínimo de notícias no teste para o ano ou a fonte entrar")
    p.add_argument("--merge-years", type=int, nargs=2, default=[2014, 2018], metavar=("DE", "ATE"),
                   help="anos reunidos num grupo só")
    p.add_argument("--no-merge", action="store_true", help="não reúne anos")
    p.add_argument("--classifiers", nargs="+", default=None,
                   help="classificadores (nomes das colunas pred_*); sem a opção, todos os encontrados")
    args = p.parse_args()

    import numpy as np
    import pandas as pd

    from fakerecogna2.config import TABLES_DIR
    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation import limitation_checks as lc
    from fakerecogna2.evaluation import year_source as ys
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir

    if Path(args.out_root).parts[0] == Path(args.run_root).parts[0]:
        raise SystemExit("--out-root não pode ficar dentro da pasta das execuções, que só é lida")
    set_run_subdir(args.out_root)
    # A partição oficial é feita depois do pré-processamento, que retira notícias do corpus:
    # só com a etapa de dados as posições não são as das predições gravadas.
    ctx = prepare_through_preprocessing()
    log = get_logger()

    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)
    man = RunManifest(ctx, "41_year_source_five_runs", args, active=True)
    man.check_partition(df, idx_tr, idx_vl, idx_te)
    for col in ("date_parsed", "source"):
        if col not in df.columns:
            log.error(f"[41] o corpus principal não tem a coluna {col}.")
            return man.finish(1)
    y_te = df["label_enc"].to_numpy().astype(int)[idx_te]
    years = pd.to_datetime(df["date_parsed"], errors="coerce").dt.year.to_numpy(dtype=float)[idx_te]
    sources = df["source"].to_numpy(dtype=object)[idx_te]

    merge = None if args.no_merge else tuple(args.merge_years)
    g_year = ys.year_groups(years, min_n=args.min_n, merge=merge)
    g_single = ys.year_groups(years, min_n=args.min_n, merge=None)
    g_source = ys.source_groups(sources, min_n=args.min_n)
    coverage = pd.DataFrame([
        ys.coverage_row("ano de publicação", y_te, ~np.isnan(years), g_year),
        ys.coverage_row("fonte", y_te, ys.has_source(sources), g_source),
    ])
    save_table(coverage, "41_coverage")

    def group_of(groups) -> np.ndarray:
        lab = np.full(len(y_te), "", dtype=object)
        for name, mask in groups.items():
            lab[np.asarray(mask, dtype=bool)] = name
        return lab

    save_table(pd.DataFrame({
        "pos_full": idx_te,
        "y_true": y_te,
        "ano": pd.Series(years).astype("Int64"),
        "fonte": np.where(ys.has_source(sources), pd.Series(sources).astype(str), ""),
        "grupo_ano": group_of(g_year),
        "grupo_fonte": group_of(g_source),
    }), "41_test_news")

    preds_by_seed, missing = {}, []
    for s in args.seeds:
        yt, preds = lc.load_iid_predictions(TABLES_DIR / args.run_root / f"seed_{s}" / "predictions", idx_te)
        if not preds:
            missing.append(int(s))
            continue
        if not np.array_equal(yt, y_te):
            raise SystemExit(f"semente {s}: rótulos do teste diferentes dos da partição")
        preds_by_seed[int(s)] = preds
    if missing or not preds_by_seed:
        log.error(f"[41] execuções sem predições em distribuição: {missing}")
        return man.finish(1)
    names = [sorted(p_) for p_ in preds_by_seed.values()]
    if any(n != names[0] for n in names):
        raise SystemExit("as execuções não trazem os mesmos classificadores")
    if args.classifiers:
        absent = [c for c in args.classifiers if c not in names[0]]
        if absent:
            raise SystemExit(f"classificadores não encontrados nas predições: {absent}")

    year_seed = ys.by_seed_table(y_te, preds_by_seed, g_year, args.classifiers)
    source_seed = ys.by_seed_table(y_te, preds_by_seed, g_source, args.classifiers)
    year_sum, source_sum = ys.summary_table(year_seed), ys.summary_table(source_seed)
    single = ys.summary_table(ys.by_seed_table(y_te, preds_by_seed, g_single, args.classifiers))
    if merge is not None:
        in_merge = single["grupo"].astype(int).between(merge[0], merge[1])
        single = single[in_merge]
    save_table(year_seed, "41_by_year_by_seed")
    save_table(year_sum, "41_by_year")
    save_table(source_seed, "41_by_source_by_seed")
    save_table(source_sum, "41_by_source")
    save_table(single, "41_single_years")

    man.note("execucoes", sorted(preds_by_seed))
    man.note("classificadores", sorted(year_seed["classificador"].unique()))
    man.note("grupos_de_ano", list(g_year))
    man.note("fontes", list(g_source))
    man.note("cobertura", coverage.to_dict(orient="records"))
    cols = ["grupo", "N", "N_verdadeiras", "N_falsas", "erros_media", "erros_dp",
            "acuracia_media", "acuracia_dp", "F1_macro_media", "F1_macro_dp"]
    for clf in ("ens3",):
        if clf in set(year_sum["classificador"]):
            print(f"\n=== {clf}, por ano ===\n"
                  + year_sum[year_sum["classificador"] == clf][cols].round(4).to_string(index=False))
            print(f"\n=== {clf}, por fonte ===\n"
                  + source_sum[source_sum["classificador"] == clf][cols].round(4).to_string(index=False))
    print("\n=== Cobertura ===\n" + coverage.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
