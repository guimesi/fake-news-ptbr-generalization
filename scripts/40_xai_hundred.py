"""Etapa 40 — Explicabilidade com cem notícias: lista fixa e agregação (CPU).

A triangulação da explicabilidade (script 21) foi feita com doze notícias, três
por grupo da matriz de confusão. Este script prepara a mesma comparação com
cem notícias, 25 por grupo, e depois junta as cinco execuções por semente.
Nenhum dos modos treina rede nem usa GPU.

Modos:

  --make-targets   Monta a lista das cem notícias e a grava em
                   `configs/xai_targets_100.csv`. Os grupos vêm das predições
                   do BERTimbau ajustado da semente 42 (cópia congelada das
                   cinco execuções); o sorteio usa um gerador próprio com
                   semente 42; as doze notícias da tabela congelada ficam na
                   lista, nos seus grupos. O comando dá sempre o mesmo arquivo:
                   se a lista já existe e é igual, nada é gravado; se é
                   diferente, o comando para (use --force para trocar).

  --aggregate      Lê `outputs/metrics/<run-root>/seed_<S>/` (tabelas e
                   manifestos do script 21 rodado com a lista) e grava em
                   `outputs/metrics/<run-root>/agregado/`:
                     40_xai_news_counts.csv                 notícias por grupo e recorte
                     40_xai_jaccard_summary.csv             par de métodos × grupo: média e dp
                                                            entre execuções, IC 95% (bootstrap)
                     40_xai_jaccard_group_differences.csv   diferença entre grupos, com IC
                     40_xai_jaccard_per_news.csv            média entre execuções, por notícia
                     40_xai_group_stability.csv             notícias em que a execução repete a
                                                            predição do classificador de referência
                     40_xai_deletion_summary.csv            teste de retirada (se foi rodado)
                     40_xai_deletion_group_differences.csv
                     40_xai_deletion_per_news.csv
                     40_xai_checks.csv                      conferências (entre elas: nas doze
                                                            notícias já explicadas, os valores
                                                            repetem os das cinco execuções)

  --chance-reference   Compara a concordância entre os métodos com a de duas
                   listas sorteadas. Lê as listas de palavras de cada execução
                   (`seed_<S>/24_xai_triangulation_top_tokens.csv`), conta as
                   palavras em comum de cada par de métodos e calcula quantas
                   seriam esperadas se as duas listas fossem sorteadas entre as
                   palavras diferentes da notícia (distribuição
                   hipergeométrica). Grava em
                   `outputs/metrics/<run-root>/referencia_sorteio/`:
                     40_xai_chance_summary.csv             medida × par × grupo: média e dp
                                                           entre execuções, IC 95% (bootstrap)
                     40_xai_chance_group_differences.csv   diferença entre grupos, com IC
                     40_xai_chance_per_news.csv            por notícia e par
                     40_xai_chance_checks.csv              conferências (entre elas: o Jaccard
                                                           recalculado das listas repete o gravado)
                   Não regrava nenhuma tabela de `agregado/`.

Convenção dos grupos (a do script 21): a classe tabulada como positiva é a
verdadeira. TP = verdadeira classificada como verdadeira; TN = falsa
classificada como falsa; FP = falsa classificada como verdadeira; FN =
verdadeira classificada como falsa.

Recorte principal: notícias com mais de K = 20 palavras diferentes. Com 20 ou
menos, as vinte palavras de todo método são o texto inteiro.

Uso:
    python scripts/40_xai_hundred.py --make-targets
    # depois, em GPU, uma vez por semente S (42, 7, 2024, 123, 999):
    python scripts/21_xai_triangulation.py --train-seed S --run-root cinco_execucoes_grupo3 \
        --targets-from configs/xai_targets_100.csv \
        --checkpoint outputs/models/cinco_execucoes/bertimbau_ft_clean_seedS.pt --deletion-test
    python scripts/40_xai_hundred.py --aggregate
    python scripts/40_xai_hundred.py --chance-reference

O código de saída dos modos --aggregate e --chance-reference é 1 se alguma
conferência falhar (0 com `--allow-incomplete`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUN_ROOT_DEFAULT = "cinco_execucoes_grupo3"
PROTECTED_RUN_ROOTS = ("cinco_execucoes",)
TARGETS_DEFAULT = ROOT / "configs" / "xai_targets_100.csv"
PREVIOUS_RUN = ROOT / "outputs" / "freeze" / "cinco_execucoes_2026-12"
REFERENCE_PREDS = PREVIOUS_RUN / "seed_42" / "predictions" / "preds_bert_ft_clean_iid.csv"
KEEP_DEFAULT = (ROOT / "outputs" / "freeze" / "banca_2026-09"
                / "24_xai_triangulation_per_example.csv")
XAI_NAME = "24_xai_triangulation"
AGGREGATE_SUBDIR = "agregado"
CHANCE_SUBDIR = "referencia_sorteio"
DELETION_NAME = "24_xai_deletion"
MANIFEST_NAME = "manifest_21_xai_triangulation.json"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def make_targets(args) -> int:
    import numpy as np
    import pandas as pd

    from _pipeline import prepare_through_preprocessing

    from fakerecogna2.explainability import targets as tg
    from fakerecogna2.utils import get_logger, set_run_subdir
    from fakerecogna2.utils.runs import sha256_file, sha256_texts

    # Nada de nome fixo é gravado: se alguma etapa do carregamento salvar algo,
    # vai para a subpasta própria.
    set_run_subdir(f"{args.run_root}/xai_lista")
    ctx = prepare_through_preprocessing()
    log = get_logger()

    texts = [str(t) for t in ctx.X_test_text]
    y_test = np.asarray(ctx.y_test).astype(int)
    preds_path = Path(args.reference_preds)
    preds = pd.read_csv(preds_path)
    if len(preds) != len(y_test):
        raise SystemExit(f"{_rel(preds_path)} tem {len(preds)} linhas; o teste tem {len(y_test)}.")
    if not np.array_equal(preds["test_pos"].to_numpy(), np.arange(len(y_test))):
        raise SystemExit("as predições de referência não estão na ordem do conjunto de teste.")
    if not np.array_equal(preds["y_true"].to_numpy().astype(int), y_test):
        raise SystemExit("os rótulos das predições de referência não são os do conjunto de teste.")

    # Os textos carregados aqui são os que o classificador de referência leu?
    sha_now = sha256_texts(texts)
    sha_ref = None
    for name in ("manifest_20_bert_ft_clean_multiseed.json", MANIFEST_NAME):
        mpath = preds_path.parent.parent / name
        if mpath.exists():
            entry = json.loads(mpath.read_text(encoding="utf-8")).get("textos_sha256", {})
            sha_ref = (entry.get("abstrativa_teste") or {}).get("sha256")
            if sha_ref:
                break
    if sha_ref is None:
        log.warning("[40] manifesto da execução de referência não encontrado; "
                    "os textos do teste não foram conferidos.")
    elif sha_ref != sha_now:
        raise SystemExit("os textos do teste carregados agora diferem dos da execução de referência "
                         f"(SHA-256 {sha_now[:12]} contra {sha_ref[:12]}).")

    keep = tg.read_targets(args.keep_from) if args.keep_from else []
    df = tg.build_fixed_targets(
        preds["y_true"].to_numpy(), preds["y_pred"].to_numpy(),
        n_per_cell=args.n_per_cell, seed=args.seed, keep=keep, texts=texts,
    )

    tags = tg.cell_tags(preds["y_true"].to_numpy(), preds["y_pred"].to_numpy())
    nd_all = np.array([tg.count_words(t)[1] for t in texts])
    k = int(args.top_k)
    print("\n[40] Grupos pelas predições de referência "
          f"({_rel(preds_path)}, SHA-256 {sha256_file(preds_path)[:12]}):")
    rows = []
    for tag in tg.CELL_ORDER:
        in_cell = tags == tag
        sel = df[df["tag"] == tag]
        nd = sel["n_palavras_diferentes"]
        rows.append({
            "grupo": tag, "descricao": tg.CELL_DESCRIPTIONS[tag],
            "no_teste": int(in_cell.sum()),
            f"no_teste_mais_de_{k}": int((nd_all[in_cell] > k).sum()),
            "na_lista": int(len(sel)),
            "da_lista_anterior": int((sel["origem"] == "lista anterior").sum()),
            f"na_lista_mais_de_{k}": int((nd > k).sum()),
            f"na_lista_exatamente_{k}": int((nd == k).sum()),
            f"na_lista_menos_de_{k}": int((nd < k).sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    missing = sorted(set(keep) - set(zip(df["idx"].astype(int), df["tag"].astype(str))))
    print(f"[40] notícias da lista anterior presentes: {len(keep) - len(missing)} de {len(keep)}"
          + (f" (faltam {missing})" if missing else ""))
    if missing:
        raise SystemExit("a lista não contém todas as notícias da lista anterior.")

    out = Path(args.targets)
    new_bytes = tg.targets_csv_text(df).encode("utf-8")
    if out.exists():
        if out.read_bytes().replace(b"\r\n", b"\n") == new_bytes:
            print(f"[40] {_rel(out)} já existe e é idêntica à lista gerada agora "
                  f"({len(df)} notícias, SHA-256 {sha256_file(out)[:12]}). Nada foi gravado.")
            return 0
        if not args.force:
            print(f"[40] {_rel(out)} já existe e DIFERE da lista gerada agora. "
                  "Nada foi gravado (use --force para trocar).")
            return 1
    tg.write_targets(df, out)
    print(f"[40] lista gravada: {_rel(out)} ({len(df)} notícias, SHA-256 {sha256_file(out)[:12]})")
    return 0


def aggregate(args) -> int:
    import pandas as pd

    from fakerecogna2.config import BOOTSTRAP_ITERS, SEED, SEEDS_FIVE, TABLES_DIR
    from fakerecogna2.reports import xai_hundred as xh
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir
    from fakerecogna2.utils.runs import sha256_file

    if args.run_root in PROTECTED_RUN_ROOTS:
        raise SystemExit(f"--run-root {args.run_root} é o das cinco execuções congeladas; "
                         "este modo não grava ali.")
    log = get_logger()
    seeds = list(args.seeds) if args.seeds else list(SEEDS_FIVE)
    n_boot = int(args.n_boot) if args.n_boot else int(BOOTSTRAP_ITERS)
    k = int(args.top_k)
    set_run_subdir(f"{args.run_root}/{args.out_subdir or AGGREGATE_SUBDIR}")

    tpath = Path(args.targets)
    targets = pd.read_csv(tpath)
    if "n_palavras_diferentes" not in targets.columns:
        raise SystemExit(f"{_rel(tpath)} não tem a coluna n_palavras_diferentes.")
    want = list(zip(targets["idx"].astype(int), targets["tag"].astype(str)))
    distinct = dict(zip(targets["idx"].astype(int), targets["n_palavras_diferentes"].astype(int)))
    ref_correct = dict(zip(targets["idx"].astype(int),
                           (targets["y_true"] == targets["y_pred"]).astype(bool)))

    checks: list[dict] = []

    def check(name: str, scope, ok, detail: str = "") -> None:
        checks.append({"conferencia": name, "escopo": str(scope),
                       "ok": None if ok is None else bool(ok), "detalhe": detail})

    check("lista", "todas", True, f"{_rel(tpath)}; {len(want)} notícias; SHA-256 {sha256_file(tpath)}")
    check("parametros", "todas", True, f"K = {k}; bootstrap = {n_boot}; semente = {SEED}")

    examples: dict[int, pd.DataFrame] = {}
    deletions: dict[int, pd.DataFrame] = {}
    manifests: dict[int, dict] = {}
    for s in seeds:
        d = TABLES_DIR / args.run_root / f"seed_{s}"
        f_ex = d / f"{XAI_NAME}_per_example.csv"
        if not f_ex.exists():
            log.warning(f"[40] semente {s}: {f_ex.name} não encontrado; fica de fora.")
            continue
        ex = pd.read_csv(f_ex)
        examples[s] = ex
        got = list(zip(ex["idx"].astype(int), ex["tag"].astype(str)))
        check("mesmas_noticias_da_lista", s, got == want, f"{len(got)} notícias")
        f_prev = Path(args.previous_run) / f"seed_{s}" / f"{XAI_NAME}_per_example.csv"
        if args.previous_run and f_prev.exists():
            for label, res in xh.compare_with_previous(ex, pd.read_csv(f_prev)).items():
                check(f"noticias_anteriores_repetem_{label}", s, res["ok"], res["detalhe"])
        f_man = d / MANIFEST_NAME
        if f_man.exists():
            man = json.loads(f_man.read_text(encoding="utf-8"))
            manifests[s] = man
            check("manifesto_ok", s, man.get("estado") == "ok", f"estado = {man.get('estado')}")
            clf = (man.get("valores") or {}).get("classificador")
            check("classificador_da_semente", s, clf == f"bertimbau_ft_clean_seed{s}.pt", str(clf))
            check("mesmo_k", s, (man.get("argumentos") or {}).get("top_k") == k,
                  f"top_k = {(man.get('argumentos') or {}).get('top_k')}")
        else:
            check("manifesto_ok", s, False, "manifesto não encontrado")
        f_del = d / f"{DELETION_NAME}_per_example.csv"
        if f_del.exists():
            de = pd.read_csv(f_del)
            deletions[s] = de
            same = bool((de["n_palavras_diferentes"].astype(int)
                         == de["idx"].map(lambda i: distinct.get(int(i), -1))).all())
            check("palavras_diferentes_iguais_as_da_lista", s, same, f"{len(de)} linhas")
            de_news = de.drop_duplicates("idx")
            check("retirada_com_as_mesmas_noticias", s,
                  list(zip(de_news["idx"].astype(int), de_news["tag"].astype(str))) == want,
                  f"{len(de_news)} notícias")

    check("todas_as_execucoes", "todas", len(examples) == len(seeds),
          f"{len(examples)} de {len(seeds)} execuções")
    if manifests:
        hashes = {m.get("codigo_sha256") for m in manifests.values()}
        check("mesma_impressao_do_codigo", "todas", len(hashes) == 1,
              ", ".join(sorted(str(h)[:12] for h in hashes)))
        dirty = {s: m.get("codigo_alterado_sem_commit") for s, m in manifests.items()
                 if m.get("codigo_alterado_sem_commit")}
        check("codigo_sem_alteracao_fora_de_commit", "todas", not dirty,
              json.dumps(dirty, ensure_ascii=False) if dirty else "")
        shas = {(m.get("textos_sha256", {}).get("abstrativa_teste") or {}).get("sha256")
                for m in manifests.values()}
        check("mesmos_textos_de_teste", "todas", len(shas) == 1 and None not in shas,
              ", ".join(sorted(str(h)[:12] for h in shas)))
    if deletions:
        check("retirada_em_todas_as_execucoes", "todas", len(deletions) == len(examples),
              f"{len(deletions)} de {len(examples)} execuções")

    # Só entram as execuções com as notícias da lista.
    examples = {s: ex for s, ex in examples.items()
                if list(zip(ex["idx"].astype(int), ex["tag"].astype(str))) == want}
    deletions = {s: de for s, de in deletions.items() if s in examples}
    if not examples:
        save_table(pd.DataFrame(checks), "40_xai_checks")
        print(f"[40] nenhuma execução com as notícias da lista em {_rel(TABLES_DIR / args.run_root)}.")
        return 0 if args.allow_incomplete else 1

    counts = xh.news_counts(targets, top_k=k)
    save_table(counts, "40_xai_news_counts")
    print("\n[40] Notícias da lista por grupo:\n" + counts.to_string(index=False))

    long = xh.jaccard_long(examples, distinct, top_k=k)
    summ, diffs = xh.summarize_across_seeds(long, top_k=k, n_boot=n_boot, seed=SEED, key_name="par")
    save_table(summ, "40_xai_jaccard_summary")
    save_table(diffs, "40_xai_jaccard_group_differences")
    save_table(xh.per_news_table(long, key_name="par"), "40_xai_jaccard_per_news")
    save_table(xh.group_stability(examples, ref_correct), "40_xai_group_stability")
    show = summ[["recorte", "par", "grupo", "n_noticias", "n_execucoes",
                 "media", "dp", "ic95_lo", "ic95_hi"]]
    print("\n[40] Jaccard por par de métodos e grupo:\n" + show.round(4).to_string(index=False))

    if deletions:
        dsum, ddiff = xh.summarize_deletion_across_seeds(deletions, top_k=k, n_boot=n_boot, seed=SEED)
        save_table(dsum, "40_xai_deletion_summary")
        save_table(ddiff, "40_xai_deletion_group_differences")
        save_table(xh.per_news_table(xh.deletion_long(deletions, "diferenca"), key_name="method"),
                   "40_xai_deletion_per_news")
        show = dsum.loc[dsum["medida"].isin(["queda_apontadas", "queda_sorteadas_media", "diferenca"]),
                        ["medida", "recorte", "method", "grupo", "n_noticias", "n_execucoes",
                         "media", "dp", "ic95_lo", "ic95_hi"]]
        print("\n[40] Teste de retirada por método e grupo:\n" + show.round(4).to_string(index=False))
    else:
        log.info("[40] nenhuma tabela do teste de retirada encontrada (script 21 sem --deletion-test).")

    df_checks = pd.DataFrame(checks)
    save_table(df_checks, "40_xai_checks")
    failed = df_checks[df_checks["ok"].eq(False)]
    print(f"\n[40] conferências: {len(df_checks)}; falhas: {len(failed)}")
    if len(failed):
        print(failed.to_string(index=False))
    return 0 if (failed.empty or args.allow_incomplete) else 1


def chance_reference(args) -> int:
    """Concordância entre os métodos comparada com a de duas listas sorteadas (CPU)."""
    import pandas as pd

    from fakerecogna2.config import BOOTSTRAP_ITERS, SEED, SEEDS_FIVE, TABLES_DIR
    from fakerecogna2.explainability.deletion import ALL_GROUPS, long_news_label
    from fakerecogna2.reports import xai_hundred as xh
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir
    from fakerecogna2.utils.runs import sha256_file

    if args.run_root in PROTECTED_RUN_ROOTS:
        raise SystemExit(f"--run-root {args.run_root} é o das cinco execuções congeladas; "
                         "este modo não grava ali.")
    out_subdir = args.out_subdir or CHANCE_SUBDIR
    if out_subdir == AGGREGATE_SUBDIR:
        raise SystemExit(f"--out-subdir {AGGREGATE_SUBDIR} é a pasta da agregação; este modo grava em outra.")
    log = get_logger()
    seeds = list(args.seeds) if args.seeds else list(SEEDS_FIVE)
    n_boot = int(args.n_boot) if args.n_boot else int(BOOTSTRAP_ITERS)
    k = int(args.top_k)
    set_run_subdir(f"{args.run_root}/{out_subdir}")

    tpath = Path(args.targets)
    targets = pd.read_csv(tpath)
    if "n_palavras_diferentes" not in targets.columns:
        raise SystemExit(f"{_rel(tpath)} não tem a coluna n_palavras_diferentes.")
    want = list(zip(targets["idx"].astype(int), targets["tag"].astype(str)))
    distinct = dict(zip(targets["idx"].astype(int), targets["n_palavras_diferentes"].astype(int)))

    checks: list[dict] = []

    def check(name: str, scope, ok, detail: str = "") -> None:
        checks.append({"conferencia": name, "escopo": str(scope),
                       "ok": None if ok is None else bool(ok), "detalhe": detail})

    check("lista", "todas", True, f"{_rel(tpath)}; {len(want)} notícias; SHA-256 {sha256_file(tpath)}")
    check("parametros", "todas", True, f"K = {k}; bootstrap = {n_boot}; semente = {SEED}")

    tokens: dict[int, pd.DataFrame] = {}
    saved: dict[int, pd.DataFrame] = {}
    for s in seeds:
        d = TABLES_DIR / args.run_root / f"seed_{s}"
        f_tok = d / f"{XAI_NAME}_top_tokens.csv"
        if not f_tok.exists():
            log.warning(f"[40] semente {s}: {f_tok.name} não encontrado; fica de fora.")
            continue
        # As palavras são lidas como texto: "nan" e "null" são palavras, não valores ausentes.
        tok = pd.read_csv(f_tok, dtype={"token": str, "tag": str, "method": str}, keep_default_na=False)
        news = tok.drop_duplicates("idx")
        got = list(zip(news["idx"].astype(int), news["tag"].astype(str)))
        check("mesmas_noticias_da_lista", s, got == want, f"{len(got)} notícias")
        if got != want:
            continue
        tokens[s] = tok
        f_ex = d / f"{XAI_NAME}_per_example.csv"
        if f_ex.exists():
            saved[s] = pd.read_csv(f_ex)

    check("todas_as_execucoes", "todas", len(tokens) == len(seeds),
          f"{len(tokens)} de {len(seeds)} execuções")
    if not tokens:
        save_table(pd.DataFrame(checks), "40_xai_chance_checks")
        print(f"[40] nenhuma execução com as listas de palavras em {_rel(TABLES_DIR / args.run_root)}.")
        return 0 if args.allow_incomplete else 1

    overlap = xh.overlap_long(tokens, distinct, top_k=k)
    for s in tokens:
        part = overlap[overlap["seed"] == s]
        long_news = part[~part["poucas_palavras"]]
        sizes_ok = bool(((long_news["tamanho_a"] == k) & (long_news["tamanho_b"] == k)).all())
        check(f"listas_com_{k}_palavras", s, sizes_ok,
              f"{len(long_news)} pares de listas em notícias com mais de {k} palavras diferentes")
        outside = int(part["listas_fora_das_palavras"].sum())
        check("listas_dentro_das_palavras_da_noticia", s, outside == 0,
              f"{outside} de {len(part)} pares com mais palavras do que a notícia")
        if s in saved:
            ex = saved[s].set_index("idx")
            diffs = []
            for row in part.itertuples(index=False):
                col = f"{xh.JACCARD_PREFIX}{k}: {row.chave}"
                if col in ex.columns:
                    diffs.append(abs(float(ex.loc[row.idx, col]) - float(row.jaccard)))
            worst = max(diffs) if diffs else float("nan")
            # A tabela por notícia guarda o coeficiente com quatro casas.
            check("jaccard_recalculado_igual_ao_gravado", s, bool(diffs) and worst <= 6e-5,
                  f"{len(diffs)} valores; maior diferença {worst:.6f}")
        else:
            check("jaccard_recalculado_igual_ao_gravado", s, False, "tabela por notícia não encontrada")

    summ, diffs_g = xh.summarize_chance_across_seeds(overlap, top_k=k, n_boot=n_boot, seed=SEED)
    save_table(summ, "40_xai_chance_summary")
    save_table(diffs_g, "40_xai_chance_group_differences")
    save_table(xh.chance_per_news_table(overlap), "40_xai_chance_per_news")

    f_agg = TABLES_DIR / args.run_root / AGGREGATE_SUBDIR / "40_xai_jaccard_summary.csv"
    if f_agg.exists():
        agg = pd.read_csv(f_agg)
        mine = summ[summ["medida"] == "jaccard"]
        both = mine.merge(agg, on=["recorte", "par", "grupo"], suffixes=("", "_agregacao"))
        worst = float((both["media"] - both["media_agregacao"]).abs().max()) if len(both) else float("nan")
        check("media_do_jaccard_igual_a_da_agregacao", "todas",
              len(both) == len(mine) == len(agg) and worst <= 1e-4,
              f"{len(both)} de {len(agg)} linhas; maior diferença {worst:.6f}")

    main_cut = summ[(summ["recorte"] == long_news_label(k)) & (summ["grupo"] == ALL_GROUPS)]
    show = main_cut[["medida", "par", "n_noticias", "n_execucoes", "media", "dp", "min", "max",
                     "ic95_lo", "ic95_hi"]]
    print(f"\n[40] Listas contadas e listas sorteadas, notícias com mais de {k} palavras diferentes:\n"
          + show.round(4).to_string(index=False))

    df_checks = pd.DataFrame(checks)
    save_table(df_checks, "40_xai_chance_checks")
    failed = df_checks[df_checks["ok"].eq(False)]
    print(f"\n[40] conferências: {len(df_checks)}; falhas: {len(failed)}")
    if len(failed):
        print(failed.to_string(index=False))
    return 0 if (failed.empty or args.allow_incomplete) else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-targets", action="store_true",
                      help="monta a lista fixa de notícias (CPU, cerca de um minuto)")
    mode.add_argument("--aggregate", action="store_true",
                      help="agrega as execuções por semente do script 21 (CPU)")
    mode.add_argument("--chance-reference", action="store_true",
                      help="compara a concordância entre os métodos com a de duas listas sorteadas (CPU)")
    p.add_argument("--targets", default=str(TARGETS_DEFAULT),
                   help=f"arquivo da lista (default: {_rel(TARGETS_DEFAULT)})")
    p.add_argument("--run-root", default=RUN_ROOT_DEFAULT,
                   help=f"pasta-raiz das execuções por semente (default: {RUN_ROOT_DEFAULT})")
    p.add_argument("--top-k", type=int, default=20,
                   help="K do script 21; o recorte principal fica com mais de K palavras diferentes")
    g = p.add_argument_group("--make-targets")
    g.add_argument("--n-per-cell", type=int, default=25, help="notícias por grupo (default: 25)")
    g.add_argument("--seed", type=int, default=42, help="semente do sorteio da lista (default: 42)")
    g.add_argument("--reference-preds", default=str(REFERENCE_PREDS),
                   help="predições do classificador que define os grupos "
                        f"(default: {_rel(REFERENCE_PREDS)})")
    g.add_argument("--keep-from", default=str(KEEP_DEFAULT),
                   help="tabela com as notícias que têm de ficar na lista (colunas idx e tag; "
                        "default: a tabela congelada das doze notícias; '' para nenhuma)")
    g.add_argument("--force", action="store_true",
                   help="troca a lista existente quando a gerada agora é diferente")
    g2 = p.add_argument_group("--aggregate e --chance-reference")
    g2.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="sementes a agregar (default: experiment.seeds_five do config)")
    g2.add_argument("--n-boot", type=int, default=None,
                    help="reamostras do bootstrap (default: evaluation.bootstrap_iters do config)")
    g2.add_argument("--out-subdir", default=None,
                    help=f"subpasta das saídas (default: {AGGREGATE_SUBDIR} em --aggregate e "
                         f"{CHANCE_SUBDIR} em --chance-reference)")
    g2.add_argument("--previous-run", default=str(PREVIOUS_RUN),
                    help="execuções das doze notícias, só para leitura: nas notícias comuns os "
                         f"valores têm de se repetir (default: {_rel(PREVIOUS_RUN)}; '' para pular)")
    g2.add_argument("--allow-incomplete", action="store_true",
                    help="código de saída 0 mesmo com conferências que falharam (ensaios)")
    args = p.parse_args()
    if args.make_targets:
        return make_targets(args)
    return chance_reference(args) if args.chance_reference else aggregate(args)


if __name__ == "__main__":
    _code = main()
    if "torch" in sys.modules:
        # Mesmo cuidado dos outros scripts no Windows: sai sem o desmonte do interpretador.
        from _pipeline import exit_hard

        exit_hard(_code)
    sys.exit(_code)
