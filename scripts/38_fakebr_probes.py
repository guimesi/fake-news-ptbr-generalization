"""Etapa 38 — Sondas de atalho no Fake.Br Corpus (CPU).

Aplica ao Fake.Br Corpus as sondas que o trabalho aplica ao FakeRecogna 2.0
(script 16): regressão logística que recebe só o número de palavras, só as
palavras mais associadas a cada classe, só a categoria ou só o ano de
publicação. A divisão é a do sentido inverso da avaliação entre corpora
(script 17: 70/10/20 estratificada, semente da partição).

O ano e a categoria são lidos dos arquivos de metadados da versão
`full_texts`; os textos são os da versão `size_normalized_texts`, a mesma dos
outros experimentos. Nenhuma parte treina rede nem usa GPU.

Saídas em outputs/metrics/<run-root>/complementos/:
    38_fakebr_probes.csv              sonda × F1 macro e acurácia
    38_fakebr_years_by_class.csv      notícias por ano e classe
    38_fakebr_categories_by_class.csv notícias por categoria e classe
    manifest_38_fakebr_probes.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import RunManifest, prepare_through_preprocessing

RUN_ROOT_GROUP3 = "cinco_execucoes_grupo3"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-root", default=RUN_ROOT_GROUP3,
                   help="pasta-raiz em outputs/metrics onde fica a subpasta de complementos")
    p.add_argument("--out-subdir", default="complementos")
    p.add_argument("--top-ks", type=int, nargs="+", default=[6, 20, 50],
                   help="números de palavras por classe nas sondas lexicais (os do script 16)")
    p.add_argument("--inverse-run-root", default="cinco_execucoes",
                   help="execuções do script 17 usadas para conferir que a divisão é a mesma")
    args = p.parse_args()

    import json

    import numpy as np
    import pandas as pd

    from fakerecogna2.config import FAKEBR_LOCAL_PATH, TABLES_DIR
    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation import fakebr_probes as fp
    from fakerecogna2.evaluation import limitation_checks as lc
    from fakerecogna2.utils import get_logger, save_table, set_run_subdir
    from fakerecogna2.utils.runs import sha256_texts

    set_run_subdir(f"{args.run_root}/{args.out_subdir}")
    ctx = prepare_through_preprocessing(do_fakebr=True)
    log = get_logger()
    dfb = ctx.extras.get("df_fakebr")
    if dfb is None:
        log.error("[38] Fake.Br Corpus não carregado; ajuste data.fakebr_local_path no config.")
        return 1

    man = RunManifest(ctx, "38_fakebr_probes", args, active=True)
    man.check_partition(ctx.df, *official_split_indices(ctx.df, seed=ctx.seed))

    texts, y, pair = lc.fakebr_prepare(dfb)
    tr, vl, te = lc.fakebr_split_positions(y, split_seed=ctx.seed)
    for name, idx in (("fakebr_train", tr), ("fakebr_val", vl), ("fakebr_test", te)):
        man.hash_texts(name, [texts[i] for i in idx])

    # A divisão refeita aqui é a do script 17?
    ref = TABLES_DIR / args.inverse_run_root / f"seed_{ctx.seed}" / "manifest_17_cross_dataset_inverse.json"
    same = None
    if ref.exists():
        sha17 = json.loads(ref.read_text(encoding="utf-8")).get("textos_sha256", {})
        same = {name: (sha17.get(name) or {}).get("sha256") == sha256_texts([texts[i] for i in idx])
                for name, idx in (("fakebr_train", tr), ("fakebr_val", vl), ("fakebr_test", te))}
        if not all(same.values()):
            log.error(f"[38] a divisão do Fake.Br Corpus não confere com a do script 17: {same}")
            return man.finish(1)
    man.note("mesma_divisao_do_script_17", same)

    meta = fp.load_fakebr_metadata(FAKEBR_LOCAL_PATH, pair, y)
    n_meta, n_year = int(meta["tem_metadados"].sum()), int(meta["ano"].notna().sum())
    log.info(f"[38] metadados lidos: {n_meta} de {len(meta)}; com ano legível: {n_year}")
    man.note("metadados", {"n_noticias": int(len(meta)), "com_metadados": n_meta, "com_ano": n_year})
    if n_meta == 0:
        log.error("[38] nenhum arquivo de metadados encontrado em full_texts.")
        return man.finish(1)

    years_lab = [str(int(v)) if pd.notna(v) else None for v in meta["ano"]]
    by_year = fp.counts_by_class(years_lab, y, "ano")
    by_cat = fp.counts_by_class(meta["categoria"], y, "categoria")
    save_table(by_year, "38_fakebr_years_by_class")
    save_table(by_cat, "38_fakebr_categories_by_class")

    tab = fp.fakebr_shortcut_probes(texts, y, meta["ano"].to_numpy(), meta["categoria"].tolist(),
                                    tr, te, top_ks=tuple(args.top_ks), seed=ctx.seed)
    save_table(tab, "38_fakebr_probes")
    lens = np.array([len(t.split()) for t in texts])
    man.note("palavras_por_classe_no_treinamento", {
        "verdadeiras": float(lens[tr][y[tr] == 0].mean()), "falsas": float(lens[tr][y[tr] == 1].mean())})
    man.note("f1_macro", {r["sonda"]: round(float(r["F1_macro"]), 4) for _, r in tab.iterrows()})

    print("\n=== Fake.Br Corpus: notícias por ano e classe ===\n" + by_year.to_string(index=False))
    print("\n=== Fake.Br Corpus: notícias por categoria e classe ===\n" + by_cat.to_string(index=False))
    print("\n=== Sondas de atalho no Fake.Br Corpus ===\n" + tab.round(4).to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
