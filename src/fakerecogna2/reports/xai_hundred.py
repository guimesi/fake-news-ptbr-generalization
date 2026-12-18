"""Agregação, entre as execuções por semente, da explicabilidade com cem notícias.

Cada execução do script 21 explica as MESMAS notícias com o classificador de
uma semente. Aqui, cada medida por notícia (o coeficiente de Jaccard de um par
de métodos, a queda de probabilidade no teste de retirada) vira:

- a média por execução, e a média e o desvio-padrão dessas médias entre as
  execuções (variação devida ao sorteio do treinamento);
- um intervalo de 95% por bootstrap sobre as notícias (variação devida à
  escolha das notícias): as notícias são reamostradas com reposição DENTRO de
  cada grupo, a mesma reamostra vale para todas as execuções, e a estatística
  é a média entre as execuções.

Tudo é calculado em dois recortes: só as notícias com mais de K palavras
diferentes (o principal) e todas. Com K palavras diferentes ou menos, as K
palavras de todo método são o texto inteiro: a concordância é 1 por construção
e a retirada esvazia o texto.

O grupo "todos" é a média das notícias da lista, que tem o mesmo número de
notícias por grupo; não estima a média do conjunto de teste, em que os grupos
de erro são poucos.

Os sorteios usam geradores próprios (`np.random.default_rng`), com semente
derivada da semente-base, do recorte e do grupo.

Valor de referência da concordância: em notícia curta, duas listas de K
palavras coincidem em boa parte só pelo tamanho. `overlap_long` conta as
palavras em comum nas listas de cada execução e calcula quantas seriam
esperadas entre duas listas sorteadas entre as palavras diferentes da notícia
(`expected_overlap`, distribuição hipergeométrica, sem sorteio), e
`summarize_chance_across_seeds` resume as duas coisas e a diferença.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import BOOTSTRAP_ITERS, SEED
from ..explainability.deletion import ALL_GROUPS, ALL_NEWS, long_news_label
from ..explainability.targets import CELL_ORDER
from ..statistics.multirun import summarize_runs

JACCARD_PREFIX = "jaccard@"

# Medidas do teste de retirada que entram na agregação (coluna por notícia).
DELETION_MEASURES: tuple[str, ...] = (
    "queda_apontadas",
    "queda_sorteadas_media",
    "diferenca",
    "classe_muda_apontadas",
    "fracao_classe_muda_sorteadas",
    "n_ocorrencias_retiradas",
    "n_ocorrencias_sorteadas_media",
)

# Medidas da comparação com duas listas sorteadas (coluna por notícia e par).
CHANCE_MEASURES: tuple[str, ...] = (
    "jaccard",
    "jaccard_sorteio",
    "jaccard_menos_sorteio",
    "palavras_em_comum",
    "palavras_em_comum_sorteio",
    "palavras_em_comum_menos_sorteio",
    "palavras_em_comum_garantidas",
)


def pair_name(column: str) -> str:
    """Nome do par de métodos a partir da coluna `jaccard@K: A × B`."""
    return column.split(": ", 1)[1] if ": " in column else column


def jaccard_long(
    per_example: Mapping[int, pd.DataFrame],
    distinct_words: Mapping[int, int],
    top_k: int = 20,
) -> pd.DataFrame:
    """Empilha as tabelas por notícia das execuções em formato longo.

    Args:
        per_example: tabela por notícia da triangulação de cada semente.
        distinct_words: número de palavras diferentes de cada notícia (por `idx`).

    Returns:
        Colunas `seed`, `idx`, `tag`, `chave` (o par de métodos), `valor`,
        `n_palavras_diferentes`, `poucas_palavras`.
    """
    frames = []
    for seed, df in per_example.items():
        cols = [c for c in df.columns if c.startswith(JACCARD_PREFIX)]
        long = df.melt(id_vars=["idx", "tag"], value_vars=cols, var_name="chave", value_name="valor")
        long["chave"] = long["chave"].map(pair_name)
        long.insert(0, "seed", int(seed))
        frames.append(long)
    if not frames:
        return pd.DataFrame(columns=["seed", "idx", "tag", "chave", "valor",
                                     "n_palavras_diferentes", "poucas_palavras"])
    out = pd.concat(frames, ignore_index=True)
    out["n_palavras_diferentes"] = out["idx"].map(lambda i: distinct_words[int(i)]).astype(int)
    out["poucas_palavras"] = out["n_palavras_diferentes"] <= int(top_k)
    return out


def deletion_long(per_example: Mapping[int, pd.DataFrame], measure: str) -> pd.DataFrame:
    """Formato longo de uma medida do teste de retirada (`chave` = método)."""
    frames = []
    for seed, df in per_example.items():
        part = df[["idx", "tag", "method", measure, "n_palavras_diferentes", "poucas_palavras"]].rename(
            columns={"method": "chave", measure: "valor"})
        part = part.assign(valor=part["valor"].astype(float),
                           poucas_palavras=part["poucas_palavras"].astype(bool))
        part.insert(0, "seed", int(seed))
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["seed", "idx", "tag", "chave", "valor",
                                     "n_palavras_diferentes", "poucas_palavras"])
    return pd.concat(frames, ignore_index=True)


def _nanmean(a: np.ndarray, axis: int) -> np.ndarray:
    """Média ignorando NaN, sem aviso quando não há valor (devolve NaN)."""
    cnt = np.sum(~np.isnan(a), axis=axis)
    tot = np.nansum(a, axis=axis)
    return np.divide(tot, cnt, out=np.full(np.shape(tot), np.nan), where=cnt > 0)


def _resample_sums(sub: np.ndarray, n_boot: int, seed_parts: Sequence[int]):
    """Somas e contagens por execução em `n_boot` reamostras das linhas de `sub`.

    `sub` tem uma linha por notícia e uma coluna por execução. Devolve dois
    arranjos `[n_boot, n_execucoes]`.
    """
    n = sub.shape[0]
    rng = np.random.default_rng([int(s) for s in seed_parts])
    draws = rng.integers(0, n, size=(int(n_boot), n))
    x = sub[draws]  # [n_boot, n, n_execucoes]
    return np.nansum(x, axis=1), np.sum(~np.isnan(x), axis=1)


def summarize_across_seeds(
    long: pd.DataFrame,
    top_k: int = 20,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
    key_name: str = "chave",
    groups: Sequence[str] = CELL_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumo de uma medida por chave (par ou método), recorte e grupo.

    Args:
        long: formato longo com `seed`, `idx`, `tag`, `chave`, `valor` e
            `poucas_palavras` (ver `jaccard_long` e `deletion_long`).
        top_k: K do recorte principal (só dá nome ao recorte).
        n_boot: número de reamostras do bootstrap sobre as notícias.
        seed: semente-base dos geradores próprios.
        key_name: nome da coluna da chave nas tabelas devolvidas.
        groups: grupos, na ordem em que entram nas tabelas e nos geradores.

    Returns:
        `(resumo, diferencas)`. `resumo` tem uma linha por recorte, chave e
        grupo: número de notícias, a média de cada execução (`s<semente>`),
        média, desvio-padrão, mínimo e máximo entre as execuções e o intervalo
        de 95% do bootstrap. `diferencas` compara os grupos dois a dois (média
        do primeiro menos a do segundo), com o intervalo do bootstrap.
    """
    seeds = sorted(int(s) for s in long["seed"].unique())
    keys = list(dict.fromkeys(long["chave"]))
    cuts = ((long_news_label(top_k), long[~long["poucas_palavras"].astype(bool)]),
            (ALL_NEWS, long))
    summary: list[dict] = []
    diffs: list[dict] = []
    for i_cut, (cut, dcut) in enumerate(cuts):
        for key in keys:
            d = dcut[dcut["chave"] == key]
            # `pivot` interrompe se uma notícia aparecer duas vezes na mesma execução.
            wide = (d.pivot(index="idx", columns="seed", values="valor")
                    .reindex(columns=seeds).sort_index())
            tag_of = d.drop_duplicates("idx").set_index("idx")["tag"]
            tags = tag_of.reindex(wide.index).to_numpy()
            mat = wide.to_numpy(dtype=float)

            by_group: dict[str, dict] = {}
            tot_sum = np.zeros((int(n_boot), len(seeds)))
            tot_cnt = np.zeros((int(n_boot), len(seeds)))
            for i_g, g in enumerate(groups):
                sub = mat[tags == g]
                info = {"n": int(sub.shape[0]), "per_seed": np.full(len(seeds), np.nan), "boot": None}
                if sub.shape[0]:
                    info["per_seed"] = _nanmean(sub, axis=0)
                    sums, cnts = _resample_sums(sub, n_boot, (seed, i_cut, i_g))
                    tot_sum += sums
                    tot_cnt += cnts
                    per = np.divide(sums, cnts, out=np.full(sums.shape, np.nan), where=cnts > 0)
                    info["boot"] = _nanmean(per, axis=1)
                by_group[g] = info
            in_groups = np.isin(tags, list(groups))
            per_all = np.divide(tot_sum, tot_cnt, out=np.full(tot_sum.shape, np.nan), where=tot_cnt > 0)
            by_group_all = {
                "n": int(in_groups.sum()),
                "per_seed": _nanmean(mat[in_groups], axis=0) if in_groups.any()
                else np.full(len(seeds), np.nan),
                "boot": _nanmean(per_all, axis=1) if in_groups.any() else None,
            }

            for g, info in [(ALL_GROUPS, by_group_all)] + list(by_group.items()):
                vals = info["per_seed"]
                summ = summarize_runs(vals[~np.isnan(vals)])
                row = {"recorte": cut, key_name: key, "grupo": g, "n_noticias": info["n"],
                       "n_execucoes": summ["n"]}
                row.update({f"s{s}": float(v) for s, v in zip(seeds, vals)})
                row.update(media=summ["media"], dp=summ["dp"], min=summ["min"], max=summ["max"])
                lo, hi = _percentile_ci(info["boot"])
                row.update(ic95_lo=lo, ic95_hi=hi)
                summary.append(row)

            for a, b in combinations(groups, 2):
                ia, ib = by_group[a], by_group[b]
                if not ia["n"] or not ib["n"]:
                    continue
                per_seed = ia["per_seed"] - ib["per_seed"]
                per_seed = per_seed[~np.isnan(per_seed)]
                summ = summarize_runs(per_seed)
                lo, hi = _percentile_ci(ia["boot"] - ib["boot"])
                diffs.append({
                    "recorte": cut, key_name: key, "grupo_a": a, "grupo_b": b,
                    "n_noticias_a": ia["n"], "n_noticias_b": ib["n"], "n_execucoes": summ["n"],
                    "diferenca_media": summ["media"], "dp": summ["dp"],
                    "min": summ["min"], "max": summ["max"],
                    "n_execucoes_positivas": int((per_seed > 0).sum()),
                    "ic95_lo": lo, "ic95_hi": hi,
                    "ic_exclui_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
                })
    return pd.DataFrame(summary), pd.DataFrame(diffs)


def _percentile_ci(boot: np.ndarray | None) -> tuple[float, float]:
    if boot is None:
        return float("nan"), float("nan")
    ok = boot[~np.isnan(boot)]
    if not ok.size:
        return float("nan"), float("nan")
    return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))


def summarize_deletion_across_seeds(
    per_example: Mapping[int, pd.DataFrame],
    measures: Sequence[str] = DELETION_MEASURES,
    top_k: int = 20,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumo do teste de retirada entre as execuções, uma medida por bloco de linhas.

    Devolve `(resumo, diferencas)` como `summarize_across_seeds`, com a coluna
    `medida` na frente e a chave chamada `method`. Como a reamostra das notícias
    é a mesma para todas as medidas, o intervalo da medida `diferenca` é o da
    diferença pareada entre as palavras apontadas e as sorteadas.
    """
    summaries, diffs = [], []
    for m in measures:
        long = deletion_long(per_example, m)
        if long.empty:
            continue
        s, d = summarize_across_seeds(long, top_k=top_k, n_boot=n_boot, seed=seed, key_name="method")
        s.insert(0, "medida", m)
        d.insert(0, "medida", m)
        summaries.append(s)
        diffs.append(d)
    if not summaries:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(summaries, ignore_index=True), pd.concat(diffs, ignore_index=True)


def per_news_table(long: pd.DataFrame, key_name: str = "chave") -> pd.DataFrame:
    """Média e desvio-padrão entre as execuções, notícia a notícia."""
    g = long.groupby(["idx", "tag", "chave", "n_palavras_diferentes", "poucas_palavras"],
                     sort=False)["valor"]
    out = g.agg(n_execucoes="count", media="mean", dp=lambda v: v.std(ddof=1), min="min", max="max")
    return out.reset_index().rename(columns={"chave": key_name})


def group_stability(
    per_example: Mapping[int, pd.DataFrame],
    reference_correct: Mapping[int, bool],
    groups: Sequence[str] = CELL_ORDER,
) -> pd.DataFrame:
    """Em quantas notícias de cada grupo a execução repete o acerto ou o erro da referência.

    Os grupos da lista vêm das predições de UM classificador (o de referência).
    Outro treinamento pode acertar uma notícia que a referência errou. Como o
    rótulo é o mesmo, a predição coincide com a da referência exatamente quando
    acerto e erro coincidem.

    Args:
        per_example: tabela por notícia de cada semente (colunas `true`, `pred`).
        reference_correct: por `idx`, se o classificador de referência acertou.
    """
    rows = []
    for seed, df in per_example.items():
        correct = df["true"].astype(str).to_numpy() == df["pred"].astype(str).to_numpy()
        ref = np.array([bool(reference_correct[int(i)]) for i in df["idx"]])
        same = correct == ref
        for g in groups:
            m = (df["tag"] == g).to_numpy()
            rows.append({"seed": int(seed), "grupo": g, "n_noticias": int(m.sum()),
                         "n_mesma_predicao_da_referencia": int(same[m].sum()),
                         "n_predicao_diferente": int((~same[m]).sum())})
    return pd.DataFrame(rows)


def compare_with_previous(
    current: pd.DataFrame,
    previous: pd.DataFrame,
    tol: float = 1e-4,
) -> dict[str, dict]:
    """Nas notícias comuns, o Jaccard de cada par repete o da execução anterior?

    As notícias da lista anterior já foram explicadas, com o mesmo classificador
    e o mesmo sorteio do LIME, na execução das doze notícias. A explicação de
    uma notícia não depende das outras, então os valores têm de se repetir. Os
    pares só do BERTimbau ajustado dependem de um classificador lido do disco;
    os pares com o ensemble dependem também de o treinamento dele se repetir.

    Returns:
        Por conjunto de pares (`pares_do_bertimbau`, `pares_com_o_ensemble`),
        `{"ok": bool, "detalhe": str}`. Vazio se não há notícia em comum.
    """
    cols = [c for c in previous.columns if c.startswith(JACCARD_PREFIX) and c in current.columns]
    both = current.merge(previous, on="idx", suffixes=("", "_anterior"))
    out: dict[str, dict] = {}
    if both.empty:
        return out
    same_tag = bool((both["tag"].astype(str) == both["tag_anterior"].astype(str)).all())
    for label, sel in (("pares_do_bertimbau", [c for c in cols if "Ens3" not in c]),
                       ("pares_com_o_ensemble", [c for c in cols if "Ens3" in c])):
        if not sel:
            continue
        a = both[sel].to_numpy(dtype=float)
        b = both[[f"{c}_anterior" for c in sel]].to_numpy(dtype=float)
        diff = np.abs(a - b)
        differs = (diff > tol) | (np.isnan(a) != np.isnan(b))
        worst = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
        out[label] = {
            "ok": bool(same_tag and not differs.any()),
            "detalhe": (f"{len(both)} notícias em comum; {int(differs.sum())} de {diff.size} valores "
                        f"diferentes; maior diferença {worst:.4f}"
                        + ("" if same_tag else "; grupos diferentes")),
        }
    return out


def expected_overlap(n_distinct: int, size_a: int, size_b: int) -> tuple[float, float]:
    """Palavras em comum e coeficiente de Jaccard esperados entre duas listas sorteadas.

    Valor de referência para a concordância entre dois métodos. Se cada lista
    fosse um sorteio sem reposição entre as `n_distinct` palavras diferentes da
    notícia, o número de palavras em comum seguiria a distribuição
    hipergeométrica. Em notícia curta, boa parte da coincidência vem só do
    tamanho das listas: com 40 palavras diferentes e duas listas de 20,
    esperam-se 10 palavras em comum.

    Args:
        n_distinct: número de palavras diferentes da notícia.
        size_a, size_b: número de palavras de cada lista.

    Returns:
        `(palavras_em_comum, jaccard)` esperados. O primeiro é
        `size_a * size_b / n_distinct`; o segundo é a média de
        `i / (size_a + size_b - i)` na distribuição do número `i` de palavras
        em comum (NaN se as duas listas são vazias).
    """
    n, a, b = int(n_distinct), int(size_a), int(size_b)
    if min(a, b) < 0 or max(a, b) > n:
        raise ValueError(f"listas de {a} e {b} palavras não cabem em {n} palavras diferentes.")
    if a == 0 and b == 0:
        return 0.0, float("nan")
    total = comb(n, b)
    exp_common = exp_jaccard = 0.0
    for i in range(max(0, a + b - n), min(a, b) + 1):
        p = comb(a, i) * comb(n - a, b - i) / total
        exp_common += p * i
        exp_jaccard += p * i / (a + b - i)
    return exp_common, exp_jaccard


def overlap_long(
    top_tokens: Mapping[int, pd.DataFrame],
    distinct_words: Mapping[int, int],
    top_k: int = 20,
) -> pd.DataFrame:
    """Palavras em comum contadas nas listas e o valor esperado entre duas listas sorteadas.

    Args:
        top_tokens: tabela longa da triangulação de cada semente (`idx`, `tag`,
            `method`, `rank`, `token`).
        distinct_words: número de palavras diferentes de cada notícia (por `idx`).
        top_k: K das listas.

    Returns:
        Uma linha por execução, notícia e par de métodos, com `chave` (o par),
        o tamanho das duas listas, `palavras_em_comum` e `jaccard` contados
        nas listas, `palavras_em_comum_sorteio` e `jaccard_sorteio` (ver
        `expected_overlap`) e `palavras_em_comum_garantidas` (o mínimo que o
        tamanho das listas impõe). O universo do sorteio são as palavras
        diferentes da notícia; `listas_fora_das_palavras` marca o caso em que
        as duas listas juntas têm mais palavras do que esse número (o universo
        passa então a ser o das duas listas).
    """
    rows: list[dict] = []
    for seed, df in top_tokens.items():
        tok = df[df["rank"] <= int(top_k)]
        methods = list(dict.fromkeys(tok["method"].astype(str)))
        tag_of = dict(zip(tok["idx"].astype(int), tok["tag"].astype(str)))
        lists = {
            (int(i), str(m)): set(g["token"].astype(str).str.lower())
            for (i, m), g in tok.groupby(["idx", "method"], sort=False)
        }
        for idx in dict.fromkeys(tok["idx"].astype(int)):
            n = int(distinct_words[idx])
            for m1, m2 in combinations(methods, 2):
                if (idx, m1) not in lists or (idx, m2) not in lists:
                    continue
                a, b = lists[(idx, m1)], lists[(idx, m2)]
                common, union = len(a & b), len(a | b)
                universe = max(n, union)
                exp_common, exp_jaccard = expected_overlap(universe, len(a), len(b))
                rows.append({
                    "seed": int(seed), "idx": idx, "tag": tag_of[idx], "chave": f"{m1} × {m2}",
                    "n_palavras_diferentes": n, "poucas_palavras": n <= int(top_k),
                    "tamanho_a": len(a), "tamanho_b": len(b),
                    "palavras_em_comum": common,
                    "jaccard": common / union if union else float("nan"),
                    "palavras_em_comum_sorteio": exp_common,
                    "jaccard_sorteio": exp_jaccard,
                    "palavras_em_comum_garantidas": max(0, len(a) + len(b) - universe),
                    "listas_fora_das_palavras": union > n,
                })
    cols = ["seed", "idx", "tag", "chave", "n_palavras_diferentes", "poucas_palavras",
            "tamanho_a", "tamanho_b", "palavras_em_comum", "jaccard", "palavras_em_comum_sorteio",
            "jaccard_sorteio", "palavras_em_comum_garantidas", "listas_fora_das_palavras"]
    return pd.DataFrame(rows, columns=cols)


def _with_chance_differences(overlap: pd.DataFrame) -> pd.DataFrame:
    return overlap.assign(
        jaccard_menos_sorteio=overlap["jaccard"] - overlap["jaccard_sorteio"],
        palavras_em_comum_menos_sorteio=(overlap["palavras_em_comum"]
                                         - overlap["palavras_em_comum_sorteio"]),
    )


def summarize_chance_across_seeds(
    overlap: pd.DataFrame,
    measures: Sequence[str] = CHANCE_MEASURES,
    top_k: int = 20,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumo da comparação com duas listas sorteadas, uma medida por bloco de linhas.

    Devolve `(resumo, diferencas)` como `summarize_across_seeds`, com a coluna
    `medida` na frente e a chave chamada `par`. Como a reamostra das notícias é
    a mesma para todas as medidas, o intervalo de `jaccard_menos_sorteio` e o
    de `palavras_em_comum_menos_sorteio` são os da diferença pareada entre o
    valor contado e o esperado no sorteio.
    """
    if overlap.empty:
        return pd.DataFrame(), pd.DataFrame()
    base = _with_chance_differences(overlap)
    keep = ["seed", "idx", "tag", "chave", "n_palavras_diferentes", "poucas_palavras"]
    summaries, diffs = [], []
    for m in measures:
        long = base[keep].assign(valor=base[m].astype(float))
        s, d = summarize_across_seeds(long, top_k=top_k, n_boot=n_boot, seed=seed, key_name="par")
        s.insert(0, "medida", m)
        d.insert(0, "medida", m)
        summaries.append(s)
        diffs.append(d)
    return pd.concat(summaries, ignore_index=True), pd.concat(diffs, ignore_index=True)


def chance_per_news_table(overlap: pd.DataFrame) -> pd.DataFrame:
    """Por notícia e par: média entre as execuções do valor contado e do esperado no sorteio."""
    g = overlap.groupby(["idx", "tag", "chave", "n_palavras_diferentes", "poucas_palavras"], sort=False)
    out = g.agg(
        n_execucoes=("seed", "count"),
        palavras_em_comum_media=("palavras_em_comum", "mean"),
        jaccard_media=("jaccard", "mean"),
        palavras_em_comum_sorteio=("palavras_em_comum_sorteio", "mean"),
        jaccard_sorteio=("jaccard_sorteio", "mean"),
        palavras_em_comum_garantidas=("palavras_em_comum_garantidas", "mean"),
    ).reset_index().rename(columns={"chave": "par"})
    out["acima_do_sorteio"] = out["jaccard_media"] > out["jaccard_sorteio"]
    return out


def news_counts(targets: pd.DataFrame, top_k: int = 20, groups: Sequence[str] = CELL_ORDER) -> pd.DataFrame:
    """Notícias da lista por grupo: quantas entram no recorte principal."""
    rows = []
    nd = targets["n_palavras_diferentes"].astype(int)
    for g in [ALL_GROUPS, *groups]:
        m = np.ones(len(targets), dtype=bool) if g == ALL_GROUPS else (targets["tag"] == g).to_numpy()
        v = nd[m]
        rows.append({
            "grupo": g, "n_noticias": int(m.sum()),
            f"n_mais_de_{int(top_k)}_palavras_diferentes": int((v > top_k).sum()),
            f"n_exatamente_{int(top_k)}": int((v == top_k).sum()),
            f"n_menos_de_{int(top_k)}": int((v < top_k).sum()),
            "palavras_diferentes_mediana": float(v.median()) if len(v) else float("nan"),
            "palavras_diferentes_min": int(v.min()) if len(v) else 0,
            "palavras_diferentes_max": int(v.max()) if len(v) else 0,
        })
    return pd.DataFrame(rows)


__all__ = [
    "JACCARD_PREFIX",
    "DELETION_MEASURES",
    "CHANCE_MEASURES",
    "expected_overlap",
    "overlap_long",
    "summarize_chance_across_seeds",
    "chance_per_news_table",
    "pair_name",
    "jaccard_long",
    "deletion_long",
    "summarize_across_seeds",
    "summarize_deletion_across_seeds",
    "per_news_table",
    "group_stability",
    "compare_with_previous",
    "news_counts",
]
