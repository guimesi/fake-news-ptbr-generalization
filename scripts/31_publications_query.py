"""Etapa 31 — Consulta documentada de publicações sobre fake news em português.

Faz, de forma reproduzível, a contagem anual de publicações sobre fake news
em português (Figura 3.1 da dissertação) em várias bases de acesso aberto,
registrando termos, filtros e data de extração:

  OpenAlex          busca em título e resumo; filtro por ano de publicação
  Crossref          busca bibliográfica (query.bibliographic); filtro por ano
  Semantic Scholar  busca em título e resumo (bulk search); campo year
  DBLP              busca em títulos (só computação); ano do registro
  arXiv             busca em título e resumo; ano da primeira versão

Scopus, IEEE Xplore e Web of Science exigem chave institucional e não são
consultadas aqui; a saída indica como completá-las manualmente.

Duas consultas por base: uma estrita ("fake news" E "portuguese") e uma
ampla ("fake news" E (portuguese OU brazil OU brazilian)). O ano corrente é
marcado como parcial.

Saídas (versionáveis):
    outputs/freeze/banca_2026-09/publicacoes_por_ano.csv     base × consulta × ano × contagem
    outputs/freeze/banca_2026-09/publicacoes_consulta.json   termos, endpoints, filtros, data
    outputs/figures/publicacoes_por_ano.png                   figura (uma linha por base)

Requer acesso à internet. Sem chaves. Respeita os limites de taxa com
pausas curtas. OpenAlex e Crossref pedem um e-mail de contato nas consultas:
defina a variável de ambiente FAKERECOGNA_CONTACT_EMAIL com o seu; sem ela,
as consultas vão sem e-mail.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "freeze" / "banca_2026-09"
FIG = ROOT / "outputs" / "figures"

# E-mail de contato de quem roda o script (opcional; ver a docstring).
CONTACT = os.environ.get("FAKERECOGNA_CONTACT_EMAIL", "").strip()
UA = "fakerecogna2-dissertation/1.0" + (f" (mailto:{CONTACT})" if CONTACT else "")


def _get(url, params=None, headers=None, tries=3, pause=1.0):
    import requests
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=h, timeout=60)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:120]}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(pause * 2 * (k + 1))
    raise RuntimeError(f"falha após {tries} tentativas: {url} ({last})")


def openalex(query: str, years: range) -> dict[int, int]:
    """Busca restrita a título e resumo (o parâmetro `search` genérico inclui o
    texto completo e infla as contagens em uma ordem de grandeza)."""
    counts = {}
    for y in years:
        j = _get("https://api.openalex.org/works", {
            "filter": f"title_and_abstract.search:{query},publication_year:{y}", "per-page": 1,
            **({"mailto": CONTACT} if CONTACT else {})}, tries=5, pause=2.0)
        counts[y] = int(j["meta"]["count"]); time.sleep(0.5)
    return counts


def crossref(query: str, years: range) -> dict[int, int]:
    counts = {}
    for y in years:
        j = _get("https://api.crossref.org/works", {
            "query.bibliographic": query, "rows": 0,
            "filter": f"from-pub-date:{y}-01-01,until-pub-date:{y}-12-31"})
        counts[y] = int(j["message"]["total-results"]); time.sleep(0.3)
    return counts


def semantic_scholar(query: str, years: range) -> dict[int, int]:
    """Sem chave, o limite compartilhado devolve 429 com frequência: pausas longas
    e espera progressiva."""
    counts = {}
    for y in years:
        j = _get("https://api.semanticscholar.org/graph/v1/paper/search", {
            "query": query, "year": str(y), "limit": 1, "fields": "year"}, tries=6, pause=6.0)
        counts[y] = int(j.get("total", 0)); time.sleep(4.0)
    return counts


def dblp(query: str, years: range) -> dict[int, int]:
    counts = {y: 0 for y in years}
    j = _get("https://dblp.org/search/publ/api", {"q": query, "format": "json", "h": 1000})
    hits = j.get("result", {}).get("hits", {}).get("hit", []) or []
    for h in hits:
        y = int(h["info"].get("year", 0))
        if y in counts:
            counts[y] += 1
    return counts


def arxiv(query: str, years: range) -> dict[int, int]:
    import xml.etree.ElementTree as ET
    import requests
    counts = {y: 0 for y in years}
    start, step = 0, 200
    while True:
        r = requests.get("https://export.arxiv.org/api/query", params={
            "search_query": query, "start": start, "max_results": step}, headers={"User-Agent": UA}, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        for e in entries:
            y = int(e.find("a:published", ns).text[:4])
            if y in counts:
                counts[y] += 1
        start += step
        if len(entries) < step:
            break
        time.sleep(3)
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-year", type=int, default=2015)
    p.add_argument("--to-year", type=int, default=dt.date.today().year)
    p.add_argument("--bases", nargs="+", default=["openalex", "crossref", "semanticscholar", "dblp", "arxiv"])
    args = p.parse_args()
    years = range(args.from_year, args.to_year + 1)

    queries = {
        "estrita": {
            "openalex": '"fake news" portuguese',
            "crossref": '"fake news" portuguese',
            "semanticscholar": '"fake news" portuguese',
            "dblp": "fake news portuguese",
            "arxiv": 'all:"fake news" AND all:portuguese',
        },
        "ampla": {
            "openalex": '"fake news" (portuguese OR brazil OR brazilian)',
            "crossref": '"fake news" portuguese brazil brazilian',
            "semanticscholar": '"fake news" portuguese | brazil | brazilian',
            "dblp": "fake news portuguese|brazil|brazilian",
            "arxiv": 'all:"fake news" AND (all:portuguese OR all:brazil OR all:brazilian)',
        },
    }
    fns = {"openalex": openalex, "crossref": crossref, "semanticscholar": semantic_scholar,
           "dblp": dblp, "arxiv": arxiv}

    import pandas as pd
    rows, meta = [], {"data_extracao": dt.date.today().isoformat(), "anos": [years.start, years.stop - 1],
                      "ano_parcial": dt.date.today().year, "consultas": queries, "bases": {}}
    for base in args.bases:
        for qname, qmap in queries.items():
            q = qmap[base]
            try:
                counts = fns[base](q, years)
                for y, c in counts.items():
                    rows.append({"base": base, "consulta": qname, "ano": y, "n": c,
                                 "parcial": y == dt.date.today().year})
                meta["bases"][f"{base}/{qname}"] = {"query": q, "status": "ok"}
                print(f"[{base}/{qname}] " + " ".join(f"{y}:{c}" for y, c in counts.items()))
            except Exception as e:  # noqa: BLE001
                meta["bases"][f"{base}/{qname}"] = {"query": q, "status": f"erro: {e}"}
                print(f"[{base}/{qname}] ERRO: {e}")
    meta["observacoes"] = {
        "openalex": "filtro title_and_abstract.search (título e resumo); é a base da figura",
        "crossref": "query.bibliographic é casamento difuso (dezenas de milhares por ano): registrado no CSV, fora da figura",
        "dblp": "API protegida por verificação anti-bot em 30/09/2026 (resposta HTML); consultar manualmente em https://dblp.org/search?q=fake+news+portuguese",
        "arxiv": "só pré-publicações; contagens pequenas, registradas para completude",
    }
    meta["nao_consultadas"] = {
        "scopus": 'TITLE-ABS-KEY("fake news" AND (portuguese OR brazil*)) por ano; exige chave institucional',
        "ieee_xplore": '"fake news" AND (portuguese OR brazil*) por ano; exige chave',
        "web_of_science": 'TS=("fake news" AND (portuguese OR brazil*)); exige acesso institucional',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "publicacoes_por_ano.csv", index=False)
    (OUT / "publicacoes_consulta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if len(df):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIG.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
        for ax, qname in zip(axes, ("estrita", "ampla")):
            sub = df[(df["consulta"] == qname) & (df["base"] != "crossref")]
            for base, g in sub.groupby("base"):
                g = g.sort_values("ano")
                ax.plot(g["ano"], g["n"], marker="o", label=base)
            ax.axvspan(dt.date.today().year - 0.5, dt.date.today().year + 0.5, color="0.9")
            ax.set_title(f"consulta {qname}"); ax.set_xlabel("ano"); ax.set_ylabel("publicações"); ax.grid(alpha=.3)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'Publicações sobre fake news em português por base (extração {meta["data_extracao"]}; ano corrente parcial)', fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "publicacoes_por_ano.png", dpi=150)
        print(f"figura: {FIG / 'publicacoes_por_ano.png'}")
    print("\n" + (df.pivot_table(index="ano", columns=["consulta", "base"], values="n").to_string() if len(df) else "(sem dados)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
