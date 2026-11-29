"""Etapa 28 — Amostras paralelas dos corpora (Apêndice C da dissertação).

Sorteia as amostras do Apêndice C: a mesma notícia nas versões Abstrativa e
Extrativa do FakeRecogna 2.0, por classe, com título, fonte, data e o texto
que o classificador recebe; e amostras das duas classes do Fake.br-Corpus. A classe falsa do FakeRecogna é composta de textos publicados
por agências de checagem sobre alegações falsas; o script separa os que abrem
com fórmula explícita de checagem ("circula nas redes...", "é falso que...")
dos demais, que em geral reproduzem o boato ou descrevem o conteúdo checado
sem a fórmula.

Seleção determinística (semente do experimento) entre notícias do TESTE
oficial, para que nenhuma amostra exibida tenha sido usada no treinamento.

Saída (versionável):
    outputs/freeze/banca_2026-09/apendice_c_amostras.csv

Imprime também quantos textos falsos do teste abrem com uma das fórmulas de
checagem procuradas. CPU-only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_preprocessing

OUT_CSV = ROOT / "outputs" / "freeze" / "banca_2026-09" / "apendice_c_amostras.csv"

CHECK_RE = re.compile(
    r"^(circula|é falso|é falsa|não é verdade|diferentemente do que|ao contrário do que|"
    r"é #fake|é fake|não procede|é mentira|é enganos[oa]|publicaç(ão|ões) (que )?circula)",
    re.I,
)


def _clip(t: str, n: int) -> str:
    t = re.sub(r"\s+", " ", str(t)).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " [...]"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-group", type=int, default=2, help="amostras por grupo")
    p.add_argument("--chars", type=int, default=420, help="tamanho do trecho bruto")
    args = p.parse_args()

    import pandas as pd

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.data.version_leakage import news_key

    ctx = prepare_through_preprocessing(do_extrativa=True, do_fakebr=True)
    df, df_e = ctx.df, ctx.extras["df_extr"]
    _, _, idx_te = official_split_indices(df, seed=ctx.seed)
    key_a, key_e = news_key(df), news_key(df_e)
    e_by_key = {k: i for i, k in enumerate(key_e)}

    test = df.iloc[idx_te].copy()
    test["key"] = key_a.iloc[idx_te].to_numpy()
    test = test[test["key"].isin(e_by_key)]
    test["kind"] = "real"
    is_fake = test["label_enc"] == 1
    starts_check = test["text"].astype(str).str.strip().str.match(CHECK_RE)
    test.loc[is_fake & starts_check, "kind"] = "fake_formula_checagem"
    test.loc[is_fake & ~starts_check, "kind"] = "fake_sem_formula"

    rows = []
    for kind in ("real", "fake_sem_formula", "fake_formula_checagem"):
        pool = test[test["kind"] == kind]
        pool = pool[pool["text"].astype(str).str.len().between(300, 1200)]
        for _, r in pool.sample(n=min(args.per_group, len(pool)), random_state=ctx.seed).iterrows():
            j = e_by_key[r["key"]]
            re_ = df_e.iloc[j]
            rows.append({
                "corpus": "FakeRecogna 2.0", "grupo": kind, "rotulo": "falsa" if r["label_enc"] == 1 else "verdadeira",
                "titulo": _clip(r.get("title", ""), 140), "fonte": r.get("source"), "categoria": r.get("category"),
                "data": (r["date_parsed"].date().isoformat() if pd.notna(r["date_parsed"]) else ""),
                "texto_abstrativa": _clip(r["text"], args.chars),
                "texto_extrativa": _clip(re_["text"], args.chars),
                "identicos": str(r["text"]).strip() == str(re_["text"]).strip(),
                "entrada_classificador": _clip(r["text_proc"], args.chars),
                "tokens_abstrativa": len(str(r["text"]).split()), "tokens_extrativa": len(str(re_["text"]).split()),
            })

    fbr = ctx.extras.get("df_fakebr")
    if fbr is not None:
        lab_col = "label_enc" if "label_enc" in fbr.columns else "label"
        for lab in sorted(fbr[lab_col].unique()):
            pool = fbr[(fbr[lab_col] == lab) & fbr["text"].astype(str).str.len().between(300, 1500)]
            for _, r in pool.sample(n=min(args.per_group, len(pool)), random_state=ctx.seed).iterrows():
                rows.append({
                    "corpus": "Fake.br-Corpus", "grupo": f"fakebr_{lab}", "rotulo": str(lab),
                    "titulo": _clip(r.get("title", ""), 140), "fonte": r.get("source"), "categoria": r.get("category"),
                    "data": "", "texto_abstrativa": _clip(r["text"], args.chars), "texto_extrativa": "",
                    "identicos": "", "entrada_classificador": "", "tokens_abstrativa": len(str(r["text"]).split()),
                    "tokens_extrativa": "",
                })

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    n_fake = int(is_fake.sum()); n_check = int((is_fake & starts_check).sum())
    print(f"[amostras] {len(out)} amostras salvas em {OUT_CSV.name}; "
          f"checagem com fórmula: {n_check}/{n_fake} textos falsos do teste")
    return 0


if __name__ == "__main__":
    sys.exit(main())
