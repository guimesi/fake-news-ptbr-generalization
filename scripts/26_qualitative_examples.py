"""Etapa 26 — Insumos da análise qualitativa.

Liga listas de palavras a notícias concretas. Gera dois insumos:

  1. os exemplos de teste cuja predição muda quando as pistas temporais
     são mascaradas (script 24), com o texto bruto, as pistas encontradas,
     rótulo, predição antes e depois, por modelo;
  2. o contexto real, no corpus, de tokens destacados pelo LIME
     ("francisco", "outubro", "eleição", "bolsonaro",
     "moraes" e outros): frequência documental por classe e trechos de
     exemplo por classe.

Saídas (versionáveis):
    outputs/freeze/banca_2026-09/x12_flips_masking.csv
    outputs/freeze/banca_2026-09/x12_token_context.csv
    outputs/freeze/banca_2026-09/x12_token_frequency.csv

CPU-only; sem modelos (lê as predições salvas pelo script 24).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_preprocessing

OUT = ROOT / "outputs" / "freeze" / "banca_2026-09"
PREDS = ROOT / "outputs" / "metrics" / "predictions" / "preds_temporal_masking.csv"
DEFAULT_TOKENS = ["francisco", "outubro", "eleição", "eleições", "bolsonaro", "moraes",
                  "senador", "reunião", "bndes", "hoje", "ontem", "veja", "revista",
                  "justiça", "flávio", "leia", "redes"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", nargs="+", default=DEFAULT_TOKENS)
    p.add_argument("--snippets-per-class", type=int, default=3)
    p.add_argument("--snippet-chars", type=int, default=240)
    args = p.parse_args()

    import pandas as pd

    from fakerecogna2.preprocessing.temporal_masking import TEMPORAL_RE

    ctx = prepare_through_preprocessing()
    df = ctx.df
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Exemplos que mudam de predição com a máscara ---------------------------
    pr = pd.read_csv(PREDS)
    rows = []
    for model, col in (("Ens2 (CNN+LSTM)", "ens2"), ("BERTimbau FT", "bert_ft"), ("TFIDF+LogReg", "tfidf_logreg")):
        a, b = f"pred_{col}_original", f"pred_{col}_sensitivity"
        if a not in pr.columns:
            continue
        ch = pr[pr[a] != pr[b]]
        for _, r in ch.iterrows():
            i = int(r["pos_full"])
            raw = str(df.at[i, "text"])
            cues = sorted({m.group(0).lower() for m in TEMPORAL_RE.finditer(raw)})
            rows.append({
                "modelo": model, "pos_full": i,
                "y_true": int(r["y_true"]), "pred_original": int(r[a]), "pred_mascarado": int(r[b]),
                "efeito": "corrigido" if r[b] == r["y_true"] else "quebrado",
                "ano": (df.at[i, "date_parsed"].year if pd.notna(df.at[i, "date_parsed"]) else None),
                "categoria": df.at[i, "category"] if "category" in df.columns else None,
                "fonte": df.at[i, "source"] if "source" in df.columns else None,
                "n_pistas": len(cues), "pistas": "; ".join(cues),
                "titulo": str(df.at[i, "title"])[:160] if "title" in df.columns else "",
                "trecho": re.sub(r"\s+", " ", raw)[: args.snippet_chars],
                "tokens_proc": len(str(df.at[i, "text_proc"]).split()),
            })
    flips = pd.DataFrame(rows)
    flips.to_csv(OUT / "x12_flips_masking.csv", index=False)
    print(f"[x12] {len(flips)} mudanças de predição salvas (por modelo: "
          f"{flips['modelo'].value_counts().to_dict()})")
    if len(flips):
        print(flips.groupby(["modelo", "efeito"]).size().unstack(fill_value=0).to_string())
        print("\npistas mais frequentes nos exemplos que mudam:")
        print(flips["pistas"].str.split("; ").explode().value_counts().head(15).to_string())

    # 2) Contexto dos tokens do LIME -------------------------------------------
    proc = df["text_proc"].astype(str)
    raw_all = df["text"].astype(str)
    y = df["label_enc"]
    freq_rows, ctx_rows = [], []
    for tok in args.tokens:
        rx = re.compile(rf"\b{re.escape(tok)}\b", re.I)
        has = proc.str.contains(rx)
        n_real, n_fake = int((has & (y == 0)).sum()), int((has & (y == 1)).sum())
        tot_real, tot_fake = int((y == 0).sum()), int((y == 1).sum())
        freq_rows.append({
            "token": tok, "docs_real": n_real, "docs_fake": n_fake,
            "pct_real": round(100 * n_real / tot_real, 2), "pct_fake": round(100 * n_fake / tot_fake, 2),
            "razao_real_fake": round((n_real / tot_real) / max(n_fake / tot_fake, 1e-9), 2),
        })
        for lab, cname in ((0, "real"), (1, "fake")):
            sel = df[has & (y == lab)].head(args.snippets_per_class)
            for i, r in sel.iterrows():
                m = rx.search(str(r["text"]))
                if m is None:
                    continue
                s = max(0, m.start() - args.snippet_chars // 2)
                snippet = re.sub(r"\s+", " ", str(r["text"])[s: s + args.snippet_chars])
                ctx_rows.append({"token": tok, "classe": cname, "pos_full": i,
                                 "ano": (r["date_parsed"].year if pd.notna(r["date_parsed"]) else None),
                                 "fonte": r.get("source"), "titulo": str(r.get("title", ""))[:120],
                                 "trecho": snippet})
    freq = pd.DataFrame(freq_rows)
    freq.to_csv(OUT / "x12_token_frequency.csv", index=False)
    pd.DataFrame(ctx_rows).to_csv(OUT / "x12_token_context.csv", index=False)
    print("\n=== Frequência documental dos tokens por classe ===\n" + freq.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
