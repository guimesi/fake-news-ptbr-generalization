"""Etapa 19 — Auditoria e congelamento de dados e artefatos.

Congela os INSUMOS, o que deve preceder as reexecuções: persiste os
índices das partições oficiais, registra a distribuição por classe e por
comprimento em cada partição, gera checksums (dataset, arquivos do Fake.br
e CSVs de métricas), congela as versões instaladas das dependências,
verifica a sobreposição textual entre corpora (FakeRecogna 2.0 × Fake.br)
e registra o hash de commit do estado atual.

Saídas em `outputs/freeze/` (fora dos padrões gitignorados de outputs/ —
versionável com `git add outputs/freeze`):
    split_indices_official.csv        índices persistidos (posição × partição)
    dataset_fingerprint.csv           SHA-1 por texto (posição, partição, classe)
    partition_distribution.csv        N, classes e comprimentos por partição
    overlap_fakerecogna_fakebr.csv    sobreposição exata e near-dup entre corpora
    checksums_metrics.csv             SHA-256 dos CSVs de outputs/metrics (raiz)
    checksums_fakebr.csv              SHA-256 dos CSVs do Fake.br local
    requirements.freeze.txt           versões exatas instaladas (formato pip)
    freeze_manifest.json              consolidado: git hash, HF revision,
                                      versões de ambiente, checksums-mestre

CPU-only; sem embeddings. Near-dup usa MinHashLSH com os mesmos parâmetros
da deduplicação do pipeline (threshold 0.85, 128 permutações, shingles de 5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_preprocessing

FREEZE = ROOT / "outputs" / "freeze"
METRICS = ROOT / "outputs" / "metrics"


def _sha1_text(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str]) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001 — registro best-effort
        return f"indisponivel ({e})"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-neardup", action="store_true",
                   help="pula o near-dup MinHash entre corpora (mais lento; exato sempre roda)")
    p.add_argument("--lsh-threshold", type=float, default=0.85)
    p.add_argument("--lsh-perms", type=int, default=128)
    p.add_argument("--shingle-k", type=int, default=5)
    args = p.parse_args()

    FREEZE.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import pandas as pd

    from fakerecogna2.config import DATASET_HF_ID_TEMPLATE
    from fakerecogna2.data import official_split_indices
    from fakerecogna2.preprocessing.text_cleaning import preprocess_base

    ctx = prepare_through_preprocessing(do_fakebr=True)
    df = ctx.df
    idx_tr, idx_vl, idx_te = official_split_indices(df, seed=ctx.seed)

    # 1) Índices persistidos ---------------------------------------------------
    part = np.full(len(df), "", dtype=object)
    part[np.asarray(idx_tr)] = "train"
    part[np.asarray(idx_vl)] = "val"
    part[np.asarray(idx_te)] = "test"
    idx_df = pd.DataFrame({"row_pos": np.arange(len(df)), "partition": part})
    idx_df.to_csv(FREEZE / "split_indices_official.csv", index=False)
    print(f"[freeze] split_indices_official.csv: {len(df)} linhas "
          f"(train={len(idx_tr)}, val={len(idx_vl)}, test={len(idx_te)})")

    # 2) Fingerprint do dataset (SHA-1 por texto, pós-dedup) -------------------
    texts = df["text"].astype(str).tolist()
    sha1s = [_sha1_text(t) for t in texts]
    fing = pd.DataFrame({
        "row_pos": np.arange(len(df)),
        "partition": part,
        "label": df["label"].values,
        "sha1": sha1s,
    })
    fing.to_csv(FREEZE / "dataset_fingerprint.csv", index=False)
    dataset_sha256 = hashlib.sha256("".join(sorted(sha1s)).encode()).hexdigest()
    print(f"[freeze] dataset_fingerprint.csv + SHA-256 mestre {dataset_sha256[:16]}…")

    # 3) Distribuição por classe e comprimento em cada partição ----------------
    n_tokens = df["text"].astype(str).str.split().str.len()
    rows = []
    for pname, idxs in (("train", idx_tr), ("val", idx_vl), ("test", idx_te)):
        sub_l = df["label"].iloc[idxs]
        sub_n = n_tokens.iloc[idxs]
        for cls in sorted(df["label"].unique()):
            m = sub_l == cls
            toks = sub_n[m]
            rows.append({
                "partition": pname, "label": cls, "N": int(m.sum()),
                "tokens_mean": round(float(toks.mean()), 2),
                "tokens_median": float(toks.median()),
                "tokens_p25": float(toks.quantile(0.25)),
                "tokens_p75": float(toks.quantile(0.75)),
                "tokens_max": int(toks.max()),
            })
    pd.DataFrame(rows).to_csv(FREEZE / "partition_distribution.csv", index=False)
    print("[freeze] partition_distribution.csv")

    # 4) Sobreposição textual entre corpora ------------------------------------
    overlap_rows = []
    df_fbr = ctx.extras.get("df_fakebr")
    if df_fbr is None:
        print("[freeze] AVISO: Fake.br não carregado — overlap pulado.")
    else:
        fr_norm = [preprocess_base(t) for t in texts]
        fbr_norm = [preprocess_base(str(t)) for t in df_fbr["text"].tolist()]
        fbr_sha = {_sha1_text(t) for t in fbr_norm}
        for pname, idxs in (("train", idx_tr), ("val", idx_vl),
                            ("test", idx_te), ("total", range(len(df)))):
            hits = sum(1 for i in idxs if _sha1_text(fr_norm[i]) in fbr_sha)
            overlap_rows.append({
                "tipo": "exata (SHA-1, texto normalizado)",
                "particao_fakerecogna": pname,
                "n_fakerecogna": len(list(idxs)),
                "n_fakebr": len(fbr_norm),
                "n_sobrepostos": hits,
            })
        if not args.skip_neardup:
            from datasketch import MinHash, MinHashLSH

            def _mh(t: str) -> MinHash:
                m = MinHash(num_perm=args.lsh_perms)
                toks = t.split()
                for i in range(max(1, len(toks) - args.shingle_k + 1)):
                    m.update(" ".join(toks[i:i + args.shingle_k]).encode("utf-8"))
                return m

            lsh = MinHashLSH(threshold=args.lsh_threshold, num_perm=args.lsh_perms)
            for j, t in enumerate(fbr_norm):
                lsh.insert(f"fbr_{j}", _mh(t))
            for pname, idxs in (("train", idx_tr), ("val", idx_vl), ("test", idx_te)):
                hits = sum(1 for i in idxs if lsh.query(_mh(fr_norm[i])))
                overlap_rows.append({
                    "tipo": f"near-dup (MinHashLSH thr={args.lsh_threshold})",
                    "particao_fakerecogna": pname,
                    "n_fakerecogna": len(list(idxs)),
                    "n_fakebr": len(fbr_norm),
                    "n_sobrepostos": hits,
                })
        pd.DataFrame(overlap_rows).to_csv(
            FREEZE / "overlap_fakerecogna_fakebr.csv", index=False)
        print(f"[freeze] overlap_fakerecogna_fakebr.csv:\n"
              f"{pd.DataFrame(overlap_rows).to_string(index=False)}")

    # 5) Checksums -------------------------------------------------------------
    met_rows = [{"file": f.name, "sha256": _sha256_file(f), "bytes": f.stat().st_size}
                for f in sorted(METRICS.glob("*.csv"))]
    pd.DataFrame(met_rows).to_csv(FREEZE / "checksums_metrics.csv", index=False)
    fbr_dir = ROOT / "data" / "external" / "Fake.br-Corpus-master"
    fbr_rows = []
    if fbr_dir.exists():
        fbr_rows = [{"file": str(f.relative_to(fbr_dir)), "sha256": _sha256_file(f),
                     "bytes": f.stat().st_size}
                    for f in sorted(fbr_dir.rglob("*.csv"))]
        pd.DataFrame(fbr_rows).to_csv(FREEZE / "checksums_fakebr.csv", index=False)
    print(f"[freeze] checksums: {len(met_rows)} CSVs de métricas, "
          f"{len(fbr_rows)} CSVs do Fake.br")

    # 6) Dependências ----------------------------------------------------------
    from importlib.metadata import distributions
    pkgs = sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions()
        if d.metadata["Name"]
    )
    (FREEZE / "requirements.freeze.txt").write_text("\n".join(pkgs), encoding="utf-8")
    print(f"[freeze] requirements.freeze.txt: {len(pkgs)} pacotes")

    # 7) Revisão do dataset no HF Hub (best-effort; requer rede) ---------------
    hf_revision = "indisponivel"
    try:
        from huggingface_hub import HfApi
        repo_id = DATASET_HF_ID_TEMPLATE.format(variant="abstrativa")
        hf_revision = HfApi().dataset_info(repo_id).sha
    except Exception as e:  # noqa: BLE001
        hf_revision = f"indisponivel ({type(e).__name__})"

    # 8) Manifesto consolidado -------------------------------------------------
    import torch
    manifest = {
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "hf_dataset_revision_abstrativa": hf_revision,
        "dataset_sha256_abstrativa_posdedup": dataset_sha256,
        "n_amostras_posdedup": len(df),
        "splits": {"train": len(idx_tr), "val": len(idx_vl), "test": len(idx_te)},
        "seed": ctx.seed,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_disponivel": torch.cuda.is_available(),
        "cuda_device": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else None),
    }
    (FREEZE / "freeze_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[freeze] freeze_manifest.json:\n"
          f"{json.dumps(manifest, indent=2, ensure_ascii=False)}")
    print("\n[freeze] Congelamento concluído. Versione com: git add outputs/freeze && git commit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
