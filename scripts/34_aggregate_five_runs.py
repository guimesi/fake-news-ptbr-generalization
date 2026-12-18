"""Etapa 34 — Agregação das execuções por semente (CPU, sem treinamento).

Lê `outputs/metrics/<run-root>/seed_<S>/` (predições por notícia, tabelas e
manifestos gravados pelos scripts 17, 20, 21, 23, 24, 25, 27, 29, 30 e 33 com
`--train-seed S`) e grava em `outputs/metrics/<run-root>/agregado/`:

    tabela_NN_valores.csv       média, desvio-padrão, IC 95% e os valores por semente
    tabela_NN_diferencas.csv    diferenças pareadas por semente, teste t, Holm, sinais
    tabela_04_mcnemar_*.csv     McNemar com Holm em cada execução
    tabela_06_*, tabela_07_*    métricas por classe e calibração no outro corpus
    tabela_16_*, tabela_20_*    explicabilidade nas cinco execuções; validação cruzada
    noticias_que_mudam_de_classificacao.csv, epocas_rodadas.csv
    semente42_vs_congelado.csv  ensaio de continuidade, coluna a coluna
    conferencias.csv            conferências da Seção 6.4 do plano

Gera também `resultados_para_o_texto.md` (valor atual e valor novo de cada
tabela do PDF, e a leitura pelas regras fixadas no plano).

Uso:
    python scripts/34_aggregate_five_runs.py --write-freeze-sha   # antes das execuções
    python scripts/34_aggregate_five_runs.py                      # agrega as cinco execuções
    python scripts/34_aggregate_five_runs.py --seeds 42 --allow-incomplete   # ensaio da semente 42
    python scripts/34_aggregate_five_runs.py --run-root ensaio_cpu --allow-incomplete
    python scripts/34_aggregate_five_runs.py --freeze             # ao final: cópia congelada

O código de saída é 1 se alguma conferência falhar (0 com `--allow-incomplete`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUN_ROOT_DEFAULT = "cinco_execucoes"
# Pasta dos registros da reabertura (existe só no repositório de trabalho).
REG_DIR = ROOT / "docs" / "dissertation" / "defesa" / "cinco_execucoes"
SHA_NAME = "sha256_congelados_inicio.csv"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-root", default=RUN_ROOT_DEFAULT,
                   help=f"pasta-raiz das execuções por semente (default: {RUN_ROOT_DEFAULT})")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="sementes a agregar (default: experiment.seeds_five do config)")
    p.add_argument("--n-boot", type=int, default=None,
                   help="reamostragens do bootstrap (default: evaluation.bootstrap_iters do config)")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="código de saída 0 mesmo com conferências que falharam (ensaios)")
    p.add_argument("--report-out", type=str, default=None,
                   help="caminho do relatório em Markdown (default: pasta dos registros, ou a "
                        "pasta agregada quando --run-root não é o default)")
    p.add_argument("--write-freeze-sha", action="store_true",
                   help="só grava o SHA-256 dos arquivos de outputs/freeze/ (antes das execuções)")
    p.add_argument("--force", action="store_true",
                   help="com --write-freeze-sha: sobrescreve o arquivo de SHA-256 existente")
    p.add_argument("--freeze", action="store_true",
                   help="depois de agregar sem falhas, copia tudo para outputs/freeze/ (uma vez)")
    p.add_argument("--run-log-only", action="store_true",
                   help="só gera o registro das execuções (registro_execucoes.md) a partir de "
                        "cadeia.csv e dos manifestos")
    args = p.parse_args()

    import pandas as pd

    from fakerecogna2.config import BOOTSTRAP_ITERS, SEEDS_FIVE, TABLES_DIR
    from fakerecogna2.reports import five_runs as fr
    from fakerecogna2.utils import get_logger
    from fakerecogna2.utils.runs import code_state, environment_info

    log = get_logger()
    reg_dir = REG_DIR if REG_DIR.is_dir() else None
    root = TABLES_DIR / args.run_root
    sha_file = (reg_dir if reg_dir is not None else TABLES_DIR) / SHA_NAME

    if args.write_freeze_sha:
        if sha_file.exists() and not args.force:
            log.error(f"{sha_file} já existe; use --force para gravar de novo.")
            return 1
        sums = fr.freeze_checksums()
        sums.to_csv(sha_file, index=False)
        print(f"SHA-256 de {len(sums)} arquivos de outputs/freeze/ gravado em {sha_file}")
        return 0

    if not root.is_dir():
        log.error(f"{root} não existe: nenhuma execução por semente com --run-root {args.run_root}.")
        return 1
    in_reg_dir = reg_dir is not None and args.run_root == RUN_ROOT_DEFAULT

    if args.run_log_only:
        chain_csv = root / "cadeia.csv"
        if not chain_csv.exists():
            log.error(f"{chain_csv} não existe: a cadeia ainda não rodou nesta pasta.")
            return 1
        text = fr.build_run_log(pd.read_csv(chain_csv), root, f"outputs/metrics/{args.run_root}")
        out = (reg_dir if in_reg_dir else root) / "registro_execucoes.md"
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"registro das execuções: {out}")
        return 0

    seeds = list(args.seeds) if args.seeds else list(SEEDS_FIVE)
    n_boot = int(args.n_boot) if args.n_boot else int(BOOTSTRAP_ITERS)
    store = fr.RunStore(root, seeds=seeds)
    baseline = pd.read_csv(sha_file) if sha_file.exists() else None
    if baseline is None:
        log.warning(f"{sha_file.name} não encontrado: a conferência dos congelados não será feita.")

    res = fr.aggregate_all(store, n_boot=n_boot, freeze_baseline=baseline)
    out_dir = root / "agregado"
    written = fr.write_tables(res, out_dir)

    code = code_state()
    commits = sorted({str(c)[:10] for c in res["manifestos"].get("git_commit", [])})
    code_hashes = sorted({str(c)[:12] for c in res["manifestos"].get("codigo_sha256", [])
                          if isinstance(c, str) and c})
    report = fr.build_text_report(
        res, root_label=f"outputs/metrics/{args.run_root}",
        code_info={
            "Commit das execuções (manifestos)": ", ".join(commits) if commits else "sem manifestos",
            "Impressão do código das execuções (SHA-256, início)": ", ".join(code_hashes)
            if code_hashes else "sem registro",
            "Commit da agregação": str(code.get("git_commit"))[:10],
        },
    )
    if args.report_out:
        report_path = Path(args.report_out)
    elif in_reg_dir and set(seeds) == set(SEEDS_FIVE):
        report_path = reg_dir / "resultados_para_o_texto.md"
    else:
        report_path = out_dir / "resultados_para_o_texto.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8", newline="\n")

    conf = res["conferencias"]
    print(f"\n=== Agregação de {args.run_root}, sementes {seeds} ===")
    print(f"{len(written)} tabelas em {out_dir}")
    print(f"relatório: {report_path}")
    print(conf["resultado"].value_counts().to_string())
    failed = conf[conf["resultado"] == "FALHOU"]
    if len(failed):
        print("\nConferências que falharam:")
        print(failed.to_string(index=False, max_colwidth=110))

    if args.freeze:
        if res["n_falhas"]:
            log.error("há conferências que falharam; a cópia congelada NÃO foi feita.")
            return 1
        dest = fr.FREEZE_DIR / fr.FREEZE_DEST
        sums = fr.freeze_runs(root, dest, {
            "sementes": seeds, "n_boot": n_boot, "commits_das_execucoes": commits,
            **code, "ambiente": environment_info(),
        })
        print(f"cópia congelada: {dest} ({len(sums)} arquivos, SHA-256 em SHA256.csv)")

    return 0 if (res["n_falhas"] == 0 or args.allow_incomplete) else 1


if __name__ == "__main__":
    sys.exit(main())
