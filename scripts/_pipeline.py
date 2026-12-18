"""Helpers compartilhados pelos scripts numerados.

Centraliza o setup (`ExperimentContext`, dirs, seeds, logger) e a pré-fase
do pipeline (data → preprocessing → features) que praticamente todo script
precisa antes da sua etapa específica.

Uso típico em um script::

    from _pipeline import prepare_through_features

    ctx = prepare_through_features()              # data + preproc + embeddings + TF-IDF
    # ...etapa específica usando ctx...

Para etapas que NÃO precisam de embeddings BERT (ex.: log-odds só),
use a versão mais leve::

    from _pipeline import prepare_through_preprocessing

    ctx = prepare_through_preprocessing()

Execuções por semente (cinco execuções)
---------------------------------------
Com `--train-seed S` (ver `add_run_args`), só o sorteio do treinamento muda:

- `ctx.seed` continua sendo a semente da PARTIÇÃO (42, do `config.yaml`) e é
  a que vai para `official_split_indices`, `build_conditions` e afins;
- a semente do TREINAMENTO fica em `ctx.extras["train_seed"]` (leia com
  `train_seed_of(ctx)`) e alimenta os geradores globais desde o início do
  processo, na mesma posição em que a semente 42 entra hoje. Assim,
  `--train-seed 42` segue exatamente o caminho de uma execução sem a opção;
- tabelas, figuras, predições e o cache de resultados vão para
  `outputs/<pasta>/<run-root>/seed_S/`, sem tocar nos arquivos de nome fixo.

Sem `--train-seed`, tudo se comporta como antes.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fakerecogna2 import ExperimentContext
from fakerecogna2.config import BATCH_SIZE, ensure_dirs
from fakerecogna2.data import run_pipeline as data_pipeline
from fakerecogna2.features import (
    EmbeddingExtractor,
    extract_all_embeddings,
    fit_tfidf,
    make_loaders,
)
from fakerecogna2.preprocessing import run_pipeline as preprocessing_pipeline
from fakerecogna2.utils import get_logger, run_tables_dir, set_global_seeds, set_run_subdir
from fakerecogna2.utils.runs import RunManifest, cached_texts, rng_state_digest

RUN_ROOT_DEFAULT = "cinco_execucoes"


def add_run_args(parser) -> None:
    """Acrescenta ao `argparse` as opções das execuções por semente."""
    g = parser.add_argument_group("execuções por semente")
    g.add_argument(
        "--train-seed", type=int, default=None,
        help="semente do TREINAMENTO desta execução; a partição continua na semente "
             "do config (42). Com esta opção, as saídas vão para "
             "outputs/metrics/<run-root>/seed_<S>/ e nada de nome fixo é sobrescrito.",
    )
    g.add_argument(
        "--run-root", default=RUN_ROOT_DEFAULT,
        help=f"pasta-raiz das execuções por semente (default: {RUN_ROOT_DEFAULT})",
    )


def setup_context(
    seed: int | None = None,
    train_seed: int | None = None,
    run_root: str = RUN_ROOT_DEFAULT,
) -> ExperimentContext:
    """Cria contexto + dirs + seeds + logger.

    Args:
        seed: semente da partição (default: a do config). Sem `train_seed`,
            é também a semente do treinamento, como sempre foi.
        train_seed: semente do treinamento de uma execução por semente.
            Alimenta os geradores globais no lugar de `ctx.seed` e redireciona
            as saídas para a pasta da execução.
        run_root: pasta-raiz das execuções por semente.
    """
    ensure_dirs()
    ctx = ExperimentContext()
    if seed is not None:
        ctx.seed = seed
    if train_seed is not None:
        train_seed = int(train_seed)
        set_run_subdir(f"{run_root}/seed_{train_seed}")
        ctx.extras["train_seed"] = train_seed
        ctx.extras["run_root"] = run_root
        set_global_seeds(train_seed)
    else:
        set_global_seeds(ctx.seed)
    log = get_logger()
    log.info(f"seed={ctx.seed} device={ctx.device} max_seq_len={ctx.max_seq_len}")
    if train_seed is not None:
        log.info(
            f"[execução] semente do treinamento={train_seed}; semente da partição={ctx.seed}; "
            f"saídas em {run_tables_dir()}"
        )
    return ctx


def train_seed_of(ctx: ExperimentContext) -> int:
    """Semente do treinamento: a de `--train-seed` ou, sem ela, `ctx.seed`."""
    return int(ctx.extras.get("train_seed", ctx.seed))


def in_run_mode(ctx: ExperimentContext) -> bool:
    """True quando o script roda como execução por semente (`--train-seed`)."""
    return "train_seed" in ctx.extras


def run_pred_dir() -> Path:
    """Pasta das predições por notícia (dentro da pasta da execução, se houver)."""
    d = run_tables_dir() / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_models_dir(ctx: ExperimentContext) -> Path:
    """Pasta dos classificadores gravados: `outputs/models[/<run-root>]`."""
    d = ROOT / "outputs" / "models"
    if in_run_mode(ctx):
        d = d / ctx.extras.get("run_root", RUN_ROOT_DEFAULT)
    d.mkdir(parents=True, exist_ok=True)
    return d


def prepare_through_data(
    seed: int | None = None,
    do_integrity_checks: bool = False,
    do_extrativa: bool = False,
    do_ner: bool = False,
    do_fakebr: bool = False,
    train_seed: int | None = None,
    run_root: str = RUN_ROOT_DEFAULT,
) -> ExperimentContext:
    """setup + data pipeline."""
    ctx = setup_context(seed=seed, train_seed=train_seed, run_root=run_root)
    data_pipeline(
        ctx,
        do_integrity_checks=do_integrity_checks,
        do_extrativa=do_extrativa,
        do_ner=do_ner,
        do_fakebr=do_fakebr,
    )
    return ctx


def prepare_through_preprocessing(
    seed: int | None = None,
    method: str = "base",
    **data_kwargs,
) -> ExperimentContext:
    """data + preprocessing."""
    ctx = prepare_through_data(seed=seed, **data_kwargs)
    preprocessing_pipeline(ctx, method=method)
    return ctx


def prepare_through_features(
    seed: int | None = None,
    extract_embeddings: bool = True,
    fit_tfidf_vec: bool = True,
    batch_size: int = BATCH_SIZE,
    **data_kwargs,
) -> ExperimentContext:
    """data + preprocessing + features (embeddings BERT + TF-IDF + loaders).

    Popula em ``ctx``:
      ``tokenizer``, ``bert_model``, ``token_train/val/test``, ``cls_train/val/test``,
      ``tfidf_vectorizer``, ``X_train/val/test_tfidf``, ``extras['loaders']``,
      ``extras['embed_dim']``.
    """
    ctx = prepare_through_preprocessing(seed=seed, **data_kwargs)

    if extract_embeddings:
        extractor = EmbeddingExtractor(
            device=ctx.device, max_seq_len=ctx.max_seq_len
        )
        ctx.tokenizer = extractor.tokenizer
        ctx.bert_model = extractor.model
        ctx.extras["embedding_extractor"] = extractor
        ctx.extras["embed_dim"] = extractor.embed_dim

        embs = extract_all_embeddings(
            extractor, ctx.X_train_text, ctx.X_val_text, ctx.X_test_text
        )
        for k, v in embs.items():
            setattr(ctx, k, v)

        ctx.extras["loaders"] = make_loaders(
            ctx.token_train, ctx.token_val, ctx.token_test,
            ctx.y_train, ctx.y_val, ctx.y_test,
            batch_size=batch_size,
        )

    if fit_tfidf_vec:
        ctx.tfidf_vectorizer = fit_tfidf(ctx.X_train_text)
        ctx.X_train_tfidf = ctx.tfidf_vectorizer.transform(ctx.X_train_text)
        ctx.X_val_tfidf = ctx.tfidf_vectorizer.transform(ctx.X_val_text)
        ctx.X_test_tfidf = ctx.tfidf_vectorizer.transform(ctx.X_test_text)

    return ctx


def exit_hard(code: int = 0) -> None:
    """Encerra o processo sem o teardown do interpretador.

    No Windows, a liberação de objetos CUDA/torch no encerramento pode abortar
    o processo com 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN) depois de todo o
    trabalho concluído, sobretudo com stdout redirecionado (cadeias noturnas).
    Chamar isto no `__main__` preserva o código de saída real do script.
    """
    import os
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(int(code))


__all__ = [
    "RUN_ROOT_DEFAULT",
    "add_run_args",
    "setup_context",
    "train_seed_of",
    "in_run_mode",
    "run_pred_dir",
    "run_models_dir",
    "RunManifest",
    "cached_texts",
    "rng_state_digest",
    "exit_hard",
    "prepare_through_data",
    "prepare_through_preprocessing",
    "prepare_through_features",
]
