"""Apoio às execuções por semente de treinamento (opção `--train-seed`).

Numa execução por semente só o sorteio do treinamento muda: a partição dos
dados continua definida pela semente do `config.yaml` (42), e os textos de
cada condição experimental têm de ser idênticos em todas as execuções. Este
módulo reúne o que prova isso em cada execução:

- `sha256_texts`: impressão digital de uma lista de textos;
- `rng_state_digest`: impressão digital do estado dos geradores de CPU
  (random, numpy, torch), para comparar o caminho de duas execuções;
- `check_official_partition`: compara partição, textos e rótulos com os
  arquivos congelados em `outputs/freeze/`;
- `cached_texts`: grava uma vez os textos de preparação cara (resumo por
  TextRank, mascaramento de entidades) e os reutiliza;
- `RunManifest`: registro em JSON de uma execução (semente, commit, ambiente,
  conferências, impressões digitais, horários).

Nada aqui é usado quando o script roda sem `--train-seed`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, PROJECT_ROOT
from .io_utils import _RESULTS_CACHE_DIR, _json_default, get_run_subdir, run_tables_dir
from .logging_utils import get_logger

FREEZE_DIR: Path = ARTIFACTS_DIR / "freeze"
TEXT_CACHE_DIR: Path = _RESULTS_CACHE_DIR / "textos"


# -- Nomes dos classificadores nas predições por notícia ------------------------
# Nome usado nas tabelas -> sufixo das colunas `pred_<sufixo>` e
# `prob_fake_<sufixo>` dos arquivos de predições do desempenho em distribuição.
IID_CLASSIFIER_SLUGS: dict[str, str] = {
    "TFIDF+LogReg": "tfidf_logreg",
    "TFIDF+SVM": "tfidf_svm",
    "TFIDF+MLP": "tfidf_mlp",
    "BERT[CLS]+LogReg": "cls_logreg",
    "BERT[CLS]+SVM": "cls_svm",
    "BERT[CLS]+MLP": "cls_mlp",
    "CNN": "cnn",
    "LSTM": "lstm",
    "ConvLSTM": "convlstm",
    "Ens2 (CNN+LSTM)": "ens2",
    "Ens3 (CNN+LSTM+ConvLSTM)": "ens3",
    "WEns2": "wens2",
    "WEns3": "wens3",
    "BERTimbau FT": "bert_ft",
    "PLM: bert-large-portuguese-cased": "plm_bert_large",
    "PLM: xlm-roberta-base": "plm_xlm_r",
    "PLM: mdeberta-v3-base": "plm_mdeberta",
}


def classifier_slug(name: str) -> str:
    """Sufixo de coluna de um classificador (os ensembles ponderados perdem os pesos do nome)."""
    import re

    if name.startswith("WEns2"):
        return "wens2"
    if name.startswith("WEns3"):
        return "wens3"
    if name in IID_CLASSIFIER_SLUGS:
        return IID_CLASSIFIER_SLUGS[name]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# -- Impressões digitais --------------------------------------------------------
def sha256_texts(texts: Iterable[Any]) -> str:
    """SHA-256 de uma sequência de textos (sensível à ordem e aos limites)."""
    h = hashlib.sha256()
    for t in texts:
        b = str(t).encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def sha256_array(values: Any) -> str:
    """SHA-256 de um vetor numérico (rótulos, índices), como inteiros de 64 bits."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values), dtype=np.int64).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rng_state_digest() -> str:
    """Impressão digital do estado dos geradores de CPU (random, numpy, torch).

    Ler o estado não o altera. O gerador da GPU fica de fora de propósito:
    os pesos iniciais e a ordem dos lotes vêm dos geradores de CPU, e as
    funções de treinamento semeiam a GPU logo antes de treinar.
    """
    import random

    h = hashlib.sha256()
    h.update(repr(random.getstate()).encode())
    st = np.random.get_state()
    h.update(str(st[0]).encode())
    h.update(np.asarray(st[1]).tobytes())
    h.update(repr(tuple(st[2:])).encode())
    try:
        import torch

        h.update(torch.get_rng_state().numpy().tobytes())
    except ImportError:  # pragma: no cover
        pass
    return h.hexdigest()[:16]


# -- Partição oficial -----------------------------------------------------------
def partition_labels(n: int, idx_tr, idx_vl, idx_te) -> np.ndarray:
    """Vetor de tamanho `n` com 'train' / 'val' / 'test' em cada posição."""
    part = np.full(n, "", dtype=object)
    part[np.asarray(idx_tr)] = "train"
    part[np.asarray(idx_vl)] = "val"
    part[np.asarray(idx_te)] = "test"
    return part


def check_official_partition(
    df: pd.DataFrame,
    idx_tr,
    idx_vl,
    idx_te,
    freeze_dir: Path | None = None,
    text_col: str = "text",
    label_col: str = "label",
) -> dict[str, str]:
    """Compara a partição e o corpus com os arquivos congelados.

    Levanta `RuntimeError` se a partição, os textos ou os rótulos diferirem
    dos congelados. Se um arquivo congelado não existir, a conferência
    correspondente fica registrada como não feita.
    """
    freeze_dir = FREEZE_DIR if freeze_dir is None else Path(freeze_dir)
    out = {"particao": "nao_conferida", "impressoes_digitais": "nao_conferidas"}
    part = partition_labels(len(df), idx_tr, idx_vl, idx_te)
    if (part == "").any():
        raise RuntimeError("partição incompleta: há notícias fora de treino, validação e teste")

    f_idx = freeze_dir / "split_indices_official.csv"
    if f_idx.exists():
        fr = pd.read_csv(f_idx)
        if len(fr) != len(df):
            raise RuntimeError(
                f"partição: {len(df)} notícias agora, {len(fr)} no arquivo congelado ({f_idx.name})"
            )
        n_dif = int((fr["partition"].astype(str).to_numpy() != part.astype(str)).sum())
        if n_dif:
            raise RuntimeError(
                f"partição diferente da congelada em {n_dif} notícias ({f_idx.name})"
            )
        out["particao"] = "identica"

    f_fp = freeze_dir / "dataset_fingerprint.csv"
    if f_fp.exists():
        fp = pd.read_csv(f_fp)
        if len(fp) != len(df):
            raise RuntimeError(
                f"corpus: {len(df)} notícias agora, {len(fp)} no arquivo congelado ({f_fp.name})"
            )
        sha1s = np.array(
            [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in df[text_col].astype(str)]
        )
        n_dif = int((fp["sha1"].astype(str).to_numpy() != sha1s).sum())
        if n_dif:
            raise RuntimeError(
                f"texto diferente do congelado em {n_dif} notícias ({f_fp.name})"
            )
        if label_col in df.columns and "label" in fp.columns:
            n_lab = int(
                (fp["label"].astype(str).to_numpy() != df[label_col].astype(str).to_numpy()).sum()
            )
            if n_lab:
                raise RuntimeError(
                    f"rótulo diferente do congelado em {n_lab} notícias ({f_fp.name})"
                )
        out["impressoes_digitais"] = "identicas"
    return out


# -- Cache de textos de preparação cara ----------------------------------------
def cached_texts(
    name: str,
    key_parts: dict[str, Any],
    builder: Callable[[], dict[str, Any]],
    cache_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calcula `builder()` uma vez e reutiliza o resultado nas execuções seguintes.

    O resultado (dicionário serializável em JSON) é gravado em
    `outputs/.cache/textos/<name>_<chave>.json.gz`, com a chave derivada de
    `key_parts` (parâmetros e impressão digital dos textos de entrada).

    O arquivo só é gravado se `builder` não consumir os geradores globais de
    números aleatórios: o estado é comparado antes e depois. Assim, ler do
    cache deixa os geradores no mesmo estado que recalcular, e o treinamento
    que vem depois segue o mesmo caminho nos dois casos.

    Returns:
        (resultado, info), com `info` = origem ("cache" ou "calculado"),
        arquivo, chave e se a preparação deixou os geradores intactos.
    """
    log = get_logger()
    cache_dir = TEXT_CACHE_DIR if cache_dir is None else Path(cache_dir)
    key = hashlib.sha256(
        json.dumps(key_parts, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:16]
    path = cache_dir / f"{name}_{key}.json.gz"
    info: dict[str, Any] = {"nome": name, "chave": key, "arquivo": path.name}

    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            stored = json.load(f)
        if stored.get("key_parts") == json.loads(
            json.dumps(key_parts, sort_keys=True, ensure_ascii=False, default=str)
        ):
            log.info(f"[cache de textos] {name}: lido de {path.name}")
            info.update(origem="cache", rng_neutro=True)
            return stored["payload"], info
        log.warning(f"[cache de textos] {name}: chave não confere em {path.name}; recalculando")

    antes = rng_state_digest()
    payload = builder()
    neutro = rng_state_digest() == antes
    info.update(origem="calculado", rng_neutro=bool(neutro))
    if not neutro:
        log.warning(
            f"[cache de textos] {name}: a preparação consumiu os geradores de números "
            "aleatórios; o resultado NÃO foi gravado, para as execuções seguintes "
            "seguirem o mesmo caminho."
        )
        return payload, info

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(
            {"key_parts": key_parts, "payload": payload},
            f, ensure_ascii=True, sort_keys=True, default=_json_default,
        )
    tmp.replace(path)
    log.info(f"[cache de textos] {name}: gravado em {path.name}")
    # Devolve o que foi gravado (listas e tipos do JSON), como na leitura.
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)["payload"], info


# -- Manifesto de execução ------------------------------------------------------
def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001 — registro, não interrompe a execução
        return f"indisponivel ({type(e).__name__})"


# Arquivos que só fazem a agregação e a cadeia: podem mudar entre duas execuções
# sem mudar nada do que foi treinado, e por isso ficam fora da impressão do código.
CODE_HASH_EXCLUDE = (
    "scripts/34_aggregate_five_runs.py",
    "scripts/run_cinco_execucoes.ps1",
    # Grupo 3 das conferências (dez/2026): cadeia e agregação da explicabilidade.
    # A lista das cem notícias (configs/xai_targets_100.csv) fica na impressão.
    "scripts/run_grupo3.ps1",
    "scripts/40_xai_hundred.py",
    "src/fakerecogna2/reports/xai_hundred.py",
    "src/fakerecogna2/reports/five_runs.py",
    "src/fakerecogna2/statistics/multirun.py",
)


def code_fingerprint(root: Path | None = None, files: Sequence[str] | None = None) -> dict[str, Any]:
    """SHA-256 do código que roda os experimentos (`scripts/`, `src/`, `configs/`).

    Lê os arquivos rastreados pelo git como estão no disco, com o fim de linha
    normalizado, e deixa de fora os de `CODE_HASH_EXCLUDE`. O commit muda com
    qualquer registro em `docs/`; esta impressão só muda quando o código muda,
    e é ela que a agregação compara entre as execuções.

    Args:
        root: raiz do repositório (padrão: a do projeto).
        files: caminhos relativos a usar no lugar da lista do git (testes).
    """
    root = Path(root) if root is not None else PROJECT_ROOT
    if files is None:
        listing = _git("ls-files", "-z", "--", "scripts", "src", "configs")
        if listing.startswith("indisponivel"):
            return {"codigo_sha256": listing, "codigo_n_arquivos": 0}
        files = [p for p in listing.split("\0") if p.strip()]
    paths = sorted({str(p).replace("\\", "/") for p in files} - set(CODE_HASH_EXCLUDE))
    h = hashlib.sha256()
    for rel in paths:
        h.update(rel.encode("utf-8") + b"\0")
        try:
            content = (root / rel).read_bytes().replace(b"\r\n", b"\n")
            h.update(hashlib.sha256(content).digest())
        except OSError:
            h.update(b"<ausente>")
    return {"codigo_sha256": h.hexdigest(), "codigo_n_arquivos": len(paths)}


def code_state() -> dict[str, Any]:
    """Commit atual, arquivos de código com alteração não registrada e impressão do código."""
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "scripts", "src", "configs")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "codigo_alterado_sem_commit": [ln.strip() for ln in dirty.splitlines() if ln.strip()]
        if not dirty.startswith("indisponivel") else dirty,
        **code_fingerprint(),
    }


def environment_info() -> dict[str, Any]:
    import sklearn

    env: dict[str, Any] = {
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_disponivel"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["placa"] = torch.cuda.get_device_name(0)
            env["cudnn"] = torch.backends.cudnn.version()
    except ImportError:  # pragma: no cover
        pass
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except ImportError:  # pragma: no cover
        pass
    return env


class RunManifest:
    """Registro de uma execução por semente (um JSON por script e por semente).

    Inativo (todos os métodos sem efeito) quando o script roda sem
    `--train-seed`. Ativo, grava `manifest_<script>.json` na pasta da
    execução: no início com estado "em_andamento" e, em `finish`, com
    "ok" ou "falhou". A cadeia de execuções usa o estado "ok" para pular
    o que já terminou.
    """

    def __init__(self, ctx, script: str, args: Any = None, part: str | None = None,
                 active: bool | None = None):
        # `active=True` liga o registro sem --train-seed (scripts que gravam
        # numa subpasta própria, como a validação cruzada).
        self.active = ("train_seed" in ctx.extras) if active is None else bool(active)
        self.ctx = ctx
        self._t0 = time.time()
        if not self.active:
            return
        name = script if part is None else f"{script}_{part}"
        self.path = run_tables_dir() / f"manifest_{name}.json"
        self.data: dict[str, Any] = {
            "script": script,
            "parte": part,
            "estado": "em_andamento",
            "semente_treinamento": int(ctx.extras.get("train_seed", ctx.seed)),
            "semente_particao": int(ctx.seed),
            "pasta_execucao": get_run_subdir(),
            "argumentos": dict(vars(args)) if args is not None else {},
            "inicio": datetime.now().isoformat(timespec="seconds"),
            **code_state(),
            "ambiente": environment_info(),
            "conferencias": {},
            "textos_sha256": {},
            "geradores": {},
            "valores": {},
        }
        self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def check_partition(self, df: pd.DataFrame, idx_tr, idx_vl, idx_te) -> None:
        """Confere a partição contra os congelados; interrompe se divergir."""
        if not self.active:
            return
        res = check_official_partition(df, idx_tr, idx_vl, idx_te)
        self.data["conferencias"].update(res)
        self.data["conferencias"]["n_treino_validacao_teste"] = [
            int(len(idx_tr)), int(len(idx_vl)), int(len(idx_te))
        ]
        get_logger().info(f"[execução] partição: {res}")
        self._write()

    def hash_texts(self, name: str, texts: Iterable[Any]) -> None:
        """Registra o SHA-256 de um conjunto de textos (ex.: 'teste_mascarado')."""
        if not self.active:
            return
        texts = list(texts)
        self.data["textos_sha256"][name] = {"n": len(texts), "sha256": sha256_texts(texts)}

    def hash_labels(self, name: str, values: Any) -> None:
        if not self.active:
            return
        self.data["textos_sha256"][name] = {"n": int(len(values)), "sha256": sha256_array(values)}

    def note_rng(self, label: str) -> None:
        """Registra a impressão digital dos geradores de CPU neste ponto."""
        if not self.active:
            return
        self.data["geradores"][label] = rng_state_digest()

    def note(self, key: str, value: Any) -> None:
        if not self.active:
            return
        self.data["valores"][key] = value
        self._write()

    def finish(self, code: int = 0) -> int:
        """Fecha o registro. Devolve `code`, para uso em `return man.finish(0)`."""
        if not self.active:
            return code
        self.data["estado"] = "ok" if code == 0 else "falhou"
        self.data["codigo_de_saida"] = int(code)
        self.data["fim"] = datetime.now().isoformat(timespec="seconds")
        self.data["duracao_min"] = round((time.time() - self._t0) / 60.0, 2)
        self._write()
        return code


__all__ = [
    "IID_CLASSIFIER_SLUGS",
    "classifier_slug",
    "FREEZE_DIR",
    "TEXT_CACHE_DIR",
    "sha256_texts",
    "sha256_array",
    "sha256_file",
    "rng_state_digest",
    "partition_labels",
    "check_official_partition",
    "cached_texts",
    "CODE_HASH_EXCLUDE",
    "code_fingerprint",
    "code_state",
    "environment_info",
    "RunManifest",
]
