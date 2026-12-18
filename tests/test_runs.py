"""Execuções por semente de treinamento: pasta por semente, partição fixa,
impressões digitais, cache de textos e manifesto (`utils/runs.py`, `_pipeline.py`)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fakerecogna2.utils import io_utils
from fakerecogna2.utils import runs


@pytest.fixture
def run_subdir(tmp_path, monkeypatch):
    """Redireciona tabelas, figuras e cache para uma pasta temporária e, ao
    final, desfaz a subpasta de execução (os caches voltam aos arquivos reais,
    que não são escritos em nenhum momento)."""
    monkeypatch.setattr(io_utils, "TABLES_DIR", tmp_path / "metrics")
    monkeypatch.setattr(io_utils, "PLOTS_DIR", tmp_path / "figures")
    monkeypatch.setattr(io_utils, "_RESULTS_CACHE_DIR", tmp_path / "cache")
    yield tmp_path
    monkeypatch.undo()
    io_utils.set_run_subdir(None)


def _toy_df(n=200, seed=0):
    rng = np.random.RandomState(seed)
    lab = np.array([0, 1] * (n // 2))
    return pd.DataFrame({
        "text": [f"notícia número {i} com valor {rng.randint(0, 10**6)}" for i in range(n)],
        "label": lab,
        "label_enc": lab,
    })


# -- Pasta por semente ----------------------------------------------------------
def test_run_subdir_redirects_tables_and_cache(run_subdir):
    df = pd.DataFrame({"a": [1, 2]})
    io_utils.set_run_subdir("ensaio/seed_7")
    assert io_utils.get_run_subdir() == "ensaio/seed_7"
    p = io_utils.save_table(df, "tabela")
    assert p == run_subdir / "metrics" / "ensaio" / "seed_7" / "tabela.csv"
    assert p.exists()
    io_utils.RESULTS["modelo"] = {"F1": 0.5}
    cache = run_subdir / "cache" / "ensaio" / "seed_7" / "results.json"
    assert json.loads(cache.read_text(encoding="utf-8"))["modelo"]["F1"] == 0.5

    # Outra semente começa com o cache vazio e não enxerga a anterior.
    io_utils.set_run_subdir("ensaio/seed_42")
    assert "modelo" not in io_utils.RESULTS
    io_utils.set_run_subdir("ensaio/seed_7")
    assert io_utils.RESULTS["modelo"]["F1"] == 0.5


def test_run_subdir_none_restores_default_paths(run_subdir):
    io_utils.set_run_subdir("x/seed_1")
    io_utils.set_run_subdir(None)
    assert io_utils.get_run_subdir() is None
    assert io_utils.run_tables_dir() == run_subdir / "metrics"
    assert io_utils.run_plots_dir() == run_subdir / "figures"


# -- Semente do treinamento separada da semente da partição ----------------------
def test_train_seed_does_not_change_partition(run_subdir):
    import _pipeline
    from fakerecogna2.data import official_split_indices

    df = _toy_df()
    ref = None
    for s in (42, 7, 2024, 123, 999):
        ctx = _pipeline.setup_context(train_seed=s, run_root="ensaio")
        assert ctx.seed == 42, "a semente da partição não pode acompanhar --train-seed"
        assert _pipeline.train_seed_of(ctx) == s
        assert _pipeline.in_run_mode(ctx)
        assert io_utils.get_run_subdir() == f"ensaio/seed_{s}"
        idx = official_split_indices(df, seed=ctx.seed)
        if ref is None:
            ref = idx
        for a, b in zip(ref, idx):
            assert np.array_equal(a, b)


def test_train_seed_feeds_global_generators(run_subdir):
    import torch
    import _pipeline

    def draw(train_seed):
        _pipeline.setup_context(train_seed=train_seed, run_root="ensaio")
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    a, b, c = draw(7), draw(7), draw(123)
    assert a == b
    assert a != c


def test_train_seed_42_equals_legacy_path(run_subdir):
    """`--train-seed 42` deixa os geradores no mesmo estado de uma execução sem a opção."""
    import _pipeline

    _pipeline.setup_context()
    io_utils.set_run_subdir(None)
    legacy = runs.rng_state_digest()
    ctx = _pipeline.setup_context(train_seed=42, run_root="ensaio")
    assert runs.rng_state_digest() == legacy
    assert _pipeline.train_seed_of(ctx) == ctx.seed == 42


def test_without_train_seed_nothing_changes(run_subdir):
    import _pipeline

    ctx = _pipeline.setup_context()
    assert not _pipeline.in_run_mode(ctx)
    assert io_utils.get_run_subdir() is None
    assert _pipeline.train_seed_of(ctx) == ctx.seed
    man = _pipeline.RunManifest(ctx, "teste")
    assert not man.active
    man.hash_texts("x", ["a"])
    man.note("k", 1)
    assert man.finish(0) == 0
    assert not list((run_subdir / "metrics").glob("**/manifest_*.json"))


# -- Impressões digitais --------------------------------------------------------
def test_sha256_texts_is_order_and_boundary_sensitive():
    assert runs.sha256_texts(["ab", "c"]) != runs.sha256_texts(["a", "bc"])
    assert runs.sha256_texts(["a", "b"]) != runs.sha256_texts(["b", "a"])
    assert runs.sha256_texts(["a", "b"]) == runs.sha256_texts(("a", "b"))


def test_rng_state_digest_tracks_consumption():
    np.random.seed(0)
    random.seed(0)
    a = runs.rng_state_digest()
    assert runs.rng_state_digest() == a  # ler o estado não o altera
    np.random.rand()
    assert runs.rng_state_digest() != a


# -- Conferência da partição contra os congelados --------------------------------
def _freeze(tmp_path, df, idx):
    import hashlib

    part = runs.partition_labels(len(df), *idx)
    pd.DataFrame({"row_pos": np.arange(len(df)), "partition": part}).to_csv(
        tmp_path / "split_indices_official.csv", index=False)
    pd.DataFrame({
        "row_pos": np.arange(len(df)), "partition": part, "label": df["label"].values,
        "sha1": [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in df["text"]],
    }).to_csv(tmp_path / "dataset_fingerprint.csv", index=False)


def test_check_official_partition_ok_and_failures(tmp_path):
    from fakerecogna2.data import official_split_indices

    df = _toy_df()
    idx = official_split_indices(df, seed=42)
    _freeze(tmp_path, df, idx)
    res = runs.check_official_partition(df, *idx, freeze_dir=tmp_path)
    assert res == {"particao": "identica", "impressoes_digitais": "identicas"}

    # Outra semente de partição tem de ser recusada.
    with pytest.raises(RuntimeError, match="partição diferente"):
        runs.check_official_partition(df, *official_split_indices(df, seed=7), freeze_dir=tmp_path)

    # Um texto alterado tem de ser recusado.
    df2 = df.copy()
    df2.loc[3, "text"] = "texto trocado"
    with pytest.raises(RuntimeError, match="texto diferente"):
        runs.check_official_partition(df2, *idx, freeze_dir=tmp_path)


def test_check_official_partition_without_frozen_files(tmp_path):
    from fakerecogna2.data import official_split_indices

    df = _toy_df()
    res = runs.check_official_partition(df, *official_split_indices(df, seed=42),
                                        freeze_dir=tmp_path)
    assert res == {"particao": "nao_conferida", "impressoes_digitais": "nao_conferidas"}


# -- Cache de textos ------------------------------------------------------------
def test_cached_texts_roundtrip(tmp_path):
    calls = []

    def builder():
        calls.append(1)
        return {"textos": ["á", "b c"], "contagens": [1, 0]}

    key = {"param": 3, "sha": "abc"}
    p1, i1 = runs.cached_texts("teste", key, builder, cache_dir=tmp_path)
    p2, i2 = runs.cached_texts("teste", key, builder, cache_dir=tmp_path)
    assert p1 == p2 == {"textos": ["á", "b c"], "contagens": [1, 0]}
    assert (i1["origem"], i2["origem"]) == ("calculado", "cache")
    assert len(calls) == 1
    # Outra chave recalcula.
    runs.cached_texts("teste", {"param": 4, "sha": "abc"}, builder, cache_dir=tmp_path)
    assert len(calls) == 2


def test_cached_texts_not_saved_when_builder_consumes_rng(tmp_path):
    def builder():
        np.random.rand()
        return {"textos": ["x"]}

    _, info = runs.cached_texts("teste", {"k": 1}, builder, cache_dir=tmp_path)
    assert info["rng_neutro"] is False
    assert not list(tmp_path.glob("*.json.gz"))
    _, info2 = runs.cached_texts("teste", {"k": 1}, builder, cache_dir=tmp_path)
    assert info2["origem"] == "calculado"


# -- Manifesto ------------------------------------------------------------------
def test_run_manifest_records_run(run_subdir):
    import argparse
    import _pipeline

    ctx = _pipeline.setup_context(train_seed=7, run_root="ensaio")
    man = _pipeline.RunManifest(ctx, "99_teste", argparse.Namespace(epochs=3, train_seed=7))
    path = run_subdir / "metrics" / "ensaio" / "seed_7" / "manifest_99_teste.json"
    assert json.loads(path.read_text(encoding="utf-8"))["estado"] == "em_andamento"
    man.hash_texts("teste", ["a", "b"])
    man.note_rng("antes")
    man.note("epocas_rodadas", {"CNN": 9})
    assert man.finish(0) == 0
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["estado"] == "ok"
    assert d["semente_treinamento"] == 7 and d["semente_particao"] == 42
    assert d["argumentos"]["epochs"] == 3
    assert d["textos_sha256"]["teste"] == {"n": 2, "sha256": runs.sha256_texts(["a", "b"])}
    assert d["valores"]["epocas_rodadas"] == {"CNN": 9}
    assert "git_commit" in d and "ambiente" in d and "antes" in d["geradores"]
    assert len(d["codigo_sha256"]) == 64 and d["codigo_n_arquivos"] > 0


def test_seeds_five_in_config():
    from fakerecogna2.config import SEED, SEEDS_FIVE, SEEDS_MULTI

    assert SEEDS_FIVE == [42, 7, 2024, 123, 999]
    assert SEED == 42 and SEEDS_MULTI == [42, 7, 2024]


def test_code_fingerprint_tracks_training_code_only(tmp_path):
    """Muda com o código dos experimentos; ignora fim de linha e os arquivos da agregação."""
    files = ["scripts/24_x.py", "src/pkg/m.py", "configs/config.yaml", *runs.CODE_HASH_EXCLUDE]
    for rel in files:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"a = 1\nb = 2\n")
    base = runs.code_fingerprint(tmp_path, files)
    assert len(base["codigo_sha256"]) == 64
    assert base["codigo_n_arquivos"] == 3

    # fim de linha do Windows não muda a impressão
    (tmp_path / "src/pkg/m.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert runs.code_fingerprint(tmp_path, files) == base
    # arquivo que só faz a agregação não muda a impressão
    (tmp_path / runs.CODE_HASH_EXCLUDE[0]).write_bytes(b"outra coisa\n")
    assert runs.code_fingerprint(tmp_path, files) == base
    # código de experimento alterado muda
    (tmp_path / "scripts/24_x.py").write_bytes(b"a = 3\n")
    changed = runs.code_fingerprint(tmp_path, files)
    assert changed["codigo_sha256"] != base["codigo_sha256"]
    # arquivo novo ou ausente também muda
    assert runs.code_fingerprint(tmp_path, files + ["scripts/novo.py"])["codigo_sha256"] \
        != changed["codigo_sha256"]
