"""Unit tests for lockfile-verified python_jax runtime resolution in exporter_bridge."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from kamerton_iree.engine.jax_exported.exporter_bridge import resolve_jax_python

_LOCK_REL = "requirements/python_jax-rocm-runtime.lock.txt"


def _make_runtime_dir(
    store: Path,
    name: str,
    *,
    record_name: str | None,
    lock_sha256: str | None,
) -> Path:
    runtime_dir = store / name
    (runtime_dir / "bin").mkdir(parents=True)
    python_path = runtime_dir / "bin/python"
    python_path.write_text("#!/bin/sh\n", encoding="utf-8")
    if record_name is not None:
        lock_inputs = {_LOCK_REL: lock_sha256} if lock_sha256 is not None else {}
        (runtime_dir / record_name).write_text(
            json.dumps({"kind": "python-runtime", "lock_inputs": lock_inputs}),
            encoding="utf-8",
        )
    return python_path


def _write_source_root(base: Path, lock_text: bytes) -> tuple[Path, str]:
    source_root = base / "repo"
    lock_path = source_root / _LOCK_REL
    lock_path.parent.mkdir(parents=True)
    lock_path.write_bytes(lock_text)
    return source_root, hashlib.sha256(lock_text).hexdigest()


@pytest.mark.parametrize(
    "record_name",
    [
        pytest.param("kamerton-shared-tool.json", id="shared-tool-record"),
        pytest.param(".kamerton-tool-record.json", id="kamerton-tool-record"),
    ],
)
def test_should_select_matching_pinned_jax_runtime_when_outdated_siblings_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_name: str,
) -> None:
    # Given: a sibling store with an earlier-sorted mismatched runtime beside a matching runtime.
    source_root, expected_digest = _write_source_root(tmp_path, b"jax==0.9.1\n")
    store = tmp_path / "python-runtime"
    iree_prefix = store / "1111_iree"
    iree_prefix.mkdir(parents=True)
    _make_runtime_dir(store, "0000_outdated", record_name=record_name, lock_sha256="0" * 64)
    expected_python = _make_runtime_dir(
        store, "ffff_current", record_name=record_name, lock_sha256=expected_digest
    )
    monkeypatch.delenv("KAMERTON_JAX_PYTHON", raising=False)
    monkeypatch.setattr(sys, "prefix", str(iree_prefix))
    # When: resolving the pinned python_jax interpreter from the sibling store.
    resolved = resolve_jax_python(source_root)
    # Then: the mismatched sibling is skipped and the exact lockfile-matched python is selected.
    assert resolved == expected_python


@pytest.mark.parametrize(
    ("record_name", "lock_sha256"),
    [
        pytest.param("kamerton-shared-tool.json", "f" * 64, id="mismatched-lock-digest"),
        pytest.param(None, None, id="missing-record-file"),
    ],
)
def test_should_refuse_resolution_when_siblings_lack_matching_lockfile_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_name: str | None,
    lock_sha256: str | None,
) -> None:
    # Given: a sibling store containing only a mismatched-digest or unrecorded runtime.
    source_root, _digest = _write_source_root(tmp_path, b"jax==0.9.1\n")
    store = tmp_path / "python-runtime"
    iree_prefix = store / "1111_iree"
    iree_prefix.mkdir(parents=True)
    _make_runtime_dir(store, "0000_candidate", record_name=record_name, lock_sha256=lock_sha256)
    monkeypatch.delenv("KAMERTON_JAX_PYTHON", raising=False)
    monkeypatch.setattr(sys, "prefix", str(iree_prefix))
    # When: attempting to resolve the pinned python_jax interpreter without env or staged build.
    with pytest.raises(RuntimeError) as caught:
        resolve_jax_python(source_root)
    # Then: resolution fails closed instead of running an unverified interpreter.
    assert "pinned python_jax interpreter is absent" in str(caught.value)


def test_should_verify_lock_digest_for_override_and_staged_runtimes_when_resolving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: matching and stale override and staged build/quality/python_jax/runtime interpreters.
    source_root, expected_digest = _write_source_root(tmp_path, b"jax==0.9.1\n")
    staged_parent = source_root / "build/quality/python_jax"
    staged_bad = _make_runtime_dir(
        staged_parent, "runtime", record_name="kamerton-shared-tool.json", lock_sha256="0" * 64
    )
    override_good = _make_runtime_dir(
        tmp_path,
        "override_ok",
        record_name=".kamerton-tool-record.json",
        lock_sha256=expected_digest,
    )
    override_other = override_good.parent / "not_python"
    override_other.write_text("#!/bin/sh\n", encoding="utf-8")
    override_bad = _make_runtime_dir(
        tmp_path, "override_bad", record_name=".kamerton-tool-record.json", lock_sha256="1" * 64
    )
    empty_store = tmp_path / "empty_store/iree"
    empty_store.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(empty_store))
    # When: resolving matching, non-python, and stale override plus stale and matching staged.
    monkeypatch.setenv("KAMERTON_JAX_PYTHON", str(override_good))
    resolved_override = resolve_jax_python(source_root)
    monkeypatch.setenv("KAMERTON_JAX_PYTHON", str(override_other))
    with pytest.raises(RuntimeError, match="must point to a runtime bin/python executable"):
        resolve_jax_python(source_root)
    monkeypatch.setenv("KAMERTON_JAX_PYTHON", str(override_bad))
    with pytest.raises(RuntimeError, match="failed lockfile verification"):
        resolve_jax_python(source_root)
    monkeypatch.delenv("KAMERTON_JAX_PYTHON", raising=False)
    with pytest.raises(RuntimeError, match="pinned python_jax interpreter is absent"):
        resolve_jax_python(source_root)
    (staged_bad.parent.parent / "kamerton-shared-tool.json").write_text(
        json.dumps({"kind": "python-runtime", "lock_inputs": {_LOCK_REL: expected_digest}}),
        encoding="utf-8",
    )
    resolved_staged = resolve_jax_python(source_root)
    # Then: override and staged choices both pass only when their lockfile digests match.
    assert resolved_override == override_good
    assert resolved_staged == staged_bad
