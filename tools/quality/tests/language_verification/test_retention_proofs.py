"""Production pass retention authenticates real tiny executions, not planted validator errors."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core.coverage_gate import (
    canonical_json_bytes,
    sha256_bytes,
    write_canonical_json,
)
from kamerton_quality.gate_registry import load_json_object
from kamerton_quality.language_verification import state

from tools.quality.tests.language_verification.retention_support import (
    SOURCE,
    commit_unrelated_source,
    observe_toolchain,
    produce,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_git as git


def test_should_retain_original_pass_when_real_inputs_runtime_and_artifacts_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real tiny clean Git source, ordinary test and SysMonitor collector producer.
    producer = produce(tmp_path, monkeypatch)
    # When: The production validator replays that producer against the same actual read set.
    retained = state.validate_pass(
        producer.root,
        producer.language.components,
        producer.language,
        producer.entry,
        producer.runtime,
    )
    # Then: Its genuine original collector survives without a fresh or relabeled execution.
    assert retained == (producer.part,)
    assert retained[0].attempt["attempt_id"] == "attempt-current"


def _document_mutation(entry: dict[str, object], damage: str) -> None:
    original = Path(cast(dict[str, str], entry["producer"])["path"])
    document = dict(load_json_object(original))
    if damage == "owner":
        document["language"] = "rust"
    elif damage == "commit":
        document["source_commit"] = "0" * 40
    elif damage == "after":
        after = cast(dict[str, object], document["after"])
        document["after"] = {**after, "environment_fingerprint": "sha256:" + "0" * 64}
    else:
        entry["coverage_parts"] = []
        document["part_ids"] = []
        document["parts_sha256"] = sha256_bytes(canonical_json_bytes([]))
    write_canonical_json(original, document)
    entry["producer"] = state.record_identity(original)


def test_should_keep_original_producer_when_only_an_unrelated_engine_source_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real canonical-language pass and its original source/collector records.
    producer = produce(tmp_path, monkeypatch)
    original = dict(producer.part.attempt)
    commit_unrelated_source(producer.root)
    # When: Real input selection, raw replay and unchanged floors validate the earlier pass.
    retained = state.validate_pass(
        producer.root,
        producer.language.components,
        producer.language,
        producer.entry,
        producer.runtime,
    )
    # Then: The collector keeps its actual earlier commit, never relabeled as current HEAD.
    assert retained[0].attempt == original
    assert original["source_commit"] != git(producer.root, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    "damage",
    (
        pytest.param("producer", id="producer-bytes"),
        pytest.param("log", id="ordinary-log-bytes"),
        pytest.param("part", id="collector-raw-bytes"),
        pytest.param("inputs", id="changed-consumed-source"),
        pytest.param("runtime", id="changed-toolchain-fingerprint"),
        pytest.param("owner", id="wrong-language"),
        pytest.param("commit", id="wrong-source-commit"),
        pytest.param("missing-part", id="missing-owning-collector"),
        pytest.param("unknown", id="unbound-image-identity"),
        pytest.param("after", id="different-actual-after-runtime"),
    ),
)
def test_should_rerun_language_when_a_real_producer_guard_is_violated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    # Given: Valid real captured evidence passes before exactly one eligibility fact changes.
    producer = produce(tmp_path, monkeypatch)
    assert state.validate_pass(
        producer.root,
        producer.language.components,
        producer.language,
        producer.entry,
        producer.runtime,
    )
    entry, runtime = dict(producer.entry), producer.runtime
    original = Path(cast(dict[str, str], entry["producer"])["path"])
    if damage in {"producer", "log", "part"}:
        path = (
            original
            if damage == "producer"
            else Path(cast(dict[str, str], entry["ordinary_log"])["path"])
            if damage == "log"
            else Path(producer.part.records["raw"])
        )
        path.write_bytes(path.read_bytes() + b" ")
    elif damage == "inputs":
        path = producer.root / SOURCE
        path.write_text(path.read_text() + "value += 1\n")
        git(producer.root, "add", SOURCE)
        git(
            producer.root,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "changed input",
        )
    elif damage == "runtime":
        producer.toolchain.write_text("fixture-tool-version-2")
        runtime = observe_toolchain(producer.toolchain)
    elif damage == "unknown":
        runtime = replace(runtime, unbound_inputs=("image identity unavailable",))
    else:
        _document_mutation(entry, damage)
    # When: Selection invokes the real guard, never a mocked validate_pass exception.
    kept, refused = state.select_passes(
        producer.root, (producer.language,), {"language_passes": {"python": entry}}, runtime
    )
    # Then: The changed producer cannot retain a successful language verdict.
    assert kept == {}
    assert refused["python"]
    expected = {
        "producer": "producer record changed",
        "log": "producer record changed",
        "part": "coverage part artifact differs",
        "inputs": "source or runtime inputs changed",
        "runtime": "source or runtime inputs changed",
        "owner": "original source tree or owner differs",
        "commit": "Git input is unavailable",
        "missing-part": "owning collector is missing",
        "unknown": "recorded runtime versions are unavailable",
        "after": "producer runtime changed",
    }
    assert expected[damage] in refused["python"]
