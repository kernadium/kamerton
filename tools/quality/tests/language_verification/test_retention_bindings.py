"""Independently reach every producer/input/owner/floor guard with real tiny executions."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_gate as gate
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_execution.coverage_execution_commands import default_coverage_paths
from kamerton_quality.gate_registry import RegistryError, load_json_object
from kamerton_quality.language_verification import capture, judgment, state

from tools.quality.tests.language_verification.retention_support import foreign_part, produce

_BINDING_ERROR = "language producer log, inputs or parts binding differs"


def _rebind_producer(entry: dict[str, object], changes: dict[str, object]) -> None:
    path = Path(cast(dict[str, str], entry["producer"])["path"])
    gate.write_canonical_json(path, {**load_json_object(path), **changes})
    entry["producer"] = state.record_identity(path)


@pytest.mark.parametrize(
    "field",
    (
        pytest.param("ordinary_log", id="rebound-real-log"),
        pytest.param("input_digests", id="producer-input-map-binding"),
        pytest.param("part_ids", id="producer-owning-part-list-binding"),
        pytest.param("parts_sha256", id="producer-complete-part-document-binding"),
    ),
)
def test_should_refuse_producer_binding_when_self_consistent_outer_records_are_rebound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: A real pass validates before a record is rebound without changing its actual bytes.
    producer = produce(tmp_path, monkeypatch)
    assert state.validate_pass(
        producer.root,
        producer.language.components,
        producer.language,
        producer.entry,
        producer.runtime,
    )
    entry = dict(producer.entry)
    if field == "ordinary_log":
        original = Path(cast(dict[str, str], entry[field])["path"])
        rebound = capture.copy_record(original, producer.root / "build/rebound-real.log")
        entry[field] = state.record_identity(rebound)
    elif field == "input_digests":
        entry[field] = {**cast(dict[str, str], entry[field]), "runtime": "0" * 64}
    else:
        _rebind_producer(entry, {field: ["tooling"] if field == "part_ids" else "0" * 64})
    before = copy.deepcopy(entry)
    # When: The real validator reaches the producer's complete binding, not a file-hash refusal.
    with pytest.raises(RegistryError, match="^" + re.escape(_BINDING_ERROR) + "$"):
        state.validate_pass(
            producer.root, producer.language.components, producer.language, entry, producer.runtime
        )
    # Then: The exact binding fails without silently repairing or replacing the candidate evidence.
    assert entry == before


def test_should_refuse_consumed_inputs_when_producer_and_entry_are_consistently_rebound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Valid raw/log/part bindings survive, but both producer and entry claim stale inputs.
    producer = produce(tmp_path, monkeypatch)
    entry = dict(producer.entry)
    rebound = {**cast(dict[str, str], entry["input_digests"]), "runtime": "0" * 64}
    entry["input_digests"] = rebound
    _rebind_producer(entry, {"input_digests": rebound})
    # When: Selection keeps unchanged source/runtime, then recomputes actual consumed bytes.
    with pytest.raises(RegistryError, match=r"^language consumed inputs changed$"):
        state.validate_pass(
            producer.root, producer.language.components, producer.language, entry, producer.runtime
        )
    # Then: Matching metadata cannot substitute for the actual current input closure.
    assert rebound != state.inputs(
        producer.root, producer.language.components, producer.language, producer.runtime
    )


def test_should_refuse_foreign_owning_part_when_both_actual_producers_have_equal_consumed_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Another real collector succeeds at a different commit with unchanged owning inputs.
    producer = produce(tmp_path, monkeypatch)
    part = foreign_part(producer, monkeypatch)
    assert reuse.validate_part(part, part.input_digests, root=producer.root)["status"] == "passed"
    entry = dict(producer.entry)
    parts = json.loads(gate.canonical_json_bytes([state.part_document(part)]))
    entry["coverage_parts"] = parts
    _rebind_producer(
        entry,
        {
            "part_ids": [part.part_id],
            "parts_sha256": gate.sha256_bytes(gate.canonical_json_bytes(parts)),
        },
    )
    # When: Rebound metadata/raw authentication reaches the ordinary-versus-owning producer guard.
    with pytest.raises(
        RegistryError, match=r"^language ordinary and owning coverage producers differ$"
    ):
        state.validate_pass(
            producer.root, producer.language.components, producer.language, entry, producer.runtime
        )
    # Then: The successful foreign part is not relabeled as the original ordinary producer.
    assert part.attempt["source_commit"] != producer.part.attempt["source_commit"]
    assert part.attempt["attempt_id"] == "attempt-foreign"


def test_should_refuse_pass_status_when_actual_owning_coverage_is_below_the_unchanged_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Genuine tiny IREE-scope tests pass but leave an actual production function unexecuted.
    producer = produce(tmp_path, monkeypatch, below_floor=True)
    assert (
        reuse.validate_part(producer.part, producer.part.input_digests, root=producer.root)[
            "status"
        ]
        == "passed"
    )
    decision = gate.load_coverage_decision(default_coverage_paths(producer.root))
    result = judgment.judge_language(producer.root, producer.language, (producer.part,), decision)
    assert result["status"] == "failed"
    # When: The pass validator judges the measured report rather than trusting passed test exits.
    with pytest.raises(RegistryError, match=r"^language current coverage floors do not pass$"):
        state.validate_pass(
            producer.root,
            producer.language.components,
            producer.language,
            producer.entry,
            producer.runtime,
        )
    # Then: The unchanged engine/component floor failure remains a refusal, not a retained pass.
    assert producer.part.projection["status"] == "passed" and result["status"] == "failed"
