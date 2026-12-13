"""Aggregate document admission, derived from the retained network2 failure shape."""

from __future__ import annotations

import hashlib
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from benchmark_measurement_support import synthetic_sample
from kamerton_benchmark import json_structure
from kamerton_benchmark.adaptive.adaptive_budget import publication_projection
from kamerton_benchmark.adaptive.adaptive_checkpoints import attempt_heads
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_ARRAY_ITEMS,
    MAXIMUM_JSON_BYTES,
    MAXIMUM_JSON_DEPTH,
    MAXIMUM_JSON_NODES,
    MAXIMUM_JSON_STRING_CHARACTERS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    document_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_replay
from kamerton_benchmark.storage.capability_payloads import verify_capability_payloads
from kamerton_benchmark.storage.store import FileStore

_SHAPE = Path(__file__).parents[1] / "fixtures/benchmark_network2_aggregate_shape.json"
_INTERVAL_COUNT = 8
_REQUEST_NODE_BUDGET = 100_000
_AGGREGATE_NODE_BUDGET = 16_777_216
_JOINED_WARMUP_COUNT = 4098
_JAX_ROSTER_BYTE_COUNT = 1_921_078


def _observations() -> JsonObject:
    fixture = load_json(_SHAPE, "TEST_ONLY retained structural templates")

    def sample(position: JsonObject, count: int) -> JsonObject:
        value = deepcopy(require_object(fixture["sample"], "sample shape"))
        value.update(position, duration_ns=count * 1000)
        return value

    def interval_set(stage: str, count: int, total: int) -> list[JsonValue]:
        return [
            {
                "ordinal": idx,
                "before": deepcopy(require_object(fixture["boundary"], "boundary shape")),
                "after": deepcopy(require_object(fixture["boundary"], "boundary shape")),
                "sample": sample({"stage": stage, "ordinal": idx}, count),
            }
            for idx in range(total)
        ]

    calibrations = interval_set("calibration", 16, 80)
    intervals = interval_set("score", 32, _INTERVAL_COUNT)
    return {
        "forward_session": {
            "outcome": "scored",
            "scored_set_started": True,
            "calibrations": calibrations,
            "intervals": intervals,
        },
    }


@pytest.fixture(scope="module")
def observations() -> JsonObject:
    return _observations()


def test_should_round_trip_real_failure_shape_when_aggregate_profile_is_explicit(
    tmp_path: Path,
    observations: JsonObject,
) -> None:
    # Given: real producer field/array shapes exceeding the strict 100000-node limit.
    metadata = require_object(observations["forward_session"], "forward_session")
    assert len(require_array(metadata["intervals"], "intervals")) == _INTERVAL_COUNT
    report: JsonObject = {
        "forward_session": metadata,
        "scored_observations": metadata["intervals"],
    }
    manifest: JsonObject = {"files": [], "file_count": 0}
    with closing(FileStore(tmp_path / "state")) as store:
        # When: the actual final-publication reservation admits all documents before writing.
        documents, _files, _bytes = publication_projection(
            store.root, observations, report, manifest
        )
        for name, payload in documents.items():
            store.create_once_bytes(store.root / name, payload)
        # Then: aggregate readers accept both >100000-node shapes, but request readers do not.
        for name in ("raw.json", "report.json"):
            payload = (store.root / name).read_bytes()
            assert len(payload) < MAXIMUM_JSON_BYTES
            with pytest.raises(BenchmarkError, match="too many nodes"):
                parse_json_bytes(payload, "request-profile negative control")
            assert load_json(
                store.root / name, "aggregate", canonical=True, document_kind=name[:-5]
            ) == parse_json_bytes(documents[name], name, document_kind=name[:-5])


def test_should_read_large_durable_checkpoint_when_actual_catalog_reloads_observations(
    tmp_path: Path,
    observations: JsonObject,
) -> None:
    # Given: a durable attempt containing the same observation subtree as the failure shape.
    with closing(FileStore(tmp_path / "state")) as store:
        path = store.root / "attempts/adaptive/test-scope/test-attempt/score-finished.json"
        marker: JsonObject = {"observed_ns": 1, "observations": observations}
        store.create_once_json(path, marker, document_kind="checkpoint")
        # When: the actual catalog loads the exact durable checkpoint.
        heads = attempt_heads(store.root, "test-scope")
        # Then: it preserves the observation tree without granting a performance verdict.
        assert heads == [(path, marker)]


def test_should_replay_large_retained_report_when_exact_bytes_are_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observations: JsonObject,
) -> None:
    # Given: the existing >100000-node report shape admitted by final publication.
    metadata = require_object(observations["forward_session"], "forward_session")
    report: JsonObject = {
        "forward_session": metadata,
        "scored_observations": metadata["intervals"],
    }
    payload = document_json_bytes(report, document_kind="report")
    path = tmp_path / "report.json"
    path.write_bytes(payload)

    def derive(raw: JsonObject, *, policy_root: Path) -> JsonObject:
        assert raw is observations and policy_root == tmp_path / "route-inputs"
        return report

    monkeypatch.setattr(measurement_replay, "derive_measurement_report", derive)
    # When: the default request-profile reader refuses the same canonical bytes.
    with pytest.raises(BenchmarkError, match="retained report has too many nodes") as caught:
        load_json(path, "retained report", canonical=True)
    assert caught.value.code == "BENCH_JSON_STRUCTURE"
    # Then: the actual report replay boundary accepts them without changing retained bytes.
    measurement_replay._verify_derived_report(tmp_path, observations)
    assert path.read_bytes() == payload
    report["TEST_ONLY_CHANGED_DERIVATION"] = True
    with pytest.raises(BenchmarkError, match="measurement report differs byte-for-byte") as caught:
        measurement_replay._verify_derived_report(tmp_path, observations)
    assert caught.value.code == "BENCH_REPORT_REPLAY"
    assert path.read_bytes() == payload


def test_should_round_trip_large_sample_array_when_aggregate_raw_exceeds_leaf_array_cap(
    tmp_path: Path,
) -> None:
    # Given: a raw observation document with 4098 sample records.
    first = [synthetic_sample({"stage": "warm", "ordinal": idx}, 1, 1) for idx in range(2049)]
    second = [synthetic_sample({"stage": "score", "ordinal": idx}, 2, 1) for idx in range(2049)]
    observations: JsonObject = {"samples": [*first, *second]}
    assert len(require_array(observations["samples"], "samples")) == _JOINED_WARMUP_COUNT
    with closing(FileStore(tmp_path / "state")) as store:
        path = store.root / "raw.json"
        # When: aggregate serialization stores the >4096-item sample array as document_kind="raw".
        store.create_once_json(path, observations, document_kind="raw")
        # Then: aggregate read/write is symmetric; request admission still refuses 4098 items.
        assert load_json(path, "samples raw", canonical=True, document_kind="raw") == observations
        with pytest.raises(BenchmarkError, match="oversized array"):
            load_json(path, "strict request")


def test_should_preserve_request_node_boundary_when_writer_preflights_before_create_once(
    tmp_path: Path,
) -> None:
    # Given: adjacent key-count boundaries (keys and values are both nodes).
    value: JsonObject = {str(index): None for index in range(49_999)}
    payload = canonical_json_bytes(value)
    assert MAXIMUM_JSON_NODES == _REQUEST_NODE_BUDGET
    with closing(FileStore(tmp_path / "state")) as store:
        path = store.root / "request.json"
        # When: request publication uses its unchanged tighter profile.
        store.create_once_json(path, value)
        assert load_json(path, "request", canonical=True) == value
        # Then: hashing remains defined even for an inadmissible document.
        assert canonical_json_bytes(value) == payload


@pytest.mark.parametrize(
    "kind", ["", "request", "future_document"], ids=["default", "request", "future-document"]
)
def test_should_refuse_request_nodes_when_document_kind_is_not_allowlisted(
    tmp_path: Path, kind: str
) -> None:
    # Given: one node above the pinned strict boundary, with no oversized array.
    value: JsonObject = {str(index): None for index in range(50_000)}
    with closing(FileStore(tmp_path / "state")) as store:
        path = store.root / "request.json"
        # When: an absent, request or unknown future kind is published.
        with pytest.raises(BenchmarkError, match=r"request\.json has too many nodes"):
            store.create_once_json(path, value, document_kind=kind)
        # Then: the unknown kind does not receive aggregate admission or create a file.
        assert not path.exists()
        with pytest.raises(BenchmarkError, match="too many nodes"):
            parse_json_bytes(canonical_json_bytes(value), "request", document_kind=kind)


def test_should_preserve_pinned_json_caps_when_profiles_are_selected() -> None:
    # Given: the actual public bounds and exception identity remain exported.
    # When: the byte, depth and array limits are observed together.
    observed_limits = (MAXIMUM_JSON_BYTES, MAXIMUM_JSON_DEPTH, MAXIMUM_JSON_ARRAY_ITEMS)
    # Then: this maintenance change leaves every prior hard cap and strict limit intact.
    assert observed_limits == (16_777_216, 64, 4096)
    assert (MAXIMUM_JSON_NODES, MAXIMUM_JSON_STRING_CHARACTERS) == (100_000, 1_048_576)
    assert json_structure.MAXIMUM_AGGREGATE_JSON_NODES == _AGGREGATE_NODE_BUDGET
    assert json_structure.MAXIMUM_AGGREGATE_JSON_ARRAY_ITEMS == _AGGREGATE_NODE_BUDGET
    assert BenchmarkError.__module__ == "kamerton_benchmark.jsonio"


def test_should_verify_sidecar_roster_and_refuse_oversized_inline_string_when_capability_retained(
    tmp_path: Path,
) -> None:
    # Given: the actual JAX roster's byte count stored as a detached checksum-named sidecar.
    roster = b"r" * _JAX_ROSTER_BYTE_COUNT
    digest = hashlib.sha256(roster).hexdigest()
    document: JsonObject = {
        "prepared_build_roster": {
            "path": f"payloads/{digest}",
            "byte_count": str(len(roster)),
            "sha256": digest,
        }
    }
    oversized: JsonObject = {"value": "x" * (MAXIMUM_JSON_STRING_CHARACTERS + 1)}
    with closing(FileStore(tmp_path / "state")) as store:
        payloads = store.create_directory(Path("outputs/payloads"))
        sidecar = payloads / digest
        store.create_once_bytes(sidecar, roster)
        path = store.root / "outputs/capability.json"
        # When: storing and reloading capability JSON with its detached sidecar.
        store.create_once_json(path, document)
        retained = load_json(path, "capability", canonical=True)
        verify_capability_payloads(path, retained)
        # Then: the 1.92 MiB sidecar verifies without relaxing the 1 MiB JSON string cap.
        assert retained == document and path.read_bytes() == canonical_json_bytes(document)
        assert sidecar.read_bytes() == roster
        retained_roster = require_object(retained["prepared_build_roster"], "roster")
        assert retained_roster["byte_count"] == str(_JAX_ROSTER_BYTE_COUNT)
        assert retained_roster["sha256"] == digest
        with pytest.raises(BenchmarkError, match="oversized string"):
            parse_json_bytes(
                canonical_json_bytes(oversized), "capability", document_kind="capability_evidence"
            )
        with pytest.raises(BenchmarkError, match="oversized string"):
            document_json_bytes(oversized, document_kind="capability_evidence")


@pytest.mark.parametrize(
    "kind",
    ["", "raw", "report", "checkpoint", "command_envelope", "capability_evidence"],
    ids=["no-kind", "raw", "report", "checkpoint", "command-envelope", "capability-evidence"],
)
def test_should_keep_default_string_ceiling_when_any_document_kind_is_checked(
    kind: str,
) -> None:
    # Given: a document with one string a character over the default ceiling.
    document: JsonObject = {"value": "x" * (MAXIMUM_JSON_STRING_CHARACTERS + 1)}
    payload = canonical_json_bytes(document)
    # When: it is parsed or written under every document kind, including capability evidence.
    # Then: both directions refuse the oversized string.
    with pytest.raises(BenchmarkError, match="oversized string"):
        parse_json_bytes(payload, "unchanged profile", document_kind=kind)
    with pytest.raises(BenchmarkError, match="oversized string"):
        document_json_bytes(document, document_kind=kind)


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("nodes", "BENCH_JSON_STRUCTURE"),
        ("array", "BENCH_JSON_STRUCTURE"),
        ("depth", "BENCH_JSON_STRUCTURE"),
        ("string", "BENCH_JSON_STRUCTURE"),
        ("bytes", "BENCH_JSON_SIZE"),
    ],
    ids=["nodes", "array", "depth", "string", "bytes"],
)
def test_should_keep_other_bounds_when_capability_evidence_has_an_excessive_dimension(
    fault: str, expected: str
) -> None:
    # Given: a capability-evidence document with one excessive dimension.
    if fault == "nodes":
        document: JsonObject = {str(index): None for index in range(MAXIMUM_JSON_NODES // 2 + 1)}
    elif fault == "array":
        document = {"values": [None] * (MAXIMUM_JSON_ARRAY_ITEMS + 1)}
    elif fault == "string":
        document = {"value": "x" * (MAXIMUM_JSON_STRING_CHARACTERS + 1)}
    elif fault == "bytes":
        document = {"values": ["x" * MAXIMUM_JSON_STRING_CHARACTERS] * 16}
    else:
        document = _excessive_document("depth")
    # When: it is parsed or written as capability evidence.
    # Then: both directions still refuse it, with the size or structure code.
    with pytest.raises(BenchmarkError) as caught:
        parse_json_bytes(
            canonical_json_bytes(document), "capability", document_kind="capability_evidence"
        )
    assert caught.value.code == expected
    with pytest.raises(BenchmarkError) as caught:
        document_json_bytes(document, document_kind="capability_evidence")
    assert caught.value.code == expected


def _excessive_document(kind: str) -> JsonObject:
    if kind == "string":
        return {"value": "x" * (MAXIMUM_JSON_STRING_CHARACTERS + 1)}
    if kind == "bytes":
        return {"values": ["x" * MAXIMUM_JSON_STRING_CHARACTERS] * 16}
    nested: JsonValue = None
    for _index in range(MAXIMUM_JSON_DEPTH):
        nested = {"value": nested}
    return {"value": nested}


@pytest.mark.parametrize("kind", ["depth", "string", "bytes"], ids=["depth", "string", "bytes"])
def test_should_refuse_aggregate_before_publication_when_unchanged_hard_guard_is_exceeded(
    tmp_path: Path,
    kind: str,
) -> None:
    # Given: one independently excessive dimension, with all other limits unchanged.
    value = _excessive_document(kind)
    code = "BENCH_JSON_SIZE" if kind == "bytes" else "BENCH_JSON_STRUCTURE"
    with closing(FileStore(tmp_path / "state")) as store:
        path = store.root / "raw.json"
        # When: either aggregate serialization or parsing encounters the same defect.
        for action in (
            lambda: store.create_once_json(path, value, document_kind="raw"),
            lambda: parse_json_bytes(canonical_json_bytes(value), "aggregate", document_kind="raw"),
        ):
            with pytest.raises(BenchmarkError) as caught:
                action()
            assert caught.value.code == code
        # Then: no unreadable create-once document has been exposed.
        assert not path.exists()


def test_should_refuse_all_final_documents_when_one_projection_exceeds_structure(
    tmp_path: Path,
) -> None:
    # Given: a small raw and an excessive aggregate report.
    report = _excessive_document("depth")
    # When: final reservation executes before any create-once publication.
    # Then: the error names the document refused during reservation.
    with pytest.raises(BenchmarkError, match=r"report\.json exceeds maximum depth"):
        publication_projection(tmp_path, {}, report, {"files": []})


def test_should_count_cli_framing_when_document_exactly_fills_unchanged_byte_limit() -> None:
    # Given: an exact16MiB object, with every string independently below its own limit.
    strings: list[JsonValue] = [""] * 16
    remaining = MAXIMUM_JSON_BYTES - len(canonical_json_bytes({"values": strings}))
    for index in range(len(strings)):
        count = min(remaining, MAXIMUM_JSON_STRING_CHARACTERS)
        strings[index] = "x" * count
        remaining -= count
    value: JsonObject = {"values": strings}
    assert remaining == 0
    # When: ordinary document admission succeeds but a JSONL newline would exceed16MiB.
    admitted = document_json_bytes(value, document_kind="raw")
    assert parse_json_bytes(admitted, "exact byte boundary", document_kind="raw") == value
    with pytest.raises(BenchmarkError) as caught:
        document_json_bytes(value, document_kind="command_envelope", newline=True)
    # Then: the framing byte is not published outside the reader's unchanged byte budget.
    assert len(admitted) == MAXIMUM_JSON_BYTES and caught.value.code == "BENCH_JSON_SIZE"
