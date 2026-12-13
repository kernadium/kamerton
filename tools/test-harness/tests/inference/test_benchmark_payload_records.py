"""Large binary payloads leave records, never copies, in retained benchmark evidence.

Every payload here is synthetic transport (sparse zero files at a real model's exact extent), not
engine or numerical evidence. The shapes are the repository's network-1 and network-2 profiles.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.adaptive.adaptive_budget import (
    bundle_usage,
    final_document_reservation,
    retained_usage,
)
from kamerton_benchmark.adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_BYTES
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    inference_configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.runtime.registered_runtime_probe import retain_probe_records
from kamerton_benchmark.storage.artifacts import (
    file_record,
    sample_artifact_records,
    verify_consumed_outputs,
)
from kamerton_benchmark.storage.completion_bytes import (
    forward_activation_cache_limit,
    forward_parameter_limit,
)
from kamerton_benchmark.storage.payload_records import (
    MAXIMUM_RECORD_BYTES,
    RECORD_SCHEMA,
    recorded_identities,
    retain_payload_records,
)
from kamerton_benchmark.storage.store import FileStore
from payload_record_test_support import (
    INIT_JSON,
    PROTOCOL_JSON,
    REPO_ROOT,
    TENSORPACK,
    success_report,
    verify_bundle_inventory,
    write_artifact,
    zero_reference,
)

from inference.test_benchmark_forward_tensor_extents import (
    _retain_forward as _retain_tensor_forward,
)
from inference.test_benchmark_inference_output_loss import _execution

# Measured: the C++ Kokkos network-1 batch-1 probe retained this activation cache
# (job-c78764351c16ef1e51499efc, build-logs/native-producer/forward/outputs/activation_cache).
_KOKKOS_CACHE_BYTES = 17_001_728


def _network(name: str) -> JsonObject:
    return load_json(REPO_ROOT / f"benchmarks/profiles/{name}-batch1.json", "network profile")


def _report(request: JsonObject, outputs: list[JsonValue], *, snapshot: bool) -> JsonObject:
    snapshots: list[JsonValue] = (
        [{"snapshot_identity": "TEST_ONLY_UNPARSED_BY_TRANSPORT"}] if snapshot else []
    )
    return success_report(request, outputs, snapshots=snapshots)


def _init(directory: Path, network: str) -> JsonObject:
    """One completed weights-only init; returns its initial_parameters reference."""
    seed = b'{"parameter_seed":"0x0000000000000123"}'
    request = ordinary_request(
        "test_only_init_" + network,
        "init",
        _execution("fp32"),
        inference_configuration(_network(network), _execution("fp32"), initialize=True),
        (
            [artifact_reference("initialization_input", "inputs/seed", seed, *PROTOCOL_JSON)],
            [
                row
                for row in initialization_outputs()
                if require_object(row, "output")["name"]
                in {"initial_parameters", "initialization_record"}
            ],
        ),
    )
    declaration = require_object(require_array(request["expected_outputs"], "outputs")[0], "out")
    extent = forward_parameter_limit(request, declaration)
    assert extent is not None and extent > MAXIMUM_JSON_BYTES
    parameters = zero_reference("initial_parameters", "outputs", extent)
    record = artifact_reference(
        "initialization_record",
        "outputs/initialization_record",
        b"{}",
        *INIT_JSON,
    )
    write_artifact(directory / "request.json", canonical_json_bytes(request))
    write_artifact(directory / "inputs/seed", seed)
    write_artifact(directory / "outputs/initial_parameters", extent)
    write_artifact(directory / "outputs/initialization_record", b"{}")
    report = _report(request, [parameters, record], snapshot=False)
    write_artifact(directory / "outputs/report.json", canonical_json_bytes(report))
    return parameters


def _forward(
    directory: Path, network: str, initial: JsonObject, *, cache_bytes: int | None = None
) -> None:
    """One completed forward reading a copy of the init weights (and, for a probe, a cache)."""
    parameters = {**initial, "name": "parameters", "path": "inputs/parameters"}
    model_input = b"TEST_ONLY_INPUT"
    names = ("output",) if cache_bytes is None else ("output", "activation_cache")
    request = ordinary_request(
        "test_only_forward_" + network,
        "forward",
        _execution("fp32"),
        inference_configuration(_network(network), _execution("fp32")),
        (
            [parameters, artifact_reference("input", "inputs/input", model_input, *TENSORPACK)],
            [output_declaration(name) for name in names],
        ),
    )
    outputs: list[JsonValue] = [
        artifact_reference("output", "outputs/output", b"TEST_ONLY_Y", *TENSORPACK)
    ]
    write_artifact(directory / "request.json", canonical_json_bytes(request))
    write_artifact(directory / "inputs/parameters", int(str(initial["byte_count"])))
    write_artifact(directory / "inputs/input", model_input)
    write_artifact(directory / "outputs/output", b"TEST_ONLY_Y")
    if cache_bytes is not None:
        declaration = require_object(require_array(request["expected_outputs"], "out")[1], "cache")
        extent = forward_activation_cache_limit(request, declaration)
        assert extent is not None and MAXIMUM_JSON_BYTES < cache_bytes <= extent
        outputs.append(zero_reference("activation_cache", "outputs", cache_bytes))
        write_artifact(directory / "outputs/activation_cache", cache_bytes)
    report = _report(request, outputs, snapshot=cache_bytes is not None)
    write_artifact(directory / "outputs/report.json", canonical_json_bytes(report))


def test_should_keep_network_2_correctness_bundle_under_cap_when_masters_become_records(
    tmp_path: Path,
) -> None:
    # Given: a network-2 correctness bundle: 302 MB FP32 masters from init plus two sample copies.
    initial = _init(tmp_path / "preparation", "network-2")
    for sample in ("samples/correctness-0", "samples/correctness-1"):
        _forward(tmp_path / sample, "network-2", initial)
    masters = int(str(initial["byte_count"]))
    assert masters > MAXIMUM_EVIDENCE_BYTES  # One copy alone exceeds the unchanged cap.
    # When: the session room check observes the live bundle, then every transaction keeps records.
    pending = retained_usage(tmp_path, {})
    with closing(FileStore(tmp_path)) as store:
        for directory in ("samples/correctness-0", "samples/correctness-1", "preparation"):
            retain_payload_records(store, store.root / directory)
    # Then: the room check already counted each copy as its record, the published bundle is far
    # under the unchanged cap, and replay authenticates every transaction through the records.
    assert int(str(pending["byte_count"])) <= MAXIMUM_EVIDENCE_BYTES - final_document_reservation()
    inventory = verify_bundle_inventory(tmp_path)
    # derived: three small JSON transactions and three records stay well inside one MiB.
    assert sum(int(str(row["byte_count"])) for row in inventory.values()) < 1 << 20
    assert not any(int(str(row["byte_count"])) > MAXIMUM_JSON_BYTES for row in inventory.values())
    for directory in ("preparation", "samples/correctness-0", "samples/correctness-1"):
        consume_completion(tmp_path / directory, generic=True, accept_records=True)
    assert recorded_identities(tmp_path, tmp_path / "preparation") == [
        {
            "path": "preparation/outputs/initial_parameters",
            "byte_count": masters,
            "sha256": initial["sha256"],
        }
    ]


def test_should_leave_calibration_room_when_kokkos_probe_keeps_records(tmp_path: Path) -> None:
    # Given: a Kokkos-like network-1 native-producer probe: init masters, their forward copy
    # and the measured 17 MB activation cache, about 86 MB of binaries in build-logs.
    probe = tmp_path / "build-logs/native-producer"
    initial = _init(probe / "preparation", "network-1")
    _forward(probe / "forward", "network-1", initial, cache_bytes=_KOKKOS_CACHE_BYTES)
    live = int(str(bundle_usage(tmp_path)["byte_count"]))
    assert live + final_document_reservation() > MAXIMUM_EVIDENCE_BYTES  # Tonight's refusal.
    # When: the probe keeps records after authenticating the producer.
    with closing(FileStore(probe)) as store:
        retain_probe_records(store)
    # Then: the bundle leaves the calibration session its full final-document reservation, and
    # replay still authenticates both probe transactions through their records.
    inventory = verify_bundle_inventory(tmp_path)
    retained = sum(int(str(row["byte_count"])) for row in inventory.values())
    assert retained + final_document_reservation() < MAXIMUM_EVIDENCE_BYTES
    assert sorted(path for path in inventory if path.endswith(".record.json")) == [
        "build-logs/native-producer/forward/inputs/parameters.record.json",
        "build-logs/native-producer/forward/outputs/activation_cache.record.json",
        "build-logs/native-producer/preparation/outputs/initial_parameters.record.json",
    ]
    for directory in ("preparation", "forward"):
        consume_completion(probe / directory, generic=True, accept_records=True)


def test_should_name_shape_and_seed_when_init_weights_become_a_record(tmp_path: Path) -> None:
    # Given: completed network-1 init weights above the JSON budget.
    initial = _init(tmp_path / "preparation", "network-1")
    # When: retention replaces them with their record.
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
    # Then: the record holds size, digest, the model shape and the seed's identity, nothing else.
    record = load_json(
        tmp_path / "preparation/outputs/initial_parameters.record.json", "record", canonical=True
    )
    request = load_json(tmp_path / "preparation/request.json", "request")
    seed = require_object(require_array(request["inputs"], "inputs")[0], "seed")
    assert record == {
        "schema": RECORD_SCHEMA,
        "name": "initial_parameters",
        "path": "outputs/initial_parameters",
        "byte_count": int(str(initial["byte_count"])),
        "sha256": initial["sha256"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "regeneration": {
            "model_configuration": _network("network-1")["model_configuration"],
            "initialization_input": {"byte_count": seed["byte_count"], "sha256": seed["sha256"]},
        },
    }


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("sha256", id="wrong-digest"),
        pytest.param("byte_count", id="wrong-size"),
    ],
)
def test_should_refuse_tampered_record_when_replay_verifies_it(tmp_path: Path, field: str) -> None:
    # Given: a retained init-weights record whose digest or size was changed afterwards.
    _init(tmp_path / "preparation", "network-1")
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
    path = tmp_path / "preparation/outputs/initial_parameters.record.json"
    record = load_json(path, "record", canonical=True)
    record[field] = "0" * 64 if field == "sha256" else int(str(record[field])) - 1
    path.write_bytes(canonical_json_bytes(record))
    # When: the bundle inventory and the completion replay read the record.
    # Then: both refuse it.
    with pytest.raises(BenchmarkError) as inventory:
        verify_bundle_inventory(tmp_path)
    with pytest.raises(BenchmarkError) as replay:
        consume_completion(tmp_path / "preparation", generic=True, accept_records=True)
    assert inventory.value.code == replay.value.code == "BENCH_PAYLOAD_RECORD"


def test_should_refuse_record_when_it_replaces_a_small_file(tmp_path: Path) -> None:
    # Given: a forward whose weights fit the JSON budget, replaced by a record of their identity.
    directory = tmp_path / "forward"
    small = artifact_reference(
        "initial_parameters", "outputs/initial_parameters", b"TEST_ONLY_W", *TENSORPACK
    )
    _forward(directory, "network-1", small)
    request = load_json(directory / "request.json", "request")
    (directory / "inputs/parameters").unlink()
    (directory / "inputs/parameters.record.json").write_bytes(
        canonical_json_bytes(
            {
                "schema": RECORD_SCHEMA,
                "name": "parameters",
                "path": "inputs/parameters",
                "byte_count": len(b"TEST_ONLY_W"),
                "sha256": small["sha256"],
                "request_sha256": sha256_bytes(canonical_json_bytes(request)),
                "regeneration": None,
            }
        )
    )
    # When: the inventory and the replay read the record.
    # Then: neither accepts a record for a small payload.
    with pytest.raises(BenchmarkError) as inventory:
        verify_bundle_inventory(tmp_path)
    with pytest.raises(BenchmarkError) as replay:
        consume_completion(directory, generic=True, accept_records=True)
    assert inventory.value.code == replay.value.code == "BENCH_PAYLOAD_RECORD"


def test_should_validate_record_when_inventory_root_is_a_store_descriptor_alias(
    tmp_path: Path,
) -> None:
    # Given: a probe kept records inside a store whose root is a /proc/self/fd alias, as the
    # runtime recheck of a resumed result lists them (execution.py).
    initial = _init(tmp_path / "preparation", "network-1")
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
        # When: the record's identity is taken relative to that alias root.
        listed = file_record(
            store.root, store.root / "preparation/outputs/initial_parameters.record.json"
        )
        payload = recorded_identities(store.root, store.root / "preparation")
    # Then: the record file is listed and still names the payload it replaces.
    assert listed["path"] == "preparation/outputs/initial_parameters.record.json"
    assert payload == [
        {
            "path": "preparation/outputs/initial_parameters",
            "byte_count": int(str(initial["byte_count"])),
            "sha256": initial["sha256"],
        }
    ]


def test_should_refuse_record_when_live_consumption_must_read_the_bytes(tmp_path: Path) -> None:
    # Given: init weights already replaced by their valid record.
    _init(tmp_path / "preparation", "network-1")
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
    # When: a live completion (not replay) consumes the transaction.
    with pytest.raises(BenchmarkError) as refused:
        consume_completion(tmp_path / "preparation", generic=True)
    # Then: the missing bytes are refused; only replay of retained evidence accepts a record.
    assert refused.value.code == "BENCH_FILE_READ"


def test_should_refuse_record_when_its_payload_is_also_retained(tmp_path: Path) -> None:
    # Given: a valid record, and the payload bytes put back beside it.
    initial = _init(tmp_path / "preparation", "network-1")
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
    write_artifact(
        tmp_path / "preparation/outputs/initial_parameters", int(str(initial["byte_count"]))
    )
    # When: the inventory reads the bundle.
    # Then: it refuses both the copy and the ambiguous record.
    with pytest.raises(BenchmarkError) as refused:
        verify_bundle_inventory(tmp_path)
    assert refused.value.code == "BENCH_PAYLOAD_RECORD"


def test_should_refuse_large_copy_when_retained_evidence_lists_it(tmp_path: Path) -> None:
    # Given: a correctness sample whose large weight copy was never replaced by its record.
    initial = _init(tmp_path / "preparation", "network-1")
    _forward(tmp_path / "samples/correctness-0", "network-1", initial)
    # When: the result inventory reads the sample's copy.
    with pytest.raises(BenchmarkError) as refused:
        file_record(tmp_path, tmp_path / "samples/correctness-0/inputs/parameters")
    # Then: a large binary is retained only as its record.
    assert refused.value.code == "BENCH_PAYLOAD_RECORD"


def test_should_keep_records_only_usage_when_a_timed_job_holds_a_large_file(
    tmp_path: Path,
) -> None:
    # Given: one large file that is neither a leased initial state nor a record.
    write_artifact(tmp_path / "samples/sample-0/inputs/parameters", MAXIMUM_JSON_BYTES + 1)
    # When: records-only and ordinary retention each measure the bundle.
    recorded = retained_usage(tmp_path, {"state_retention": STATE_RECORDS_MODE})
    ordinary = retained_usage(tmp_path, {})
    # Then: records-only accounting is unchanged (actual bytes); ordinary counts the record bound.
    assert (
        recorded
        == bundle_usage(tmp_path)
        == {"file_count": 1, "byte_count": MAXIMUM_JSON_BYTES + 1}
    )
    assert ordinary == {"file_count": 1, "byte_count": MAXIMUM_RECORD_BYTES}


def test_should_bind_consumed_output_to_its_record_when_a_large_forward_output_is_retained(
    tmp_path: Path,
) -> None:
    # Given: a large-batch forward whose consumed output is one byte over 16 MiB.
    directory = tmp_path / "forward"
    paths = _retain_tensor_forward(directory, {"output": MAXIMUM_JSON_BYTES + 1})
    output = paths["output"].read_bytes()
    consumed: list[JsonValue] = [
        {"path": "outputs/output", "byte_count": len(output), "sha256": sha256_bytes(output)},
        file_record(directory, directory / "outputs/report.json"),
    ]
    # When: retention keeps the output's record and the consumed-output check replays.
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "forward")
    retained = sample_artifact_records(tmp_path, directory)
    # Then: the record's payload identity, not a copy, stands for the consumed bytes.
    verify_consumed_outputs(
        {"completion_files": consumed},
        [*retained, *recorded_identities(tmp_path, directory)],
        Path("forward"),
        expected_file_count=2,
    )
    with pytest.raises(BenchmarkError):
        verify_consumed_outputs(
            {"completion_files": consumed}, retained, Path("forward"), expected_file_count=2
        )
