"""Large training TensorPacks stay bounded by canonical extents and retain records, never copies.

Synthetic transport sparse zero files exercise network-2 adamw32 and hybrid_blockwise_adamw8bit
init/train completion consumption, streaming copy, retention, inventory, and replay.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from inference.test_benchmark_inference_output_loss import _execution
from kamerton_benchmark.adaptive.adaptive_budget import (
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
)
from kamerton_benchmark.measurement.measurement_inference_inputs import copy_initial_training_state
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.storage.completion_bytes import (
    train_optimizer_state_identity,
    train_optimizer_state_limit,
    train_parameter_identity,
    train_parameter_limit,
)
from kamerton_benchmark.storage.payload_records import (
    RECORD_SCHEMA,
    recorded_identities,
    retain_payload_records,
)
from kamerton_benchmark.storage.store import FileStore
from payload_record_test_support import (
    INIT_JSON,
    OPT_JSON,
    PROTOCOL_JSON,
    inputs_by_name,
    reference_identity,
    stage_small_train_inputs,
    success_report,
    train_step_provenance,
    training_profile,
    verify_bundle_inventory,
    write_artifact,
    zero_reference,
)

_TRAIN_EXECUTION = _execution("fp32")
_LARGE_SAMPLE_PAYLOADS = 4


def _train_init(directory: Path, recipe: str) -> tuple[JsonObject, JsonObject, JsonObject]:
    profile = training_profile(2, recipe)
    seed = b'{"parameter_seed":"0x0000000000000123"}'
    request = ordinary_request(
        f"test_only_train_init_{recipe}",
        "init",
        _TRAIN_EXECUTION,
        configuration(profile, _TRAIN_EXECUTION, training=False),
        (
            [artifact_reference("initialization_input", "inputs/seed", seed, *PROTOCOL_JSON)],
            initialization_outputs(),
        ),
    )
    decls = {
        str(require_object(row, "out")["name"]): require_object(row, "out")
        for row in require_array(request["expected_outputs"], "outputs")
    }
    param_extent = train_parameter_limit(request, decls["initial_parameters"])
    opt_extent = train_optimizer_state_limit(request, decls["initial_optimizer_state_tensorpack"])
    assert param_extent is not None and param_extent > MAXIMUM_JSON_BYTES
    assert opt_extent is not None and opt_extent > MAXIMUM_JSON_BYTES
    params_ref = zero_reference("initial_parameters", "outputs", param_extent)
    opt_tp_ref = zero_reference("initial_optimizer_state_tensorpack", "outputs", opt_extent)
    init_rec = artifact_reference(
        "initialization_record", "outputs/initialization_record", b"{}", *INIT_JSON
    )
    ledger = artifact_reference(
        "initial_neuron_reset_ledger", "outputs/initial_neuron_reset_ledger", b"{}", *OPT_JSON
    )
    opt_desc = artifact_reference(
        "initial_optimizer_state", "outputs/initial_optimizer_state", b"{}", *OPT_JSON
    )
    outputs: list[JsonValue] = [params_ref, opt_tp_ref, init_rec, ledger, opt_desc]
    write_artifact(directory / "request.json", canonical_json_bytes(request))
    write_artifact(directory / "inputs/seed", seed)
    write_artifact(directory / "outputs/initial_parameters", param_extent)
    write_artifact(directory / "outputs/initial_optimizer_state_tensorpack", opt_extent)
    for leaf in (
        "initialization_record",
        "initial_neuron_reset_ledger",
        "initial_optimizer_state",
    ):
        write_artifact(directory / "outputs" / leaf, b"{}")
    report = success_report(request, outputs)
    write_artifact(directory / "outputs/report.json", canonical_json_bytes(report))
    return profile, params_ref, opt_tp_ref


def _train_sample_report(
    request: JsonObject,
    inputs: list[JsonValue],
    outputs: tuple[JsonObject, JsonObject, JsonObject, JsonObject],
) -> JsonObject:
    next_params, next_opt_tp, next_opt, next_ledger = outputs
    in_by_name = inputs_by_name(inputs)
    update_evidence: JsonObject = {
        "freeze_selection_artifact_identity": reference_identity(in_by_name["freeze_selection"]),
        "before": {
            "parameter_generation_id": "a" * 64,
            "update_count": "0",
            "parameters": reference_identity(in_by_name["parameters"]),
            "optimizer_state_tensorpack": reference_identity(
                in_by_name["optimizer_state_tensorpack"]
            ),
            "optimizer_state": reference_identity(in_by_name["optimizer_state"]),
            "neuron_reset_ledger": reference_identity(in_by_name["neuron_reset_ledger"]),
        },
        "after": {
            "parameter_generation_id": "b" * 64,
            "update_count": "1",
            "parameters": reference_identity(next_params),
            "optimizer_state_tensorpack": reference_identity(next_opt_tp),
            "optimizer_state": reference_identity(next_opt),
            "neuron_reset_ledger": reference_identity(next_ledger),
        },
    }
    return success_report(
        request,
        list(outputs),
        train_steps=[train_step_provenance(in_by_name)],
        update_evidence=update_evidence,
    )


def _train_sample(
    store: FileStore,
    bundle: Path,
    sample_rel: str,
    profile: JsonObject,
    initial_refs: tuple[JsonObject, JsonObject],
) -> None:
    params_ref, opt_tp_ref = initial_refs
    sample = store.create_directory(bundle.relative_to(store.root) / sample_rel / "outputs").parent
    inputs: list[JsonValue] = []
    copy_initial_training_state(
        StorageContext(store, sample), bundle, "parameters", params_ref, inputs
    )
    copy_initial_training_state(
        StorageContext(store, sample), bundle, "optimizer_state_tensorpack", opt_tp_ref, inputs
    )
    inputs.extend(stage_small_train_inputs(sample, step_count=1))
    out_roles = (
        "next_parameters",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_neuron_reset_ledger",
    )
    request = ordinary_request(
        f"test_only_train_{sample.name}",
        "train",
        _TRAIN_EXECUTION,
        configuration(profile, _TRAIN_EXECUTION, training=True),
        (inputs, [output_declaration(name) for name in out_roles]),
    )
    param_bytes = int(str(params_ref["byte_count"]))
    opt_bytes = int(str(opt_tp_ref["byte_count"]))
    outputs = (
        zero_reference("next_parameters", "outputs", param_bytes),
        zero_reference("next_optimizer_state_tensorpack", "outputs", opt_bytes),
        artifact_reference(
            "next_optimizer_state", "outputs/next_optimizer_state", b"{}", *OPT_JSON
        ),
        artifact_reference(
            "next_neuron_reset_ledger", "outputs/next_neuron_reset_ledger", b"{}", *OPT_JSON
        ),
    )
    report = _train_sample_report(request, inputs, outputs)
    write_artifact(sample / "request.json", canonical_json_bytes(request))
    write_artifact(sample / "outputs/next_parameters", param_bytes)
    write_artifact(sample / "outputs/next_optimizer_state_tensorpack", opt_bytes)
    write_artifact(sample / "outputs/next_optimizer_state", b"{}")
    write_artifact(sample / "outputs/next_neuron_reset_ledger", b"{}")
    write_artifact(sample / "outputs/report.json", canonical_json_bytes(report))


@pytest.mark.parametrize(
    "recipe",
    (
        pytest.param("adamw32", id="adamw32"),
        pytest.param("hybrid-blockwise-adamw8bit", id="hybrid-blockwise-adamw8bit"),
    ),
)
def test_should_retain_and_replay_payload_records_when_training_network_2(
    tmp_path: Path, recipe: str
) -> None:
    # Given: a network-2 training init + two untimed correctness samples (>16 MiB weights & opt).
    profile, params_ref, opt_tp_ref = _train_init(tmp_path / "preparation", recipe)
    with closing(FileStore(tmp_path)) as store:
        consume_completion(tmp_path / "preparation", generic=True)
        for sample_rel in ("samples/correctness-0", "samples/correctness-1"):
            _train_sample(store, store.root, sample_rel, profile, (params_ref, opt_tp_ref))
            consume_completion(tmp_path / sample_rel, generic=True)
        # When: retained_usage accounts for pending records, then retention keeps records only.
        pending = retained_usage(tmp_path, {})
        for directory in ("samples/correctness-0", "samples/correctness-1", "preparation"):
            retain_payload_records(store, store.root / directory)

    # Then: pending and retained sizes stay under cap, records bind shape/optimizer, replay passes.
    assert int(str(pending["byte_count"])) <= MAXIMUM_EVIDENCE_BYTES - final_document_reservation()
    inventory = verify_bundle_inventory(tmp_path)
    assert sum(int(str(row["byte_count"])) for row in inventory.values()) < 1 << 20
    assert not any(int(str(row["byte_count"])) > MAXIMUM_JSON_BYTES for row in inventory.values())
    for directory in ("preparation", "samples/correctness-0", "samples/correctness-1"):
        consume_completion(tmp_path / directory, generic=True, accept_records=True)
    opt_record = load_json(
        tmp_path / "preparation/outputs/initial_optimizer_state_tensorpack.record.json",
        "optimizer record",
        canonical=True,
    )
    assert opt_record["schema"] == RECORD_SCHEMA
    assert opt_record["regeneration"] == {
        "model_configuration": profile["model_configuration"],
        "optimizer_configuration": profile["optimizer_configuration"],
    }
    assert (
        len(recorded_identities(tmp_path, tmp_path / "samples/correctness-0"))
        == _LARGE_SAMPLE_PAYLOADS
    )


def test_should_refuse_oversized_or_tampered_training_payload_record_when_verified(
    tmp_path: Path,
) -> None:
    # Given: a network-2 hybrid_blockwise_adamw8bit training init whose record is tampered.
    _profile, params_ref, opt_tp_ref = _train_init(
        tmp_path / "preparation", "hybrid-blockwise-adamw8bit"
    )
    request = load_json(tmp_path / "preparation/request.json", "request")
    param_limit = train_parameter_limit(request, params_ref)
    opt_limit = train_optimizer_state_limit(request, opt_tp_ref)
    assert param_limit is not None and opt_limit is not None
    oversized_param = {**params_ref, "byte_count": str(param_limit + 1)}
    oversized_opt = {**opt_tp_ref, "byte_count": str(opt_limit + 1)}
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "preparation")
    record_file = tmp_path / "preparation/outputs/initial_optimizer_state_tensorpack.record.json"
    tampered = load_json(record_file, "record", canonical=True)
    tampered["sha256"] = "0" * 64
    record_file.write_bytes(canonical_json_bytes(tampered))

    # When: driving limit+1 references into identity checks and replaying the tampered record.
    with pytest.raises(BenchmarkError) as param_err:
        train_parameter_identity(request, oversized_param)
    with pytest.raises(BenchmarkError) as opt_err:
        train_optimizer_state_identity(request, oversized_opt)
    with pytest.raises(BenchmarkError) as inventory_err:
        verify_bundle_inventory(tmp_path)
    with pytest.raises(BenchmarkError) as replay_err:
        consume_completion(tmp_path / "preparation", generic=True, accept_records=True)

    # Then: oversized parameter/optimizer identities and tampered records all fail closed.
    assert param_err.value.code == opt_err.value.code == "BENCH_TRAIN_ARTIFACT"
    assert inventory_err.value.code == replay_err.value.code == "BENCH_PAYLOAD_RECORD"


@pytest.mark.parametrize(
    ("fault", "expected_code"),
    (
        pytest.param("unsupported_role", "BENCH_TRAIN_ARTIFACT", id="unsupported-role"),
        pytest.param("oversized_reference", "BENCH_TRAIN_ARTIFACT", id="oversized-reference"),
        pytest.param("changed_bytes", "BENCH_TRAIN_ARTIFACT", id="changed-source-bytes"),
        pytest.param("changed_size", "BENCH_TRAIN_ARTIFACT", id="changed-source-size"),
        pytest.param("symlink_source", "BENCH_FILE_READ", id="symlink-source"),
    ),
)
def test_should_refuse_invalid_source_or_role_when_copying_initial_training_state(
    tmp_path: Path, fault: str, expected_code: str
) -> None:
    # Given: a network-2 training init with one planted fault in the role, declaration, or source.
    _profile, params_ref, opt_tp_ref = _train_init(tmp_path / "preparation", "adamw32")
    role = "parameters"
    reference = dict(params_ref)
    if fault == "unsupported_role":
        role = "optimizer_state"
    elif fault == "oversized_reference":
        reference["byte_count"] = str(int(str(params_ref["byte_count"])) + 1)
    elif fault == "changed_bytes":
        with (tmp_path / "preparation/outputs/initial_parameters").open("r+b") as handle:
            handle.write(b"\x01")
    elif fault == "changed_size":
        role = "optimizer_state_tensorpack"
        reference = dict(opt_tp_ref)
        with (tmp_path / "preparation/outputs/initial_optimizer_state_tensorpack").open(
            "r+b"
        ) as handle:
            handle.truncate(int(str(opt_tp_ref["byte_count"])) - 1)
    elif fault == "symlink_source":
        src = tmp_path / "preparation/outputs/initial_parameters"
        target = tmp_path / "decoy_parameters"
        src.rename(target)
        src.symlink_to(target)

    # When: copy_initial_training_state attempts to stage the large initial training pack.
    with closing(FileStore(tmp_path)) as store:
        sample = store.create_directory(Path("samples/bad-copy/outputs")).parent
        inputs: list[JsonValue] = []
        with pytest.raises(BenchmarkError) as caught:
            copy_initial_training_state(
                StorageContext(store, sample), store.root, role, reference, inputs
            )

    # Then: every failure path refuses cleanly and appends no staged input reference.
    assert caught.value.code == expected_code
    assert inputs == []
