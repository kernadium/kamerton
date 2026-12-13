"""Device-generic independent-start optimizer selftests over ModelTrainer[Ops].

Authenticated source gradients are inputs, not generated answers. Both CPU and
MAX GPU routes execute ModelTrainer[Ops] with identical continuity and authority
admission while retaining numerical NoEvidence.
"""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import AuthenticatedInitializationInput
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.initialization.initialization_lineage import (
    decode_initialization_record,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
    open_gpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_update_authority,
)
from kamerton_mojo.runner.reset.reset_event_admission import admit_reset_event
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _decimal_extent,
    _selftest_numeric_modes,
    _selftest_template_row,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _fixture_configuration,
    _fixture_payload,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
    _collect_numeric_phase,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
    _prepare_optimizer_fixture,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue


@fieldwise_init
struct _JoinedModelOptimizerFixture[Ops: ModelOptimizerOps](Movable):
    var trainer: ModelTrainer[Self.Ops]
    var authority: _OptimizerDeviceUpdateAuthority


@fieldwise_init
struct _OptimizerFixtureInitialization(ImplicitlyCopyable):
    var input: AuthenticatedInitializationInput
    var sha256: String


@fieldwise_init
struct _AdmittedOptimizerContext(Movable):
    var continuity: Optional[_OptimizerDeviceContinuity]
    var authority: Optional[_OptimizerDeviceUpdateAuthority]


def _optimizer_row(
    fixtures: _AuthenticatedSelftestFixtures, numeric_mode: String
) raises OperationFailure -> RunnerJsonValue:
    var row = _selftest_template_row(
        fixtures.route_templates(),
        numeric_mode,
        "optimizer_apply_kat",
        duplicate_refusal="selftest_optimizer_route_duplicate",
        missing_refusal="selftest_optimizer_route_missing",
    )
    closed(
        row,
        ["fixture_id", "purpose", "contract_id", "input_sha256", "comparison"],
    )
    var input = _json_value(
        fixtures.content(digest(field(row, "input_sha256")))
    )
    if (
        text(field(input, "numeric_mode")) != numeric_mode
        or text(field(input, "fixture_id")) != "optimizer_apply_kat"
    ):
        raise _io("selftest_optimizer_input_identity_mismatch")
    return row^


def _admit_optimizer_initialization(
    repository_root: String,
    manifest: RunnerJsonValue,
    prepared: _PreparedOptimizerFixture,
) raises OperationFailure -> _OptimizerFixtureInitialization:
    var record_payload = _fixture_payload(
        repository_root, manifest, "initialization_record"
    )
    var initialization: AuthenticatedInitializationInput
    var initialization_sha: String
    try:
        var record = decode_initialization_record(
            record_payload.bytes(),
            UInt64(len(record_payload.bytes())),
            record_payload.reference().sha256(),
            prepared.configuration.model_configuration(),
        )
        record.require_training_lineage(
            prepared.state.initialization_event_identity_sha256()
        )
        initialization = AuthenticatedInitializationInput(
            record.parameter_seed()
        )
        initialization_sha = record.sha256()
    except _:
        raise _io("selftest_optimizer_initialization_refused")
    return _OptimizerFixtureInitialization(initialization, initialization_sha)


def _admit_selftest_continuity(
    repository_root: String,
    manifest: RunnerJsonValue,
    prepared: _PreparedOptimizerFixture,
    admitted: _OptimizerFixtureInitialization,
) raises OperationFailure -> _OptimizerDeviceContinuity:
    var evidence = Optional[OptimizerResetEvidence]()
    if prepared.state.ledger_entry_count() != 0:
        var payload = _fixture_payload(
            repository_root, manifest, "neuron_reset_event", "last_reset_event"
        )
        var event = admit_reset_event(payload)
        try:
            evidence = Optional[OptimizerResetEvidence](
                OptimizerResetEvidence(
                    prepared.state._neuron_reset_generation_ledger.copy(),
                    prepared.ledger.bytes(),
                    prepared.ledger.reference().sha256(),
                    event^,
                    payload.bytes(),
                    payload.reference().sha256(),
                )
            )
        except _:
            raise _io("selftest_optimizer_reset_evidence_refused")
    try:
        return _OptimizerDeviceContinuity(
            prepared.configuration_sha256,
            admitted.sha256,
            admitted.input.parameter_seed(),
            prepared.state.parameter_generation_id(),
            prepared.state._neuron_reset_generation_ledger.copy(),
            evidence^,
        )
    except _:
        raise _io("selftest_optimizer_continuity_refused")


def _admit_optimizer_context(
    repository_root: String,
    manifest: RunnerJsonValue,
    mut prepared: _PreparedOptimizerFixture,
) raises OperationFailure -> _AdmittedOptimizerContext:
    var admitted = _admit_optimizer_initialization(
        repository_root, manifest, prepared
    )
    prepared.source._engine._initialization_input = Optional[
        AuthenticatedInitializationInput
    ](admitted.input)
    var continuity = _admit_selftest_continuity(
        repository_root, manifest, prepared, admitted
    )
    var authority_configuration = _fixture_configuration(
        repository_root,
        manifest,
        prepared.configuration._execution.compute_data_type().identifier(),
    )
    var authority = _admit_device_update_authority(
        authority_configuration^,
        prepared.state.parameter_generation_id(),
        prepared.state.update_count(),
        admitted.sha256,
        admitted.input,
        prepared.input,
        prepared.target,
        prepared.freeze_payload,
    )
    return _AdmittedOptimizerContext(
        Optional(continuity^), Optional(authority^)
    )


def _prepare_cpu_optimizer_fixture[
    dtype: DType
](
    repository_root: String,
    manifest: RunnerJsonValue,
    mut prepared: _PreparedOptimizerFixture,
) raises OperationFailure -> _JoinedModelOptimizerFixture[
    CpuOptimizerOps[dtype]
]:
    var ctx = _admit_optimizer_context(repository_root, manifest, prepared)
    var continuity = ctx.continuity.take()
    var authority = ctx.authority.take()
    var trainer = open_cpu_trainer[dtype](
        prepared.source,
        prepared.configuration._workload.value(),
        prepared.configuration,
        prepared.state,
        continuity,
    )
    return _JoinedModelOptimizerFixture[CpuOptimizerOps[dtype]](
        trainer^, authority^
    )


def _prepare_gpu_optimizer_fixture[
    dtype: DType
](
    repository_root: String,
    manifest: RunnerJsonValue,
    mut prepared: _PreparedOptimizerFixture,
    native_ordinal: Int,
    native_api: String,
) raises OperationFailure -> _JoinedModelOptimizerFixture[
    MaxGpuOptimizerOps[dtype]
]:
    var ctx = _admit_optimizer_context(repository_root, manifest, prepared)
    var continuity = ctx.continuity.take()
    var authority = ctx.authority.take()
    var device = PrivateMaxGpuDeviceSelection(
        native_ordinal, native_api, True, False
    )
    var trainer = open_gpu_trainer[dtype](
        prepared.source,
        prepared.configuration._workload.value(),
        prepared.configuration,
        prepared.state,
        continuity,
        device,
    )
    return _JoinedModelOptimizerFixture[MaxGpuOptimizerOps[dtype]](
        trainer^, authority^
    )


def _collect_optimizer_outputs(
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
    prefix: String,
    parameters: List[UInt8],
    state: List[UInt8],
) raises OperationFailure -> List[_NumericSelftestResult]:
    var groups = array(field(step, "groups"))
    var parameter_count = UInt64(0)
    var state_count = UInt64(0)
    for index in range(len(groups)):
        var count = UInt64(len(array(field(groups[index], "comparisons"))))
        if text(field(groups[index], "group")) == "master_parameters":
            parameter_count += count
        else:
            state_count += count
    var results = List[_NumericSelftestResult]()
    results.append(
        _collect_numeric_phase(
            repository_root,
            manifest,
            "optimizer_apply_kat",
            numeric_mode,
            variant + "/" + prefix + "/master_parameters",
            prefix + "_next_parameters",
            prefix + "_optimizer_tolerance",
            parameters,
            parameter_count,
        )
    )
    results.append(
        _collect_numeric_phase(
            repository_root,
            manifest,
            "optimizer_apply_kat",
            numeric_mode,
            variant + "/" + prefix + "/optimizer_state",
            prefix + "_next_optimizer_state_tensorpack",
            prefix + "_optimizer_tolerance",
            state,
            state_count,
        )
    )
    return results^


def execute_and_publish_model_optimizer_step[
    Ops: ModelOptimizerOps
](
    mut joined: _JoinedModelOptimizerFixture[Ops],
    prepared: _PreparedOptimizerFixture,
    refusal_prefix: String,
    generation_mismatch_suffix: String,
) raises OperationFailure -> ModelCheckpointPublication:
    try:
        _ = joined.trainer.apply_supplied_gradients(
            joined.authority,
            prepared.gradient_records,
            prepared.gradient_payload.reference().sha256(),
        )
    except error:
        raise _io(refusal_prefix + "_execution_refused:" + error.message())
    if (
        joined.trainer.parameter_generation_id() != prepared.next_generation
        or joined.trainer.has_forward_cache()
    ):
        raise _io(
            refusal_prefix + "_execution_refused:" + generation_mismatch_suffix
        )
    try:
        return joined.trainer.publish_checkpoint(prepared.configuration)
    except error:
        raise _io(refusal_prefix + "_execution_refused:" + String(error))


def _execute_model_optimizer_step[
    Ops: ModelOptimizerOps
](
    mut joined: _JoinedModelOptimizerFixture[Ops],
    prepared: _PreparedOptimizerFixture,
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
    refusal_prefix: String,
) raises OperationFailure -> List[_NumericSelftestResult]:
    var saved = execute_and_publish_model_optimizer_step(
        joined,
        prepared,
        refusal_prefix,
        "generation_or_unrequested_forward_mismatch",
    )
    if saved.update_count != _decimal_extent(
        text(field(step, "exact_update_count"))
    ):
        raise _io(refusal_prefix + "_update_count_mismatch")
    return _collect_optimizer_outputs(
        repository_root,
        manifest,
        step,
        variant,
        numeric_mode,
        prepared.prefix,
        saved.parameters.bytes(),
        saved.optimizer.state_tensorpack_bytes(),
    )


def _optimizer_variant_manifest(
    fixtures: _AuthenticatedSelftestFixtures,
    projection: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
) raises OperationFailure -> RunnerJsonValue:
    var manifest = _json_value(
        fixtures.referenced_content(field(projection, "source_case_manifest"))
    )
    if text(field(manifest, "numeric_mode")) != numeric_mode or text(
        field(manifest, "roster_id")
    ) != ("2a" if variant == "adamw32" else "3"):
        raise _io("selftest_optimizer_case_identity_mismatch")
    return manifest^


def _dispatch_optimizer_fixture_step(
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
    target: ExecutionTarget,
) raises OperationFailure -> List[_NumericSelftestResult]:
    var prepared = _prepare_optimizer_fixture(
        repository_root, manifest, step, variant, numeric_mode
    )
    if target.is_cpu():
        if numeric_mode == "bf16":
            var joined = _prepare_cpu_optimizer_fixture[DType.bfloat16](
                repository_root, manifest, prepared
            )
            return _execute_model_optimizer_step(
                joined,
                prepared,
                repository_root,
                manifest,
                step,
                variant,
                numeric_mode,
                "selftest_optimizer",
            )
        var joined = _prepare_cpu_optimizer_fixture[DType.float32](
            repository_root, manifest, prepared
        )
        return _execute_model_optimizer_step(
            joined,
            prepared,
            repository_root,
            manifest,
            step,
            variant,
            numeric_mode,
            "selftest_optimizer",
        )
    comptime if has_accelerator():
        var device = target.selected_device().value()
        if numeric_mode == "bf16":
            var joined = _prepare_gpu_optimizer_fixture[DType.bfloat16](
                repository_root,
                manifest,
                prepared,
                device.native_ordinal,
                device.native_api,
            )
            return _execute_model_optimizer_step(
                joined,
                prepared,
                repository_root,
                manifest,
                step,
                variant,
                numeric_mode,
                "selftest_max_optimizer",
            )
        var joined = _prepare_gpu_optimizer_fixture[DType.float32](
            repository_root,
            manifest,
            prepared,
            device.native_ordinal,
            device.native_api,
        )
        return _execute_model_optimizer_step(
            joined,
            prepared,
            repository_root,
            manifest,
            step,
            variant,
            numeric_mode,
            "selftest_max_optimizer",
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _run_optimizer_fixture_mode(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    numeric_mode: String,
    target: ExecutionTarget,
) raises OperationFailure -> List[_NumericSelftestResult]:
    var row = _optimizer_row(fixtures, numeric_mode)
    var variants = array(field(field(row, "comparison"), "variants"))
    var names: List[String] = ["adamw32", "hybrid_blockwise_adamw8bit"]
    if len(variants) != len(names):
        raise _io("selftest_optimizer_variant_inventory_incomplete")
    var results = List[_NumericSelftestResult]()
    for variant_index in range(len(variants)):
        var variant = names[variant_index]
        if text(field(variants[variant_index], "optimizer_variant")) != variant:
            raise _io("selftest_optimizer_variant_order_mismatch")
        var manifest = _optimizer_variant_manifest(
            fixtures, variants[variant_index], variant, numeric_mode
        )
        var steps = array(field(variants[variant_index], "steps"))
        if len(steps) != 4:
            raise _io("selftest_optimizer_apply_inventory_incomplete")
        for step_index in range(len(steps)):
            if text(field(steps[step_index], "apply_index")) != String(
                step_index + 1
            ):
                raise _io("selftest_optimizer_apply_order_mismatch")
            var collected = _dispatch_optimizer_fixture_step(
                repository_root,
                manifest,
                steps[step_index],
                variant,
                numeric_mode,
                target,
            )
            for idx in range(len(collected)):
                results.append(collected[idx].copy())
    return results^


def execute_optimizer_selftests(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    selected_mode: String = "",
) raises OperationFailure -> List[_NumericSelftestResult]:
    var results = List[_NumericSelftestResult]()
    var modes = _selftest_numeric_modes(
        selected_mode, "selftest_optimizer_route_missing"
    )
    for numeric_mode in modes:
        var mode_results = _run_optimizer_fixture_mode(
            repository_root, fixtures, numeric_mode, ExecutionTarget.cpu()
        )
        for idx in range(len(mode_results)):
            results.append(mode_results[idx].copy())
    return results^


def execute_max_gpu_optimizer_selftests(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    numeric_mode: String,
    native_ordinal: Int = 0,
    native_api: String = "hip",
) raises OperationFailure -> List[_NumericSelftestResult]:
    if numeric_mode != "fp32" and numeric_mode != "bf16":
        raise _io("selftest_max_optimizer_mode_not_selected")
    var device = PrivateMaxGpuDeviceSelection(
        native_ordinal, native_api, True, False
    )
    return _run_optimizer_fixture_mode(
        repository_root,
        fixtures,
        numeric_mode,
        ExecutionTarget.max_gpu(Optional(device)),
    )
