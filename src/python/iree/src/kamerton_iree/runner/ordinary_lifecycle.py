"""Exported-StableHLO lifecycle execution (init, apply-optimizer, train-step, train)."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from operator import call
from pathlib import Path
from typing import Any

from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_canonical.runner.protocol.update_records import state_identity
from kamerton_canonical.tensorpack import TensorDType
from kamerton_python_shared.runner.record_projection import ProducerFactsFields, content_identity
from kamerton_python_shared.training.train_sequence import PreparedTrainSessionBase
from numpy.typing import NDArray

from ..engine.jax_exported import (
    ExportedResidentSession,
    ExportedScenarioManifest,
    ExportedSessionInputs,
    execute_exported_optimizer_step,
    export_configuration_stablehlo_bundle,
)
from ..kernels.execution_owner import KernelExecutionOwner
from .ordinary_admission import (
    admit_configuration,
    array_to_record,
    artifact_budget,
    encode_records,
    parameter_budget,
    read_authenticated_artifacts,
    require_admitted_host_capacity,
    validate_artifact_declarations,
)
from .ordinary_identity import current_producer_expectations, current_producer_facts
from .ordinary_provenance import phase_snapshot
from .ordinary_report import (
    OrdinaryLifecycleEvidence,
    captured_output_references,
    graph_report,
    output_destinations,
)
from .ordinary_route import (
    GraphAdmissionError,
    _authenticate_executed_routes,
    private_route_expectation,
)
from .ordinary_state_codec import (
    PreparedTrainingInputs,
    StateOutputSpec,
    encode_state_outputs,
    execute_init,
    next_generation_id,
    prepare_training_inputs,
)

_SOURCE_ROOT = Path(__file__).resolve().parents[6]


def _step_linear(
    session: ExportedResidentSession, batch_in: NDArray[Any], batch_tgt: NDArray[Any]
) -> Callable[[], float]:
    loss = session.step_train(batch_in, batch_tgt)
    return lambda: loss


def _step_cyclic(
    session: ExportedResidentSession, batch_in: NDArray[Any], batch_tgt: NDArray[Any]
) -> Callable[[], float]:
    session.step_train_resident(batch_in, batch_tgt)
    return session.read_last_loss


@dataclass(frozen=True, slots=True)
class CapturedLifecycleExecution:
    """Published lifecycle artifacts and exact provenance summary."""

    payloads: dict[str, bytes]
    train_steps: tuple[dict[str, object], ...]
    incoming_generation_id: str
    outgoing_generation_id: str
    before_update_count: int
    completed_steps: int
    source_state_configuration_sha256: str

    @property
    def after_update_count(self) -> int:
        return self.before_update_count + self.completed_steps


class PreparedExportedTraining(
    PreparedTrainSessionBase[CapturedLifecycleExecution, Callable[[], float]]
):
    """Compile once and execute resident train steps over one ExportedResidentSession."""

    def __init__(self, inputs: PreparedTrainingInputs) -> None:
        if inputs.admitted.request.verb != "train" or not inputs.batches:
            raise GraphAdmissionError("prepared IREE training requires a nonempty train request")
        self._inputs = inputs
        declarations = {item.name: item for item in inputs.admitted.request.inputs}
        pair_sources = tuple(
            (declarations[in_role], declarations[tgt_role])
            for in_role, tgt_role in inputs.step_roles
        )
        self._init_train_tracker(
            pair_sources,
            step_count=inputs.step_count,
            cyclic=inputs.cyclic,
            read_loss=call,
        )
        self._step_batch = _step_cyclic if inputs.cyclic else _step_linear
        self._current_gen = inputs.incoming_generation_id
        self._closed = False
        self._temp_dir = tempfile.TemporaryDirectory(prefix="kamerton-iree-train-")
        self._owner = KernelExecutionOwner()
        self._session: ExportedResidentSession | None = None
        try:
            manifest = export_configuration_stablehlo_bundle(
                _SOURCE_ROOT,
                inputs.admitted.request.configuration_json,
                Path(self._temp_dir.name),
                include_optimizer=True,
            )
            with self._owner.activate():
                first_in, first_tgt = inputs.batches[0]
                self._session = ExportedResidentSession(
                    manifest,
                    ExportedSessionInputs(
                        inputs.parameters_by_name,
                        first_in,
                        first_tgt,
                        optimizer_state_by_name=inputs.state_arrays,
                        cohort_activity=inputs.cohort_activity,
                    ),
                )
                _authenticate_executed_routes(self._session.graph_routes())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._tracker.clear()
            if self._session is not None:
                self._session.close()
                self._session = None
            self._owner.close()
            self._temp_dir.cleanup()

    def _require_active(self) -> ExportedResidentSession:
        if self._closed or self._finished or self._session is None:
            raise RuntimeError("prepared IREE training is closed or finalized")
        return self._session

    def run(self, count: int) -> None:
        self._require_active()
        with self._owner.activate():
            super().run(count)

    def _advance(self, ordinal: int) -> None:
        session = self._require_active()
        pair_ordinal = self._tracker.pair_ordinal(ordinal)
        batch_in, batch_tgt = self._inputs.batches[pair_ordinal]
        incoming = self._current_gen
        loss_reader = self._step_batch(session, batch_in, batch_tgt)
        next_updates = self._inputs.previous_update_count + ordinal + 1
        outgoing = next_generation_id(
            incoming, self._inputs.admitted.configuration_sha256, next_updates
        )
        self._current_gen = outgoing
        self._tracker.record_step(
            ordinal, loss_reader, incoming_generation=incoming, outgoing_generation=outgoing
        )

    def _capture_final(self, completed: int) -> CapturedLifecycleExecution:
        session = self._require_active()
        with self._owner.activate():
            final_params = session.read_parameters()
            final_state = session.read_state()
            steps = tuple(self._tracker.finalize_steps(outgoing_generation=self._current_gen))
        final_updates = self._inputs.previous_update_count + completed
        payloads = encode_state_outputs(
            self._inputs.admitted,
            StateOutputSpec(
                final_params,
                final_state,
                self._current_gen,
                final_updates,
                self._inputs.ledger_bytes,
            ),
        )
        return CapturedLifecycleExecution(
            payloads=payloads,
            train_steps=steps,
            incoming_generation_id=self._inputs.incoming_generation_id,
            outgoing_generation_id=self._current_gen,
            before_update_count=self._inputs.previous_update_count,
            completed_steps=completed,
            source_state_configuration_sha256=self._inputs.source_state_configuration_sha256,
        )


def captured_lifecycle_report(
    inputs: PreparedTrainingInputs,
    capture: CapturedLifecycleExecution,
    destinations: dict[str, Path],
    facts: ProducerFactsFields,
) -> tuple[dict[Path, bytes], EngineReport]:
    """Assemble final protocol report and artifact map for train/train-step/apply-optimizer."""
    request = inputs.admitted.request
    outputs = captured_output_references(request, capture.payloads)
    update_evidence: dict[str, object] = {
        "before": state_identity(
            request.inputs,
            capture.incoming_generation_id,
            after=False,
            update_count=capture.before_update_count,
        ),
        "after": state_identity(
            outputs,
            capture.outgoing_generation_id,
            after=True,
            update_count=capture.after_update_count,
        ),
        "freeze_selection_artifact_identity": content_identity(
            inputs.sources["freeze_selection"].reference
        ),
    }
    snapshots: tuple[dict[str, object], ...] = ()
    if request.verb == "train-step":
        grad_ref = next(item for item in outputs if item.name == "gradient_snapshot")
        snapshots = (
            phase_snapshot(
                (request, "train-step", request.inputs),
                inputs.admitted.configuration,
                facts,
                inputs.parameter_identity,
                (grad_ref, capture.payloads["gradient_snapshot"]),
            ),
        )
    evidence = OrdinaryLifecycleEvidence(
        capture.train_steps, update_evidence, capture.source_state_configuration_sha256
    )
    report = graph_report(request, outputs, snapshots=snapshots, lifecycle_evidence=evidence)
    return {destinations[name]: data for name, data in capture.payloads.items()}, report


def _capture_step_gradients(
    inputs: PreparedTrainingInputs,
    manifest: ExportedScenarioManifest,
    storage_dtype: TensorDType,
) -> tuple[dict[str, NDArray[Any]], dict[str, bytes]]:
    configuration = inputs.admitted.configuration
    batch_in, batch_tgt = inputs.batches[0]
    with ExportedResidentSession(
        manifest, ExportedSessionInputs(inputs.parameters_by_name, batch_in, batch_tgt)
    ) as session:
        graph = session.capture_graph_step(batch_in, batch_tgt)
    _authenticate_executed_routes(graph.routes)
    gradients = graph.parameter_gradients
    extra = {
        "output": encode_records(
            (
                array_to_record(
                    "output",
                    graph.forward_arrays["activation_cache.output_projection"],
                    storage_dtype,
                ),
            ),
            artifact_budget(configuration, "output"),
        ),
        "backward_output": encode_records(
            (
                array_to_record("loss", graph.loss, TensorDType.FP32),
                array_to_record("input_gradient", graph.input_gradient, storage_dtype),
            ),
            artifact_budget(configuration, "backward_output"),
        ),
        "gradient_snapshot": encode_records(
            (
                array_to_record(name, gradients[name], TensorDType.FP32)
                for name in manifest.parameter_names
            ),
            parameter_budget(configuration),
        ),
    }
    return gradients, extra


def _execute_apply_or_step(inputs: PreparedTrainingInputs) -> CapturedLifecycleExecution:
    request = inputs.admitted.request
    configuration = inputs.admitted.configuration
    storage_dtype = (
        TensorDType.BF16
        if configuration.execution_configuration.storage_dtype == "bf16"
        else TensorDType.FP32
    )
    with tempfile.TemporaryDirectory(prefix="kamerton-iree-step-") as temp_dir:
        manifest = export_configuration_stablehlo_bundle(
            _SOURCE_ROOT, request.configuration_json, Path(temp_dir), include_optimizer=True
        )
        owner = KernelExecutionOwner()
        try:
            with owner.activate():
                if inputs.gradients_by_name is not None:
                    gradients = inputs.gradients_by_name
                    extra_payloads: dict[str, bytes] = {}
                else:
                    gradients, extra_payloads = _capture_step_gradients(
                        inputs, manifest, storage_dtype
                    )
                opt = execute_exported_optimizer_step(
                    manifest,
                    inputs.parameters_by_name,
                    gradients,
                    inputs.state_arrays,
                    inputs.cohort_activity,
                )
                _authenticate_executed_routes(opt.routes)
        finally:
            owner.close()
    next_updates = inputs.previous_update_count + 1
    next_gen = next_generation_id(
        inputs.incoming_generation_id, inputs.admitted.configuration_sha256, next_updates
    )
    payloads = {
        **extra_payloads,
        **encode_state_outputs(
            inputs.admitted,
            StateOutputSpec(
                opt.parameters, opt.state_arrays, next_gen, next_updates, inputs.ledger_bytes
            ),
        ),
    }
    return CapturedLifecycleExecution(
        payloads=payloads,
        train_steps=(),
        incoming_generation_id=inputs.incoming_generation_id,
        outgoing_generation_id=next_gen,
        before_update_count=inputs.previous_update_count,
        completed_steps=1,
        source_state_configuration_sha256=inputs.source_state_configuration_sha256,
    )


def execute_ordinary_lifecycle(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Execute init, apply-optimizer, train-step, or train with report-last publication."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryArtifactTransaction(request.output_directory, directory, report_path)
    artifacts: dict[Path, bytes] = {}
    try:
        if request.verb not in ("init", "train", "train-step", "apply-optimizer"):
            raise GraphAdmissionError("ordinary lifecycle dispatch requires an implemented verb")
        admitted = admit_configuration(payload, request.verb, private_route_expectation(request))
        validate_artifact_declarations(admitted.request)
        require_admitted_host_capacity(admitted.configuration)
        destinations = output_destinations(admitted.request, directory, publication)
        expectations = current_producer_expectations()
        if request.verb == "init":
            sources = read_authenticated_artifacts(admitted.request, directory)
            payloads = execute_init(admitted, sources)
            outputs = captured_output_references(admitted.request, payloads)
            if current_producer_expectations() != expectations:
                raise RuntimeError("ordinary source/runtime identity changed before publication")
            report = graph_report(admitted.request, outputs)
            artifacts = {destinations[name]: data for name, data in payloads.items()}
        else:
            facts = current_producer_facts()
            inputs = prepare_training_inputs(admitted, directory, facts)
            if request.verb == "train":
                with PreparedExportedTraining(inputs) as prepared:
                    prepared.run(prepared.work_limit)
                    capture = prepared.finish()
            else:
                capture = _execute_apply_or_step(inputs)
            if current_producer_expectations() != expectations:
                raise RuntimeError("ordinary source/runtime identity changed before publication")
            artifacts, report = captured_lifecycle_report(inputs, capture, destinations, facts)
    except Exception as error:
        report = graph_report(request, (), error=error)
    publication.publish(artifacts, serialize_report(report))
    return report
