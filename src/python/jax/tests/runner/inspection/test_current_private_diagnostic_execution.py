"""CPU-standing capture connection with the unselected public boundary preserved."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal, Never, cast

import jax.numpy as jnp
import pytest
from diagnostics.diagnostic_test_support import configuration_sha256
from engine.graph_test_support import (
    LossIdentity,
)
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import encode_tensor_records
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticEvidenceDisposition,
)
from kamerton_python_shared.diagnostics.raw.snapshots import DiagnosticInspectionRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT

from kamerton_jax import engine
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.diagnostics import (
    inspect,
)
from kamerton_jax.engine._tensor_record import output_record
from kamerton_jax.engine.cache.activation_cache import require_activation_cache
from kamerton_jax.engine.differentiation._diagnostic_backward import (
    CapturedBackwardInput,
    _require_selected_capture,
)
from kamerton_jax.engine.differentiation._diagnostic_capture_arrays import (
    CAPTURE_SIGNAL_GROUPS,
    DiagnosticCaptureArrays,
    DiagnosticReverseArrays,
)
from kamerton_jax.engine.differentiation.autodiff_configuration import backward_with_jax_grad
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.inspection._diagnostic_capture_execution import (
    execute_private_diagnostic_backward,
)
from runner.graph.test_current_ordinary_graph import _graph_document, _standing
from runner.inspection.private_capture_test_support import private_capture_fixture


def _selection(directory: Path, payload: bytes) -> RequestArtifactReference:
    path = directory / "capture.json"
    path.write_bytes(payload)
    return RequestArtifactReference(
        name="diagnostic_capture_selection",
        contract_id=PROTOCOL_FORMAT[0],
        media_type=PROTOCOL_FORMAT[1],
        path=path.name,
        byte_count=str(len(payload)),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _bits(view: TensorView) -> bytes:
    return encode_tensor_records(
        (
            output_record(
                "value", view, view.descriptor.shape_dimensions, view.descriptor.element_dtype
            ),
        ),
        ORDINARY_BUDGET,
    )


def _assert_selected_metrics(
    inspection: DiagnosticInspectionRequest,
    configuration: ConfigurationRecord,
    groups: tuple[str, ...],
) -> None:
    gradients = tuple(
        item
        for item in inspect(inspection).metrics
        if item.field.field_id.endswith("gradient_norm")
        and item.subject_id.level.value == "per_layer"
    )
    assert len(gradients) == configuration.model_configuration.block_count + 1
    assert (gradients[-1].disposition is DiagnosticEvidenceDisposition.OBSERVED) == (
        "output_gradient" in groups
    )
    assert all(
        (item.disposition is DiagnosticEvidenceDisposition.OBSERVED)
        == ("layer_activation_gradients" in groups)
        for item in gradients[:-1]
    )
    assert (inspection.engine_snapshot.per_sample_losses() is not None) == (
        "per_sample_losses" in groups
    )


class WhenPrivateCaptureConnectsTheActualReverse:
    @pytest.mark.parametrize(
        "loss",
        (
            pytest.param("mean_squared_error", id="mse"),
            pytest.param("softmax_cross_entropy", id="cross_entropy"),
        ),
    )
    @pytest.mark.parametrize(
        "compute",
        (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")),
    )
    @pytest.mark.parametrize(
        "groups",
        (
            pytest.param(CAPTURE_SIGNAL_GROUPS, id="autodiff_all_groups"),
            pytest.param(("layer_activation_gradients",), id="autodiff_aligned"),
            pytest.param(("output_gradient",), id="autodiff_output"),
        ),
    )
    def should_preserve_objective_and_gradient_bytes_when_selected_snapshot_is_connected(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        loss: LossIdentity,
        compute: Literal["fp32", "bf16"],
        groups: tuple[str, ...],
    ) -> None:
        # Given: real owners and one authenticated selected JSON leaf, with CPU device standing
        configuration, parameters, produced, baseline_forward, target = private_capture_fixture(
            monkeypatch, loss, compute, configuration_id="jax_grad"
        )
        reference = _selection(
            tmp_path, json.dumps({"signal_groups": groups}, separators=(",", ":")).encode()
        )
        monkeypatch.setattr(engine, "forward", lambda *_a, **_k: pytest.fail("graph replay"))

        # When: the single jax_grad driver creates private gradients and inspection evidence
        captured = execute_private_diagnostic_backward(
            reference, tmp_path, CapturedBackwardInput(configuration, parameters, produced, target)
        )
        baseline = backward_with_jax_grad(configuration, parameters, baseline_forward, target)

        # Then: existing TensorPack bytes agree, and final metrics preserve independent ports
        assert _bits(captured.backward.loss) == _bits(baseline.loss)
        assert _bits(captured.backward.input_gradient) == _bits(baseline.input_gradient)
        assert tuple(_bits(item.tensor_view) for item in captured.backward.gradient_registry) == (
            tuple(_bits(item.tensor_view) for item in baseline.gradient_registry)
        )
        _assert_selected_metrics(captured.inspection, configuration, groups)
        with pytest.raises(KernelError) as consumed:
            require_activation_cache(
                produced.activation_cache,
                configuration_sha256(configuration),
                parameters,
                "private_capture",
            )
        assert consumed.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE


class WhenDiagnosticCaptureUsesTheSameCachedRules:
    def should_match_same_rule_cached_route_when_both_connections_use_the_same_inputs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Given: equivalent one-use residual owners and all selected same-run signals
        configuration, parameters, produced, cached, target = private_capture_fixture(monkeypatch)
        reference = _selection(
            tmp_path,
            json.dumps({"signal_groups": CAPTURE_SIGNAL_GROUPS}, separators=(",", ":")).encode(),
        )

        # When: private capture runs over both the live forward cache and a restored cache copy
        ordinary = execute_private_diagnostic_backward(
            reference, tmp_path, CapturedBackwardInput(configuration, parameters, produced, target)
        )
        restored = execute_private_diagnostic_backward(
            reference,
            tmp_path,
            CapturedBackwardInput(configuration, parameters, cached, target),
        )

        # Then: objective, gradients and complete content-bound snapshots agree exactly
        assert _bits(ordinary.backward.loss) == _bits(restored.backward.loss)
        assert _bits(ordinary.backward.input_gradient) == _bits(restored.backward.input_gradient)
        assert ordinary.inspection.engine_snapshot.snapshot_identity_sha256 == (
            restored.inspection.engine_snapshot.snapshot_identity_sha256
        )


class WhenPrivateCaptureRecoversAfterSnapshotFailure:
    def should_retain_cache_authority_when_snapshot_capture_fails_before_claim(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Given: valid selected reverse inputs and a snapshot boundary that cannot commit
        configuration, parameters, produced, _unused, target = private_capture_fixture(
            monkeypatch, configuration_id="jax_grad"
        )
        reference = _selection(tmp_path, b'{"signal_groups":["output_gradient"]}')
        inputs = CapturedBackwardInput(configuration, parameters, produced, target)

        def refuse_snapshot(*_arguments: object) -> Never:
            assert (
                require_activation_cache(
                    produced.activation_cache,
                    configuration_sha256(configuration),
                    parameters,
                    "private_capture",
                )
                is produced.activation_cache
            )
            raise DiagnosticError("injected snapshot failure")

        # When: the real reverse finishes but the immutable snapshot cannot authenticate
        with monkeypatch.context() as patch:
            patch.setattr(
                "kamerton_jax.runner.inspection._diagnostic_capture_execution."
                "capture_diagnostic_inspection_request",
                refuse_snapshot,
            )
            with pytest.raises(DiagnosticError, match="injected snapshot failure"):
                execute_private_diagnostic_backward(reference, tmp_path, inputs)

        # Then: the same unclaimed graph authority recovers, without partial publication
        recovered = execute_private_diagnostic_backward(reference, tmp_path, inputs)
        assert recovered.inspection.engine_snapshot.parameter_generation_id == (
            parameters.parameter_generation_id
        )
        assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.json"]


class WhenPrivateCaptureChecksSelectedPorts:
    @pytest.mark.parametrize(
        "missing,extra",
        (
            pytest.param(True, False, id="missing_selected"),
            pytest.param(False, True, id="extra_unselected"),
        ),
    )
    def should_reject_incomplete_capture_when_reverse_ports_do_not_match_selection(
        self,
        missing: bool,
        extra: bool,
    ) -> None:
        # Given: the output-only selected port and an unchanged known-good capture
        output = jnp.asarray([[1.0]], dtype=jnp.float32)
        good = DiagnosticCaptureArrays(DiagnosticReverseArrays(None, None, output), None)
        groups = ("output_gradient",)
        assert _require_selected_capture(good, groups) is good
        mutated = DiagnosticCaptureArrays(
            DiagnosticReverseArrays(None, None, None if missing else output),
            output if extra else None,
        )

        # When: one selected output vanishes or an unselected group is retained
        with pytest.raises(RuntimeError, match="capture differs"):
            _require_selected_capture(mutated, groups)

        # Then: the independent good control still retains exactly its selected bytes
        assert _require_selected_capture(good, groups) is good


class WhenPrivateCaptureAuthenticatesSelection:
    @pytest.mark.parametrize(
        "payload,exit_code",
        (
            pytest.param(b'{ "signal_groups":["output_gradient"]}', 4, id="noncanonical"),
            pytest.param(b'{"signal_groups":["unknown"]}', 2, id="unknown_group"),
            pytest.param(b'{"signal_groups":[]}', 2, id="empty_groups"),
        ),
    )
    def should_leave_cache_unclaimed_when_authenticated_selection_is_invalid(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        payload: bytes,
        exit_code: int,
    ) -> None:
        # Given: otherwise valid graph authority and a malformed authenticated selection
        configuration, parameters, produced, _unused, target = private_capture_fixture(monkeypatch)
        reference = _selection(tmp_path, payload)
        monkeypatch.setattr(
            "kamerton_jax.runner.inspection._diagnostic_capture_execution.stage_captured_backward",
            lambda *_a, **_k: pytest.fail("invalid selection executed reverse"),
        )

        # When: admission receives invalid selection bytes or closed semantic fields
        with pytest.raises(OrdinaryRequestError) as refused:
            execute_private_diagnostic_backward(
                reference,
                tmp_path,
                CapturedBackwardInput(configuration, parameters, produced, target),
            )

        # Then: the existing failure classification fires before cache authority is claimed
        assert refused.value.exit_code == exit_code
        assert (
            require_activation_cache(
                produced.activation_cache,
                configuration_sha256(configuration),
                parameters,
                "private_capture",
            )
            is produced.activation_cache
        )

    def should_reject_digest_drift_when_bytes_change_after_selection_reference_is_bound(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Given: one correct reference with changed on-disk bytes
        configuration, parameters, produced, _unused, target = private_capture_fixture(monkeypatch)
        reference = _selection(tmp_path, b'{"signal_groups":["output_gradient"]}')
        (tmp_path / reference.path).write_bytes(b'{"signal_groups":["per_sample_losses"]}')

        # When: bounded shared byte authentication precedes private reverse execution
        with pytest.raises((OSError, ValueError)):
            execute_private_diagnostic_backward(
                reference,
                tmp_path,
                CapturedBackwardInput(configuration, parameters, produced, target),
            )

        # Then: no captured result or output artifact was published
        assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.json"]


class WhenPrivateCaptureRejectsUnsupportedGradientMode:
    def should_refuse_unsupported_configuration_id_when_private_capture_is_requested(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Given: a configuration naming an unsupported configuration_id instead of jax_grad
        configuration, parameters, produced, _unused, target = private_capture_fixture(
            monkeypatch, configuration_id="jax_grad"
        )
        unsupported = replace(
            configuration,
            execution_configuration=replace(
                configuration.execution_configuration, configuration_id="unsupported_route_id"
            ),
        )
        reference = _selection(tmp_path, b'{"signal_groups":["output_gradient"]}')

        # When: private capture authenticates the gradient configuration
        with pytest.raises(ValueError, match=r"^JAX configuration_id must select jax_grad$"):
            execute_private_diagnostic_backward(
                reference,
                tmp_path,
                CapturedBackwardInput(unsupported, parameters, produced, target),
            )

        # Then: no fallback mode or output artifact was published
        assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.json"]


class WhenPublicCaptureBindingRemainsUnselected:
    def should_publish_only_failure_report_when_ordinary_capture_is_requested(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Given: valid ordinary graph input and an explicitly declared proposed capture pair
        _standing(monkeypatch)
        document = _graph_document(tmp_path, "backward", "mean_squared_error")
        selection = _selection(tmp_path, b'{"signal_groups":["output_gradient"]}')
        inputs = cast(list[dict[str, object]], document["inputs"])
        outputs = cast(list[dict[str, object]], document["expected_outputs"])
        inputs.append(asdict(selection))
        outputs.append(
            {
                "name": "diagnostic_capture",
                "contract_id": TENSORPACK_FORMAT[0],
                "media_type": TENSORPACK_FORMAT[1],
                "path": "graph-outputs/capture.tpk",
            }
        )
        path = tmp_path / "graph-outputs/public-capture-report.json"

        # When: actual ordinary dispatch reaches the mandatory inactive binding boundary
        report = execute_ordinary_operation(json.dumps(document).encode(), tmp_path, path)

        # Then: report-last failure is retained, with no success or partial capture publication
        assert report.exit_code == 1 and report.status == "failed"
        assert report.error is not None
        assert report.error.reason_code == "operation_not_implemented"
        assert report.error.reached_route == "backward.diagnostic_capture"
        assert report.outputs == () and path.is_file()
        assert not (tmp_path / "graph-outputs/capture.tpk").exists()
