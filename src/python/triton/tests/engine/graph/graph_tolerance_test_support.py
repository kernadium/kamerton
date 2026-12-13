"""TOL-001's verdicts on the BF16 graph tests: limits derived from the canonical traces of the
test's own graph, a role reported as not judged when its limit cannot catch a wrong answer."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import torch
from kamerton_canonical.configuration import ConfigurationRecord as CanonicalConfiguration
from kamerton_canonical.data_type import FloatTensor, Target
from kamerton_canonical.diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from kamerton_canonical.diagnostics.tolerance_comparison_identity import gradient_trace_site
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
    numeric_comparison_diagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.engine import BackwardRequest
from kamerton_canonical.engine import ForwardResult as CanonicalForwardResult
from kamerton_canonical.engine import backward as canonical_backward
from kamerton_canonical.engine.activation_cache import seal_activation_record
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)

from kamerton_triton.configuration import AdmittedConfiguration, NumericDataType
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.engine.cache.activation_cache import ActivationCache
from kamerton_triton.engine.cache.cache_persistence import capture_cache_records
from kamerton_triton.tensorpack import TensorRecord
from tests.engine.graph.graph_forward_test_support import (
    canonical_bfloat16_forward_of,
    host_parameters,
    torch_graph_backward_reference,
    torch_graph_reference,
)

# The reason TOL-001 gives a role whose limit accepts a wrong answer: the role is not judged.
WRONG_ANSWER_NOT_REJECTED: Final = "wrong_answer_control_not_rejected"
OUTPUT_ROLE: Final = "output_projection"
LOSS_ROLE: Final = "loss"
INPUT_GRADIENT_ROLE: Final = "input_projection.input_gradient"


@dataclass(frozen=True, slots=True)
class CanonicalBfloat16Judge:
    """TOL-001 limits derived from the canonical BF16 traces of one graph, and its canonical stores.

    A role is judged only when its limit rejects the wrong answers an exact comparison caught:
    each output element halved, a gradient or loss negated or doubled. A role whose limit accepts
    one of them gets NoEvidence, never a pass.
    """

    comparisons: Mapping[str, ComparisonToleranceAsset]
    golden: Mapping[str, np.ndarray]

    def diagnostic(self, role: str, candidate: np.ndarray) -> NumericComparisonDiagnostic:
        """TOL-001's normwise verdict on one store, with the BF16 mismatch gate for BF16 stores."""

        comparison = self.comparisons[role]
        golden = self.golden[role]
        values = np.asarray(candidate, dtype=np.float32).reshape(golden.shape)
        in_bfloat16 = comparison.numeric_mode == "bf16"
        return numeric_comparison_diagnostic(
            comparison_id=role,
            golden=golden.astype(np.float64),
            candidate=values.astype(np.float64),
            absolute_limit=comparison.concrete_absolute_floor,
            relative_accumulation_limit=comparison.relative_accumulation_limit,
            golden_bf16_codes=_bfloat16_codes(golden) if in_bfloat16 else None,
            candidate_bf16_codes=_bfloat16_codes(values) if in_bfloat16 else None,
            comparison_asset=comparison if in_bfloat16 else None,
        )

    def verdict(self, role: str, actual: torch.Tensor) -> NumericComparisonDiagnostic | NoEvidence:
        """The diagnostic of one engine store, or NoEvidence when its role cannot be judged."""

        if any(self.diagnostic(role, wrong).passed for wrong in self._wrong_answers(role)):
            return NoEvidence(
                status="no_evidence",
                reason_id=WRONG_ANSWER_NOT_REJECTED,
                unresolved_requirement_ids=(role,),
            )
        return self.diagnostic(role, actual.detach().to(torch.float32).cpu().numpy())

    def _wrong_answers(self, role: str) -> tuple[np.ndarray, ...]:
        golden = self.golden[role]
        if role != OUTPUT_ROLE:
            return (-golden, 2 * golden)
        halved = []
        for index in range(golden.size):
            wrong = golden.copy().reshape(-1)
            wrong[index] /= 2
            halved.append(wrong.reshape(golden.shape))
        return tuple(halved)


def canonical_bfloat16_judge(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
    target: torch.Tensor | None = None,
    engine_cache: ActivationCache | None = None,
) -> CanonicalBfloat16Judge:
    """Judge the graph output, and with a target the loss and every gradient, under TOL-001.

    With the engine's own forward cache, the backward roles are judged against the canonical
    backward run from that cache's stores, so each phase is judged on its own inputs.
    """

    stores = None
    if engine_cache is not None:
        stores = {
            record.name.removeprefix("activation_cache."): _record_values(record)
            for record in capture_cache_records(configuration, registry, engine_cache)
        }
    return canonical_bfloat16_judge_of(
        configuration, host_parameters(registry), input_tensor, target, stores
    )


def canonical_bfloat16_judge_of(
    configuration: AdmittedConfiguration,
    parameters: dict[str, FloatTensor],
    input_tensor: torch.Tensor,
    target: torch.Tensor | None = None,
    forward_stores: Mapping[str, np.ndarray] | None = None,
) -> CanonicalBfloat16Judge:
    """The same judge from host parameter values and, optionally, an engine's forward stores."""

    canonical_configuration, _, forward_result = canonical_bfloat16_forward_of(
        configuration, parameters, input_tensor, trace=True
    )
    model = canonical_configuration.model_configuration
    workload = canonical_configuration.workload_configuration
    assert workload is not None and forward_result.numeric_trace is not None
    phases = [
        derive_graph_phase_tolerance_asset(
            model, workload, "canonical_forward_v1", "bf16", forward_result.numeric_trace
        )
    ]
    golden: dict[str, np.ndarray] = {OUTPUT_ROLE: np.asarray(forward_result.output)}
    if target is not None:
        if forward_stores is not None:
            forward_result = _from_forward_stores(
                canonical_configuration, forward_result, forward_stores
            )
        backward_result = canonical_backward(
            model,
            workload,
            parameters,
            forward_result,
            BackwardRequest(
                cast(Target, np.array(target.detach().cpu().numpy(), order="C", copy=True)),
                configuration.configuration_sha256,
            ),
        )
        assert backward_result.numeric_trace is not None
        phases.append(
            derive_graph_phase_tolerance_asset(
                model, workload, "canonical_backward_v1", "bf16", backward_result.numeric_trace
            )
        )
        golden[LOSS_ROLE] = np.asarray(backward_result.loss)
        golden[INPUT_GRADIENT_ROLE] = np.asarray(backward_result.input_gradient)
        for name, value in backward_result.gradient_registry.entries.items():
            golden[gradient_trace_site(name)] = np.asarray(value)
    comparisons = {
        item.comparison_id: item
        for phase in phases
        for item in phase.comparisons
        if item.comparison_id in golden
    }
    return CanonicalBfloat16Judge(
        comparisons,
        {role: np.asarray(value, dtype=np.float32) for role, value in golden.items()},
    )


def _bfloat16_codes(values: np.ndarray) -> np.ndarray:
    words = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return (words >> 16).astype(np.uint16)


def assert_judged_roles_pass(
    judge: CanonicalBfloat16Judge,
    actual: Mapping[str, torch.Tensor],
    required: frozenset[str],
) -> None:
    """Each role TOL-001 can judge passes, a role it cannot judge is NoEvidence (never a pass),
    and the required roles are among those judged."""

    judged = set()
    for role, tensor in actual.items():
        verdict = judge.verdict(role, tensor)
        if type(verdict) is NoEvidence:
            assert verdict.reason_id == WRONG_ANSWER_NOT_REJECTED, verdict
        else:
            assert verdict.passed, verdict
            judged.add(role)
    assert required <= judged, sorted(required - judged)


def graph_output_check(
    compute_dtype: NumericDataType,
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
) -> Callable[[torch.Tensor], None]:
    """Prepare the output check: FP32 against independent Torch; BF16 under TOL-001, whose limit
    must also reject the canonical output with its columns swapped."""

    if compute_dtype is NumericDataType.FP32:
        expected = torch_graph_reference(configuration, registry, input_tensor)

        def check_fp32(actual: torch.Tensor) -> None:
            torch.testing.assert_close(actual, expected, rtol=2.0e-5, atol=2.0e-6)

        return check_fp32
    judge = canonical_bfloat16_judge(configuration, registry, input_tensor)
    swapped = judge.golden[OUTPUT_ROLE][:, ::-1]

    def check_bfloat16(actual: torch.Tensor) -> None:
        assert_judged_roles_pass(judge, {OUTPUT_ROLE: actual}, frozenset())
        assert not judge.diagnostic(OUTPUT_ROLE, swapped).passed

    return check_bfloat16


OUTPUT_WEIGHT_GRADIENT_ROLE: Final = "output_projection.weight_gradient"
# The roles TOL-001 judges on every small test graph: a backward check that judged fewer would
# pass with no numeric evidence.
REQUIRED_BACKWARD_ROLES: Final = frozenset(
    {
        LOSS_ROLE,
        INPUT_GRADIENT_ROLE,
        "final_normalization.scale_gradient",
        OUTPUT_WEIGHT_GRADIENT_ROLE,
    }
)


def graph_backward_check(
    compute_dtype: NumericDataType,
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    inputs: tuple[torch.Tensor, torch.Tensor],
    engine_cache: ActivationCache,
) -> Callable[[torch.Tensor, torch.Tensor, Mapping[str, torch.Tensor]], None]:
    """Prepare the loss, input-gradient and parameter-gradient check: FP32 against independent
    Torch; BF16 under TOL-001 from the engine's own forward stores, which must judge the required
    roles and also reject the canonical output projection weight gradient negated."""

    input_tensor, target = inputs

    if compute_dtype is NumericDataType.FP32:
        expected = torch_graph_backward_reference(configuration, registry, input_tensor, target)

        def check_fp32(
            loss: torch.Tensor, input_gradient: torch.Tensor, gradients: Mapping[str, torch.Tensor]
        ) -> None:
            torch.testing.assert_close(loss, expected.loss, rtol=2.0e-4, atol=2.0e-5)
            torch.testing.assert_close(
                input_gradient, expected.input_gradient, rtol=2.0e-4, atol=2.0e-5
            )
            for name, gradient in gradients.items():
                torch.testing.assert_close(
                    gradient, expected.gradients[name], rtol=2.0e-4, atol=2.0e-5
                )

        return check_fp32
    judge = canonical_bfloat16_judge(configuration, registry, input_tensor, target, engine_cache)
    negated = -judge.golden[OUTPUT_WEIGHT_GRADIENT_ROLE]

    def check_bfloat16(
        loss: torch.Tensor, input_gradient: torch.Tensor, gradients: Mapping[str, torch.Tensor]
    ) -> None:
        actual = {
            LOSS_ROLE: loss,
            INPUT_GRADIENT_ROLE: input_gradient,
            **{gradient_trace_site(name): gradient for name, gradient in gradients.items()},
        }
        assert_judged_roles_pass(judge, actual, REQUIRED_BACKWARD_ROLES)
        assert not judge.diagnostic(OUTPUT_WEIGHT_GRADIENT_ROLE, negated).passed

    return check_bfloat16


def graph_loss_check(
    compute_dtype: NumericDataType,
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    inputs: tuple[torch.Tensor, torch.Tensor],
    engine_cache: ActivationCache,
) -> Callable[[torch.Tensor], None]:
    """Prepare the loss check alone: FP32 against independent Torch; BF16 under TOL-001 from the
    engine's own forward stores, which must judge the loss and also reject it negated."""

    input_tensor, target = inputs

    if compute_dtype is NumericDataType.FP32:
        expected = torch_graph_backward_reference(configuration, registry, input_tensor, target)

        def check_fp32(loss: torch.Tensor) -> None:
            torch.testing.assert_close(loss, expected.loss, rtol=2.0e-4, atol=2.0e-5)

        return check_fp32
    judge = canonical_bfloat16_judge(configuration, registry, input_tensor, target, engine_cache)
    negated = -judge.golden[LOSS_ROLE]

    def check_bfloat16(loss: torch.Tensor) -> None:
        assert_judged_roles_pass(judge, {LOSS_ROLE: loss}, frozenset({LOSS_ROLE}))
        assert not judge.diagnostic(LOSS_ROLE, negated).passed

    return check_bfloat16


def _from_forward_stores(
    configuration: CanonicalConfiguration,
    forward_result: CanonicalForwardResult,
    stores: Mapping[str, np.ndarray],
) -> CanonicalForwardResult:
    """The canonical forward result with its retained stores replaced by an engine's stores."""

    record = forward_result.activation_record
    residual = stores["residual_stream"]
    blocks = []
    for block in record.blocks:
        prefix = f"blocks.{block.block_number:08d}."
        normalization = dataclasses.replace(
            block.normalization,
            residual_stream=_frozen(residual, np.float32),
            inverse_root_mean_square=_frozen(
                stores[prefix + "inverse_root_mean_square"], np.float64
            ),
        )
        blocks.append(
            dataclasses.replace(
                block,
                normalization=normalization,
                normalized=_frozen(stores[prefix + "normalized_residual_stream"], np.float32),
                up_projection=_frozen(stores[prefix + "up_projection"], np.float32),
                gate_projection=_frozen(stores[prefix + "gate_projection"], np.float32),
                gated_activation=_frozen(stores[prefix + "gated_activation"], np.float32),
                next_residual_stream=_frozen(stores[prefix + "next_residual_stream"], np.float32),
            )
        )
        residual = stores[prefix + "next_residual_stream"]
    final_normalization = dataclasses.replace(
        record.final_normalization,
        residual_stream=_frozen(residual, np.float32),
        inverse_root_mean_square=_frozen(
            stores["final_normalization.inverse_root_mean_square"], np.float64
        ),
    )
    output = _frozen(stores["output_projection"], np.float32)
    workload = configuration.workload_configuration
    assert workload is not None
    sealed = seal_activation_record(
        configuration.model_configuration,
        workload,
        dataclasses.replace(
            record,
            input_tensor=_frozen(stores["input"], np.float32),
            output=output,
            blocks=tuple(blocks),
            final_normalization=final_normalization,
            final_normalized=_frozen(stores["final_normalization"], np.float32),
        ),
    )
    return dataclasses.replace(forward_result, output=output, activation_record=sealed)


def _frozen(values: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def _record_values(record: TensorRecord) -> np.ndarray:
    if record.element_data_type is ElementDataType.BF16:
        words = np.frombuffer(record.payload, dtype="<u2").astype(np.uint32) << 16
        return words.view(np.float32).reshape(record.shape)
    return np.frombuffer(record.payload, dtype="<f4").reshape(record.shape).copy()
