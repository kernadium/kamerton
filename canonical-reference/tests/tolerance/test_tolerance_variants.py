"""Private-profile cache authenticity and isolation from unchanged ordinary generation."""

import inspect
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    configuration_sha256,
    serialize_configuration,
)
from kamerton_canonical.data_type import immutable_float_tensor
from kamerton_canonical.engine import CachedForwardRequest, ForwardNumericRequest, forward
from kamerton_canonical.engine.inference import evaluate_forward
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.tolerance_arithmetic import TOLERANCE_PROFILES, ToleranceProfile
from kamerton_canonical.runner.artifacts.phase_artifacts import (
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import (
    ToleranceEvaluationSelection,
    evaluate_tolerance_variant,
    proposed_bfloat16_count,
)
from tests.engine.graph_test_support import configuration, parameters, workload
from tests.tolerance.test_tolerance_comparison import _asset


def _variant_inputs() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    return (
        immutable_float_tensor(np.asarray([[0.25, -1], [0.75, 2]], dtype=np.float32)),
        immutable_float_tensor(np.asarray([[1, -0.25], [0.25, -0.5]], dtype=np.float32)),
    )


_EXPECTED_EXPANDED_COUNT = 3


def test_should_count_exempt_words_when_deriving_uninstalled_bf16_count() -> None:
    # Given: the existing owning asset whose cancellation rail exempts coordinates.
    asset = _asset(bf16=True, cancellation_exempt=True).comparisons[0]
    original_gate = asset.bfloat16_discrete_gate
    center = np.asarray([0x3F80, 0x3F80], dtype=np.uint16)
    variants = dict.fromkeys(TOLERANCE_PROFILES, center)
    unchanged = proposed_bfloat16_count(asset, center, variants)
    assert original_gate is not None
    assert unchanged.permitted_count == original_gate.permitted_count
    variants["P"] = center + np.uint16(1)
    # When: retained finite words alone determine the unchanged stamped count formula.
    proposed = proposed_bfloat16_count(asset, center, variants)
    # Then: exemptions never remove count differences or mutate/clamp the original asset.
    assert asset.cancellation_exempt_flat_indices == (0, 1)
    assert proposed.variant_mismatch_counts == (0, 2, 0, 0)
    assert proposed.empirical_permitted_count == _EXPECTED_EXPANDED_COUNT
    assert proposed.permitted_count == _EXPECTED_EXPANDED_COUNT
    assert asset.bfloat16_discrete_gate is original_gate


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("set", id="set"),
        pytest.param("dtype", id="dtype"),
        pytest.param("finite", id="finite"),
        pytest.param("gate", id="gate"),
    ],
)
def test_should_refuse_unbound_count_when_retained_word_contract_is_invalid(defect: str) -> None:
    # Given: the owning BF16 asset and one invalid retained-data binding.
    asset = _asset(bf16=True).comparisons[0]
    center = np.asarray([0x3F80, 0x3F80], dtype=np.uint16)
    variants = dict.fromkeys(TOLERANCE_PROFILES, center)
    if defect == "set":
        del variants["P"]
    elif defect == "dtype":
        variants["P"] = cast(NDArray[np.uint16], np.asarray([1, 1], dtype=np.float32))
    elif defect == "finite":
        variants["P"] = np.asarray([0x7F80, 0x3F80], dtype=np.uint16)
    else:
        gate = asset.bfloat16_discrete_gate
        assert gate is not None
        asset = replace(asset, bfloat16_discrete_gate=replace(gate, permitted_count=100))
    # When: count derivation receives the invalid binding.
    with pytest.raises(CanonicalReferenceError):
        # Then: no count record substitutes for missing or altered owning evidence.
        proposed_bfloat16_count(asset, center, variants)


def _configuration() -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=configuration(output_bias=True),
        workload_configuration=workload(),
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="fixed_profile_test",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp64",
            storage_dtype="bf16",
            materialization_permission="none",
        ),
    )


@pytest.mark.parametrize("profile", TOLERANCE_PROFILES, ids=("A", "P", "F", "T"))
def test_should_reuse_own_stored_statistics_when_private_variant_runs_complete_graph(
    profile: ToleranceProfile,
) -> None:
    # Given: a small admitted graph, no saved engine output and no calibration outcome.
    config = _configuration()
    values = parameters(config.model_configuration)
    source, target = _variant_inputs()
    selection = ToleranceEvaluationSelection(profile, "source-profile")
    # When: the same private recipe evaluates twice with fresh one-use cache authorities.
    first = evaluate_tolerance_variant(config, values, source, target, selection)
    second = evaluate_tolerance_variant(config, values, source, target, selection)
    # Then: replay is exact, A/P/F retain FP32 statistics while T retains H2 binary64 statistics.
    assert first.forward._lifecycle_authority.tolerance_profile == profile
    assert first.forward._lifecycle_authority is not second.forward._lifecycle_authority
    retained = first.forward.activation_record.final_normalization.inverse_root_mean_square
    if profile != "T":
        np.testing.assert_array_equal(retained, retained.astype(np.float32).astype(np.float64))
    assert first.backward.input_gradient.tobytes() == second.backward.input_gradient.tobytes()
    for name, tensor in first.backward.gradient_registry.entries.items():
        assert tensor.tobytes() == second.backward.gradient_registry.entries[name].tobytes()
    stores = first.forward.numeric_trace
    assert stores is not None
    assert not any("silu_gate" in row.site for row in stores.stores)
    assert [row.site for row in stores.stores].count("output_projection") == 1
    digest = configuration_sha256(serialize_configuration(config))
    with pytest.raises(CanonicalReferenceError, match="consumed"):
        assert config.workload_configuration is not None
        backward(
            config.model_configuration,
            config.workload_configuration,
            values,
            first.forward,
            BackwardRequest(target, digest),
        )


def test_should_keep_wide_default_when_ordinary_request_evaluates_same_graph() -> None:
    # Given: ordinary API/request records with no tolerance-selection field.
    config = _configuration()
    values = parameters(config.model_configuration)
    source, _target = _variant_inputs()
    digest = configuration_sha256(serialize_configuration(config))
    assert config.workload_configuration is not None
    # When: existing generation constructs a cached BF16 logical-store evaluation.
    result = forward(
        config.model_configuration,
        config.workload_configuration,
        values,
        source,
        CachedForwardRequest("ordinary", digest, ForwardNumericRequest("bf16", True)),
    )
    # Then: no label/mode selection can silently turn the golden path into a variant.
    assert result._lifecycle_authority.tolerance_profile is None
    assert "profile" not in inspect.signature(evaluate_forward).parameters
    assert not hasattr(ForwardNumericRequest(), "tolerance_profile")


def test_should_refuse_mismatched_profile_authority_when_graph_cache_is_consumed() -> None:
    # Given: two legitimate separately owned private profile caches.
    config = _configuration()
    values = parameters(config.model_configuration)
    source, target = _variant_inputs()
    left = evaluate_tolerance_variant(
        config, values, source, target, ToleranceEvaluationSelection("A", "binding")
    )
    right = evaluate_tolerance_variant(
        config, values, source, target, ToleranceEvaluationSelection("P", "binding")
    )
    forged = replace(left.forward, _lifecycle_authority=right.forward._lifecycle_authority)
    digest = configuration_sha256(serialize_configuration(config))
    assert config.workload_configuration is not None
    # When: moving a recipe authority to another cache attempts an unadmitted join.
    with pytest.raises(CanonicalReferenceError):
        # Then: the graph refuses the mismatched cache authority.
        backward(
            config.model_configuration,
            config.workload_configuration,
            values,
            forged,
            BackwardRequest(target, digest),
        )


def test_should_refuse_invalid_recipe_when_private_selection_is_constructed() -> None:
    # Given: a forged type annotation outside the closed profile set.
    # When: the selection record receives the invalid profile.
    with pytest.raises(CanonicalReferenceError):
        # Then: construction refuses before any graph execution.
        ToleranceEvaluationSelection(cast(ToleranceProfile, "SGR"), "binding")


@pytest.mark.parametrize("profile", TOLERANCE_PROFILES, ids=("A", "P", "F", "T"))
def test_should_use_existing_phase_mapper_when_two_block_variant_retains_outputs(
    profile: ToleranceProfile,
) -> None:
    # Given: a tiny two-block source fixture, not the frozen measurement inputs.
    original = _configuration()
    config = replace(
        original, model_configuration=replace(original.model_configuration, block_count=2)
    )
    values = parameters(config.model_configuration)
    source = immutable_float_tensor(np.asarray([[0.25, -1], [0.75, 2]], dtype=np.float32))
    target = immutable_float_tensor(np.asarray([[1, -0.25], [0.25, -0.5]], dtype=np.float32))
    assert config.workload_configuration is not None
    # When: the private graph's own cache/store trace enters the existing exact phase mapper.
    result = evaluate_tolerance_variant(
        config, values, source, target, ToleranceEvaluationSelection(profile, "phase-source")
    )
    forward_sites = scen_forward_comparison_sites(
        config.model_configuration, config.workload_configuration, "benign_mse_output_bias"
    )
    backward_sites = scen_backward_comparison_sites(
        config.model_configuration, config.workload_configuration, "benign_mse_output_bias"
    )
    forward_records = forward_phase_records(
        config.model_configuration,
        config.workload_configuration,
        result.forward,
        variant_id="benign_mse_output_bias",
        comparison_sites=forward_sites,
    )
    backward_records = backward_phase_records(
        config.model_configuration,
        config.workload_configuration,
        result.backward,
        variant_id="benign_mse_output_bias",
        comparison_sites=backward_sites,
    )
    # Then: no parallel role mapper or omitted stored role is needed for the variant.
    assert tuple(record.name for record in forward_records.stored) == forward_sites
    assert tuple(record.name for record in backward_records.stored) == backward_sites


def test_should_evaluate_fp32_variant_and_refuse_mixed_store_when_mode_is_selected() -> None:
    # Given: an FP32 execution configuration and a mismatched compute/storage configuration.
    base = _configuration()
    fp32_config = replace(
        base,
        execution_configuration=replace(
            base.execution_configuration, compute_dtype="fp32", storage_dtype="fp32"
        ),
    )
    mixed_config = replace(
        base,
        execution_configuration=replace(
            base.execution_configuration, compute_dtype="fp32", storage_dtype="bf16"
        ),
    )
    values = parameters(fp32_config.model_configuration)
    source, target = _variant_inputs()
    # When: FP32 variant evaluation runs and mixed-mode evaluation is rejected.
    result = evaluate_tolerance_variant(
        fp32_config, values, source, target, ToleranceEvaluationSelection("A", "fp32-profile")
    )
    # Then: FP32 profile evaluation preserves its authority and mixed compute/storage fails closed.
    assert result.forward._lifecycle_authority.tolerance_profile == "A"
    assert result.forward.numeric_trace is not None
    with pytest.raises(CanonicalReferenceError, match="BF16 or FP32"):
        evaluate_tolerance_variant(
            mixed_config, values, source, target, ToleranceEvaluationSelection("A", "mixed-profile")
        )
