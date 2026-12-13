"""Closed optimizer-state compatibility projection known answers and policy controls."""

from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.configuration import (
    MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT,
    OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
    ConfigurationError,
    OptimizerStateCompatibility,
    WorkloadConfiguration,
    derive_optimizer_state_compatibility,
    first_optimizer_state_compatibility_difference,
    optimizer_state_compatibility_bytes,
    optimizer_state_compatibility_document,
    optimizer_state_compatibility_from_document,
    optimizer_state_compatibility_sha256,
)
from kamerton_canonical.configuration.optimizer_state_compatibility import (
    require_optimizer_state_compatibility,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    configuration_record,
    graph,
    optimizer,
)

_MAXIMUM_SHA256 = "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a"
_MAXIMUM_BYTE_COUNT = 707


def _maximum_projection() -> OptimizerStateCompatibility:
    return OptimizerStateCompatibility(
        projection_name=OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
        model_sha256="f" * 64,
        optimizer_algorithm_id="adamw_with_cohort_products_v1",
        optimizer_variant="hybrid_blockwise_adamw8bit",
        optimizer_state_encoding_id="optimizer_state_tensorpack_and_ledger_v1",
        optimizer_state_codec_id="dynamic_blockwise_q8_moment_tensors_v1",
        parameter_role_assignment_id="residual_swiglu_mlp_parameter_roles_v1",
        parameter_cohort_layout_id="residual_swiglu_mlp_update_cohorts_v1",
        master_dtype="fp32",
        beta_one=0.0000010000497923101648,
        beta_two=0.0000010000497923101648,
        bias_correction_freeze_reset_semantics_id=("cohort_bias_correction_freeze_reset_v1"),
    )


def test_should_match_the_exact_maximal_projection_when_encoded() -> None:
    # Given: the longest valid closed semantic values and binary32 beta spellings
    projection = _maximum_projection()

    # When: configuration ownership serializes and hashes the projection
    payload = optimizer_state_compatibility_bytes(projection)

    # Then: exact bytes attain, rather than merely fit within, the protected bound
    assert len(payload) == MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT == _MAXIMUM_BYTE_COUNT
    assert optimizer_state_compatibility_sha256(projection) == _MAXIMUM_SHA256


def test_should_preserve_state_identity_when_only_run_fields_change() -> None:
    # Given: two run configurations differing only in permitted continuation fields
    model = graph("adamw32")
    optimizer_configuration = optimizer("adamw32")
    source = configuration_record(model, optimizer_configuration)
    changed_run = replace(
        source,
        workload_configuration=WorkloadConfiguration(
            batch_size=17,
            loss_identity="softmax_cross_entropy",
        ),
        optimizer_configuration=replace(
            optimizer_configuration,
            learning_rate=0.125,
            optimizer_epsilon=0.0001,
            weight_decay=0.0,
        ),
        execution_configuration=replace(
            source.execution_configuration,
            backend_id="other",
            device_id="other",
            compute_dtype="bf16",
            storage_dtype="bf16",
        ),
    )

    # When: each complete admitted target derives its state projection
    source_projection = derive_optimizer_state_compatibility(source)
    changed_projection = derive_optimizer_state_compatibility(changed_run)

    # Then: excluded run choices do not make equal state semantics incompatible
    assert source_projection == changed_projection
    assert optimizer_state_compatibility_bytes(source_projection) == (
        optimizer_state_compatibility_bytes(changed_projection)
    )


def test_should_name_the_first_incompatible_field_when_multiple_fields_differ() -> None:
    # Given: a live projection with both model and beta differences from persisted state
    persisted = _maximum_projection()
    live = replace(persisted, model_sha256="e" * 64, beta_one=0.5)

    # When: the exact state-continuation policy compares them
    difference = first_optimizer_state_compatibility_difference(persisted, live)

    # Then: the earlier model field wins over every later mismatch
    assert difference == "model_sha256"


def test_should_preserve_first_field_refusal_when_the_shared_admission_helper_is_called() -> None:
    # Given: one persisted projection and a live projection with two valid unequal fields
    persisted = _maximum_projection()
    live = replace(persisted, model_sha256="e" * 64, beta_one=0.5)
    # When: the extracted helper admits identical fields and refuses the first mismatch
    require_optimizer_state_compatibility(persisted, persisted)
    with pytest.raises(ValueError) as refusal:
        require_optimizer_state_compatibility(persisted, live)
    # Then: the exact first-field message is preserved, without selecting engine state adoption
    assert str(refusal.value) == "optimizer state compatibility differs at model_sha256"


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    (
        pytest.param("projection_name", "foreign", "projection_name", id="projection-name"),
        pytest.param("model_sha256", "A" * 64, "model_sha256", id="model-digest"),
        pytest.param("optimizer_algorithm_id", "foreign", "algorithm", id="algorithm"),
        pytest.param("optimizer_state_encoding_id", "foreign", "encoding", id="encoding"),
        pytest.param("parameter_role_assignment_id", "foreign", "role assignment", id="roles"),
        pytest.param("parameter_cohort_layout_id", "foreign", "cohort layout", id="cohorts"),
        pytest.param(
            "bias_correction_freeze_reset_semantics_id", "foreign", "semantics", id="reset"
        ),
        pytest.param("optimizer_variant", "foreign", "variant is unsupported", id="variant"),
        pytest.param(
            "optimizer_state_codec_id", "fp32_moment_tensors_v1", "codec disagrees", id="codec"
        ),
        pytest.param("master_dtype", "bf16", "master_dtype must be fp32", id="master-dtype"),
        pytest.param("beta_one", True, "beta_one must be a JSON number", id="boolean-beta"),
        pytest.param("beta_two", "0.9", "beta_two must be a JSON number", id="string-beta"),
        pytest.param("beta_one", float("nan"), "beta_one must be finite", id="nan-beta"),
        pytest.param("beta_two", float("inf"), "beta_two must be finite", id="infinite-beta"),
    ),
)
def test_should_refuse_projection_when_a_current_semantic_field_is_invalid(
    field: str, replacement: object, message: str
) -> None:
    # Given: a current projection document with exactly one malformed semantic field
    valid = _maximum_projection()
    document = optimizer_state_compatibility_document(valid)
    assert optimizer_state_compatibility_from_document(document) == valid
    document[field] = replacement

    # When: strict current-format decoding constructs the compatibility value
    # Then: the specific field refuses while the original typed projection remains unchanged
    with pytest.raises(ConfigurationError, match=message):
        optimizer_state_compatibility_from_document(document)
    assert optimizer_state_compatibility_sha256(valid) == _MAXIMUM_SHA256


@pytest.mark.parametrize(
    "boundary",
    ("document", "bytes", "persisted", "live"),
    ids=("document", "bytes", "persisted-comparison", "live-comparison"),
)
def test_should_refuse_projection_access_when_a_public_value_has_a_foreign_type(
    boundary: str,
) -> None:
    # Given: a foreign value and one valid projection for the other comparison side
    foreign = cast(OptimizerStateCompatibility, object())
    valid = _maximum_projection()

    # When: a public serializer or comparison receives the foreign value
    # Then: exact-type admission refuses before reading any projection fields
    with pytest.raises(ConfigurationError, match="exact"):
        if boundary == "document":
            optimizer_state_compatibility_document(foreign)
        elif boundary == "bytes":
            optimizer_state_compatibility_bytes(foreign)
        elif boundary == "persisted":
            first_optimizer_state_compatibility_difference(foreign, valid)
        else:
            first_optimizer_state_compatibility_difference(valid, foreign)
    assert first_optimizer_state_compatibility_difference(valid, valid) is None


def test_should_refuse_state_projection_when_configuration_has_no_optimizer() -> None:
    # Given: an admitted graph-only configuration without optimizer state semantics
    configuration = configuration_record(graph("adamw32"), optimizer("adamw32"))
    graph_only = replace(configuration, optimizer_configuration=None)

    # When: the configuration-owned state projection is requested
    # Then: graph-only authority cannot silently acquire optimizer compatibility semantics
    with pytest.raises(ConfigurationError, match="requires optimizer configuration"):
        derive_optimizer_state_compatibility(graph_only)
