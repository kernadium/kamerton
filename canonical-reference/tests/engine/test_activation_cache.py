"""GRAPH-001 activation-cache sealing and lifecycle refusal tests."""

from dataclasses import replace

import numpy as np
import pytest

from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    backward,
    evaluate_forward,
    forward,
)
from kamerton_canonical.errors import CanonicalReferenceError
from tests.engine.graph_test_support import (
    _CONFIGURATION_SHA256,
    _forward_request,
    configuration,
    parameters,
    workload,
)


class WhenParameterBytesChangeAfterForward:
    def should_refuse_the_stale_parameters(self) -> None:
        # Given: a forward result whose recorded parameter bytes are subsequently changed
        config = configuration()
        supplied = parameters(config)
        target = np.zeros((2, 2), dtype=np.float32)
        result = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        supplied["input_projection.weight"] = supplied["input_projection.weight"].copy()
        supplied["input_projection.weight"][0, 0] += np.float32(1.0)

        # When: backward validates the supplied parameters against the forward record
        # Then: it refuses the stale parameter bytes
        with pytest.raises(CanonicalReferenceError, match="different parameter bytes"):
            backward(
                config,
                workload(),
                supplied,
                result,
                BackwardRequest(target, _CONFIGURATION_SHA256),
            )


class WhenTheActivationRecordNumericModeDrifts:
    def should_refuse_the_mismatched_forward_binding(self) -> None:
        # Given: an fp32 result whose activation record is relabeled as bf16
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        changed_record = replace(valid.activation_record, numeric_mode="bf16")
        drifted = replace(valid, activation_record=changed_record)

        # When: backward validates the sealed mode before consuming the cache
        # Then: it refuses the digest mismatch
        with pytest.raises(CanonicalReferenceError, match="integrity digest"):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )

    def should_refuse_when_both_public_mode_labels_change(self) -> None:
        # Given: an fp32 cache whose result and record labels are both relabeled as bf16
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        changed_record = replace(valid.activation_record, numeric_mode="bf16")
        drifted = replace(valid, numeric_mode="bf16", activation_record=changed_record)

        # When: backward recomputes the sealed cache binding
        # Then: the original fp32 cache cannot pass under two matching bf16 labels
        with pytest.raises(CanonicalReferenceError, match="integrity digest"):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )


class WhenTheActivationRecordTraceRequestDrifts:
    def should_refuse_the_mismatched_capture_binding(self) -> None:
        # Given: a traced result whose activation record is relabeled as untraced
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request(
                "test-batch",
                ForwardNumericRequest(capture_numeric_trace=True),
            ),
        )
        changed_record = replace(valid.activation_record, capture_numeric_trace=False)
        drifted = replace(valid, activation_record=changed_record)

        # When: backward validates the sealed capture request before consuming the cache
        # Then: it refuses the digest mismatch
        with pytest.raises(CanonicalReferenceError, match="integrity digest"):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )

    def should_refuse_integer_labels_in_both_public_fields(self) -> None:
        # Given: a valid result whose two trace-control fields are both replaced by integer one
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("test-batch"),
        )
        changed_record = replace(
            valid.activation_record,
            capture_numeric_trace=1,  # type: ignore[arg-type]  # negative control: runtime refusal probe
        )
        drifted = replace(
            valid,
            capture_numeric_trace=1,  # type: ignore[arg-type]  # negative control: runtime refusal probe
            activation_record=changed_record,
        )

        # When: backward validates both trace controls as exact booleans
        # Then: matching truthy integers cannot bypass the public binding
        with pytest.raises(CanonicalReferenceError, match="must be boolean"):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )


class WhenARequestedForwardTraceIsMissing:
    def should_refuse_the_incomplete_forward_binding(self) -> None:
        # Given: a traced result whose raw numeric trace was removed
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request(
                "test-batch",
                ForwardNumericRequest(capture_numeric_trace=True),
            ),
        )
        incomplete = replace(valid, numeric_trace=None)

        # When: backward validates the trace presence bound by forward
        # Then: it refuses the incomplete result
        with pytest.raises(
            CanonicalReferenceError, match="does not carry the requested numeric trace"
        ):
            backward(
                config,
                workload(),
                supplied,
                incomplete,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )


class WhenAForwardCacheLifecycleIsReused:
    def should_refuse_a_second_backward_consumption(self) -> None:
        # Given: one valid forward result already consumed by backward
        config = configuration()
        supplied = parameters(config)
        result = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("one-use"),
        )
        target = np.zeros((2, 2), dtype=np.float32)
        backward(
            config,
            workload(),
            supplied,
            result,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )

        # When: the same lifecycle authority is presented to backward again
        # Then: its one-use cache refuses a second consumption
        with pytest.raises(CanonicalReferenceError, match="already consumed"):
            backward(
                config,
                workload(),
                supplied,
                result,
                BackwardRequest(target, _CONFIGURATION_SHA256),
            )

    def should_remain_available_after_target_validation_refuses(self) -> None:
        # Given: one valid cache and an invalid target that is checked before consumption
        config = configuration()
        supplied = parameters(config)
        result = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            _forward_request("retry-target"),
        )

        # When: an invalid target is refused and the caller retries with a valid target
        with pytest.raises(CanonicalReferenceError, match="dtype float32"):
            backward(
                config,
                workload(),
                supplied,
                result,
                BackwardRequest(
                    np.zeros((2, 2), dtype=np.float64),  # type: ignore[arg-type]  # negative control: runtime refusal probe
                    _CONFIGURATION_SHA256,
                ),
            )
        retried = backward(
            config,
            workload(),
            supplied,
            result,
            BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
        )

        # Then: target refusal did not consume the valid cache lifecycle
        assert np.isfinite(retried.loss)


class WhenEquivalentForwardInvocationsAreSpliced:
    def should_refuse_a_record_from_another_invocation(self) -> None:
        # Given: two byte-identical caches with distinct process-local lifecycle authorities
        config = configuration()
        supplied = parameters(config)
        input_tensor = np.ones((2, 2), dtype=np.float32)
        first = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            _forward_request("same-batch"),
        )
        second = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            _forward_request("same-batch"),
        )
        assert first.activation_record.cache_integrity_digest == (
            second.activation_record.cache_integrity_digest
        )
        spliced = replace(first, activation_record=second.activation_record)

        # When: backward compares the result authority with the otherwise valid record
        # Then: invocation-local lifecycle identity prevents cross-splicing
        with pytest.raises(CanonicalReferenceError, match="lifecycle authority differ"):
            backward(
                config,
                workload(),
                supplied,
                spliced,
                BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
            )


@pytest.mark.parametrize(
    "batch_identity",
    ("", "contains space", "nonascii-\N{LATIN SMALL LETTER E WITH ACUTE}", "x" * 129, 7),
    ids=("empty", "space", "non-ascii", "too-long", "non-string"),
)
def test_should_refuse_an_invalid_batch_identity_when_the_request_validates_it(
    batch_identity: object,
) -> None:
    # Given: an input-batch identity outside the closed ASCII grammar
    # When: the typed request validates the identity before graph evaluation
    # Then: it refuses rather than creating an ambiguously bound cache
    with pytest.raises(CanonicalReferenceError, match="validated ASCII identifier"):
        CachedForwardRequest(
            batch_identity,  # type: ignore[arg-type]  # negative control: runtime refusal probe
            _CONFIGURATION_SHA256,
        )


class WhenForwardReceivesAForeignNumericRequest:
    def should_refuse_it_before_reading_request_fields(self) -> None:
        # Given: a foreign request object with no validated numeric fields
        config = configuration()
        foreign_request = object()

        # When: forward checks the request identity before graph evaluation
        # Then: it refuses the foreign object before attempting to read its fields
        with pytest.raises(CanonicalReferenceError, match="exact ForwardNumericRequest"):
            forward(
                config,
                workload(),
                parameters(config),
                np.zeros((2, 2), dtype=np.float32),
                CachedForwardRequest(
                    "test-batch",
                    _CONFIGURATION_SHA256,
                    foreign_request,  # type: ignore[arg-type]  # negative control: runtime refusal probe
                ),
            )


class WhenForwardReceivesAForeignExecutionRequest:
    def should_refuse_it_at_each_exact_request_boundary(self) -> None:
        # Given: a valid graph and a foreign object with no execution-binding fields
        config = configuration()
        supplied = parameters(config)
        input_tensor = np.zeros((2, 2), dtype=np.float32)

        # When: both public forward entrypoints receive the foreign request
        # Then: both refuse before reading request fields
        with pytest.raises(CanonicalReferenceError, match="exact CachedForwardRequest"):
            forward(
                config,
                workload(),
                supplied,
                input_tensor,
                object(),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )
        with pytest.raises(CanonicalReferenceError, match="exact ForwardEvaluationRequest"):
            evaluate_forward(
                config,
                workload(),
                supplied,
                input_tensor,
                object(),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )

    def should_refuse_a_nonboolean_evaluation_cache_selection(self) -> None:
        # Given: a nonboolean cache selection in an otherwise exact request
        # When: request construction validates the selection before execution
        # Then: the request refuses the nonboolean value
        with pytest.raises(CanonicalReferenceError, match="retain_activation_cache"):
            ForwardEvaluationRequest(
                "test-batch",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(),
                1,  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )


class WhenBackwardReceivesAForeignForwardResult:
    def should_refuse_it_before_activation_cache_access(self) -> None:
        # Given: a foreign result object with no activation-cache surface
        config = configuration()
        foreign_result = object()
        target = np.zeros((2, 2), dtype=np.float32)

        # When: backward checks the result identity before cache validation
        # Then: it refuses the foreign object before attempting cache access
        with pytest.raises(CanonicalReferenceError, match="exact ForwardResult"):
            backward(
                config,
                workload(),
                parameters(config),
                foreign_result,  # type: ignore[arg-type]  # negative control: runtime refusal probe
                BackwardRequest(target, _CONFIGURATION_SHA256),
            )

    def should_refuse_a_foreign_request_without_consuming_the_cache(self) -> None:
        # Given: one valid cache and a foreign object with no target/configuration binding
        config = configuration()
        selected_workload = workload()
        supplied = parameters(config)
        forward_result = forward(
            config,
            selected_workload,
            supplied,
            np.ones((2, 2), dtype=np.float32),
            CachedForwardRequest("foreign-backward-request", _CONFIGURATION_SHA256),
        )

        # When: backward refuses the foreign request before cache consumption
        with pytest.raises(CanonicalReferenceError, match="exact BackwardRequest"):
            backward(
                config,
                selected_workload,
                supplied,
                forward_result,
                object(),  # type: ignore[arg-type]  # negative control: runtime refusal probe
            )

        # Then: the same cache remains valid for its exact typed request
        retried = backward(
            config,
            selected_workload,
            supplied,
            forward_result,
            BackwardRequest(np.zeros((2, 2), dtype=np.float32), _CONFIGURATION_SHA256),
        )
        assert np.isfinite(retried.loss)
