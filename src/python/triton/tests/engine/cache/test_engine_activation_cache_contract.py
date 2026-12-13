"""Given/When/Then contracts for graph activation-cache sealing, validation and one-use claims.

Every candidate is the unpublished result of the real private graph forward on the CPU kernel
boundary (tests/engine/graph/engine_graph_test_support.py); each refusal case changes exactly one
retained field and requires the named authentication refusal before any cache becomes observable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import ActivationCache, ParameterRegistry
from kamerton_triton.engine.cache.activation_cache import (
    ActivationCacheAuthenticationError,
    ActivationCacheCandidate,
    claim_activation_cache,
    create_activation_cache,
    require_activation_cache,
)
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels.rms_norm._rms_norm_cache import claim_matching_cache
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    GENERATION,
    admit,
    forward_candidate,
    graph_input,
    graph_parameters,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration

type CandidateDefect = Callable[[ActivationCacheCandidate], ActivationCacheCandidate]
type CacheAuthority = Callable[
    [ActivationCache, str, KernelExecutionScope, ParameterRegistry], object
]


def _published(
    monkeypatch: pytest.MonkeyPatch, compute_dtype: NumericDataType = NumericDataType.FP32
) -> tuple[ActivationCacheCandidate, ParameterRegistry, tuple[TensorView, ...]]:
    install_graph_boundary(monkeypatch)
    configuration = admitted_graph_configuration(compute_dtype=compute_dtype)
    parameters = graph_parameters(configuration)
    candidate = forward_candidate(configuration, parameters, graph_input(configuration))
    return candidate, parameters, tuple(entry.tensor_view for entry in parameters)


def _sealed(monkeypatch: pytest.MonkeyPatch) -> tuple[ActivationCache, ParameterRegistry]:
    candidate, parameters, views = _published(monkeypatch)
    return create_activation_cache(candidate, parameters, views), parameters


def _truncated_blocks(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    return replace(candidate, blocks=candidate.blocks[:1])


def _reversed_blocks(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    return replace(candidate, blocks=candidate.blocks[::-1])


def _foreign_input(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    return replace(candidate, input_tensor=cast(TensorView, object()))


def _narrow_output(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    return replace(candidate, output=admit(torch.zeros((2, 3), dtype=torch.float32)))


def _detached_up_projection(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    first, second = candidate.blocks
    detached = replace(first, up_projection=admit(torch.zeros((2, 5), dtype=torch.float32)))
    return replace(candidate, blocks=(detached, second))


def _repeated_block_input(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    first, second = candidate.blocks
    return replace(candidate, blocks=(first, replace(second, normalization=first.normalization)))


def _rewound_final_input(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    final = replace(candidate.final_normalization, normalization=candidate.blocks[0].normalization)
    return replace(candidate, final_normalization=final)


def _aliased_final_output(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    final = replace(
        candidate.final_normalization, normalized=candidate.blocks[1].next_residual_stream
    )
    return replace(candidate, final_normalization=final)


def _stale_scope(candidate: ActivationCacheCandidate) -> ActivationCacheCandidate:
    return replace(candidate, scope=KernelExecutionScope("other_batch", GENERATION))


type OwnerArguments = tuple[ActivationCache, str, KernelExecutionScope, ParameterRegistry]
type OwnerChange = Callable[[OwnerArguments], OwnerArguments]


def _owner(cache: ActivationCache, parameters: ParameterRegistry) -> OwnerArguments:
    configuration_sha256 = admitted_graph_configuration().configuration_sha256
    return cache, configuration_sha256, KernelExecutionScope(BATCH, GENERATION), parameters


def _other_configuration(owner: OwnerArguments) -> OwnerArguments:
    cache, _configuration, scope, parameters = owner
    return cache, "0" * 64, scope, parameters


def _other_batch(owner: OwnerArguments) -> OwnerArguments:
    cache, configuration, _scope, parameters = owner
    return cache, configuration, KernelExecutionScope("other_batch", GENERATION), parameters


def _other_registry(owner: OwnerArguments) -> OwnerArguments:
    cache, configuration, scope, _parameters = owner
    return cache, configuration, scope, graph_parameters(admitted_graph_configuration())


def _foreign_cache(owner: OwnerArguments) -> OwnerArguments:
    _cache, configuration, scope, parameters = owner
    return cast(ActivationCache, object()), configuration, scope, parameters


class WhenACompleteCandidateIsSealed:
    def should_expose_every_retained_entry_of_the_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the complete unpublished candidate of one real graph forward
        candidate, parameters, views = _published(monkeypatch)

        # When: the candidate is authenticated and sealed
        cache = create_activation_cache(candidate, parameters, views)

        # Then: the opaque cache retains exactly the candidate's views and identities
        assert cache.input_tensor is candidate.input_tensor
        assert cache.output is candidate.output
        assert cache.blocks == candidate.blocks
        assert cache.final_normalization is candidate.final_normalization
        assert cache.compute_parameters is candidate.compute_parameters
        assert (cache.batch_identity, cache.parameter_generation_id) == (BATCH, GENERATION)


class WhenACandidateDiffersFromItsGraphRoute:
    @pytest.mark.parametrize(
        ("defect", "message"),
        (
            pytest.param(
                _truncated_blocks, "activation-cache structure is incomplete", id="block-count"
            ),
            pytest.param(
                _reversed_blocks, "activation-cache block order is invalid", id="block-order"
            ),
            pytest.param(
                _foreign_input, "compute input is not an exact TensorView", id="foreign-input"
            ),
            pytest.param(
                _narrow_output, "graph output differs from its graph route", id="output-shape"
            ),
            pytest.param(
                _detached_up_projection,
                "activation leaf caches disagree with graph state",
                id="detached-leaf",
            ),
            pytest.param(
                _repeated_block_input,
                "residual block chain is discontinuous",
                id="block-chain",
            ),
            pytest.param(
                _rewound_final_input,
                "final normalization breaks the residual chain",
                id="final-chain",
            ),
            pytest.param(
                _aliased_final_output,
                "graph outputs do not own fresh storage",
                id="aliased-output",
            ),
            pytest.param(
                _stale_scope,
                "complete activation-cache publication authentication failed",
                id="leaf-scope",
            ),
        ),
    )
    def should_refuse_the_candidate_with_its_named_reason(
        self,
        defect: CandidateDefect,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one real candidate with exactly one retained field changed
        candidate, parameters, views = _published(monkeypatch)
        changed = defect(candidate)

        # When: the changed candidate is authenticated for sealing
        with pytest.raises(ActivationCacheAuthenticationError) as captured:
            create_activation_cache(changed, parameters, views)

        # Then: the refusal names the first violated publication rule
        assert str(captured.value) == message

    def should_refuse_compute_parameters_bound_to_another_master(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a real candidate and an independent registry of the same plan
        candidate, _parameters, views = _published(monkeypatch)
        other = graph_parameters(admitted_graph_configuration())

        # When: the candidate is sealed for the other registry
        with pytest.raises(ActivationCacheAuthenticationError) as captured:
            create_activation_cache(candidate, other, views)

        # Then: the compute parameters' foreign master is refused first
        assert str(captured.value) == "compute parameters have a foreign master"

    def should_refuse_a_cache_that_spans_two_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a real candidate whose compute input alone is observed on another device
        candidate, parameters, views = _published(monkeypatch)
        monkeypatch.setattr(
            torch_backend,
            "same_device",
            lambda left, _right: left is not candidate.input_tensor,
        )

        # When: the candidate is authenticated for sealing
        with pytest.raises(ActivationCacheAuthenticationError) as captured:
            create_activation_cache(candidate, parameters, views)

        # Then: the device-span rule refuses the complete cache
        assert str(captured.value) == "graph cache spans multiple devices"

    @pytest.mark.parametrize(
        ("select", "cause"),
        (
            pytest.param(list, "activation cache lacks its exact parameter owner", id="list"),
            pytest.param(
                lambda views: views[:-1],
                "activation cache parameter views differ from their registry owner",
                id="missing-view",
            ),
            pytest.param(
                lambda views: views[::-1],
                "activation cache parameter views differ from their registry owner",
                id="reordered-views",
            ),
        ),
    )
    def should_refuse_parameter_views_other_than_the_registry_owner(
        self,
        select: Callable[[tuple[TensorView, ...]], object],
        cause: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a real candidate and a parameter-view sequence that is not the registry's own
        candidate, parameters, views = _published(monkeypatch)
        selected = cast(tuple[TensorView, ...], select(views))

        # When: the cache scope binds its parameter owner
        with pytest.raises(ActivationCacheAuthenticationError) as captured:
            create_activation_cache(candidate, parameters, selected)

        # Then: sealing fails as a whole and retains the owner refusal as its cause
        assert str(captured.value) == "complete activation-cache publication authentication failed"
        assert str(captured.value.__cause__) == cause

    def should_refuse_a_candidate_whose_leaf_cache_was_consumed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a real candidate whose first block RMSNorm authority was already claimed
        candidate, parameters, views = _published(monkeypatch)
        claim_matching_cache(candidate.blocks[0].normalization, candidate.scope)

        # When: the candidate is authenticated for sealing
        with pytest.raises(ActivationCacheAuthenticationError) as captured:
            create_activation_cache(candidate, parameters, views)

        # Then: the stale leaf authority is the retained cause of the whole refusal
        assert isinstance(captured.value.__cause__, KernelError)
        assert captured.value.__cause__.code is KernelErrorCode.STALE_OR_MISSING_CACHE


class WhenASealedCacheIsAuthenticated:
    def should_return_the_same_cache_until_it_is_claimed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one sealed cache and its exact owner identities
        cache, parameters = _sealed(monkeypatch)
        configuration_sha256 = admitted_graph_configuration().configuration_sha256
        scope = KernelExecutionScope(BATCH, GENERATION)

        # When: backward authenticates, claims, and authenticates again
        first = require_activation_cache(cache, configuration_sha256, scope, parameters)
        claim_activation_cache(cache, configuration_sha256, scope, parameters)
        with pytest.raises(KernelError) as captured:
            require_activation_cache(cache, configuration_sha256, scope, parameters)

        # Then: authentication is non-consuming and the claim consumes the one-use authority
        assert first is cache
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    @pytest.mark.parametrize(
        "authority",
        (
            pytest.param(require_activation_cache, id="require"),
            pytest.param(claim_activation_cache, id="claim"),
        ),
    )
    @pytest.mark.parametrize(
        "differ",
        (
            pytest.param(_other_configuration, id="other-configuration"),
            pytest.param(_other_batch, id="other-batch"),
            pytest.param(_other_registry, id="other-registry"),
            pytest.param(_foreign_cache, id="foreign-cache"),
        ),
    )
    def should_refuse_any_identity_other_than_the_sealed_owner(
        self,
        authority: CacheAuthority,
        differ: OwnerChange,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one sealed cache and its owner identities with exactly one of them replaced
        cache, parameters = _sealed(monkeypatch)
        arguments = differ(_owner(cache, parameters))

        # When: the backward authority checks the owner
        with pytest.raises(KernelError) as captured:
            authority(*arguments)

        # Then: the cache is stale for every foreign identity
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    @pytest.mark.parametrize(
        "compute_dtype",
        (
            pytest.param(NumericDataType.FP32, id="fp32"),
            pytest.param(NumericDataType.BF16, id="bf16"),
        ),
    )
    def should_refuse_a_cache_whose_parameter_storage_changed(
        self, compute_dtype: NumericDataType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one sealed cache whose first master parameter binding is later resized
        candidate, parameters, views = _published(monkeypatch, compute_dtype)
        cache = create_activation_cache(candidate, parameters, views)
        torch_backend.logical_tensor(views[0]).resize_(64)
        configuration_sha256 = candidate.configuration_sha256

        # When: backward authenticates the cache
        with pytest.raises(KernelError) as captured:
            require_activation_cache(cache, configuration_sha256, candidate.scope, parameters)

        # Then: the changed parameter owner makes the cache stale
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_refuse_a_cache_whose_retained_output_was_mutated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one sealed cache whose retained output storage is written in place
        cache, parameters = _sealed(monkeypatch)
        torch_backend.logical_tensor(cache.output).add_(0.0)
        scope = KernelExecutionScope(BATCH, GENERATION)
        configuration_sha256 = admitted_graph_configuration().configuration_sha256

        # When: backward tries to claim the cache
        with pytest.raises(KernelError) as captured:
            claim_activation_cache(cache, configuration_sha256, scope, parameters)

        # Then: the mutation epoch refuses the claim
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_keep_the_sealed_cache_immutable_and_uncallable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one sealed cache
        cache, _parameters = _sealed(monkeypatch)

        # When: a caller rebinds a retained field or constructs a cache directly
        with pytest.raises(AttributeError) as rebinding:
            cache.__setattr__("_output", cache.input_tensor)
        with pytest.raises(TypeError) as construction:
            ActivationCache()

        # Then: neither route changes or forges cache authority
        assert str(rebinding.value) == "ActivationCache is immutable"
        assert (
            str(construction.value) == "ActivationCache values are created only by engine.forward"
        )
