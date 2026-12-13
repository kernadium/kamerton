"""Private disposable leaf-cache authorities for atomic graph backward."""

from __future__ import annotations

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.kernels import KernelExecutionScope, RmsNormForwardCache
from kamerton_triton.kernels.activation._activation_cache import (
    create_swiglu_cache,
    require_swiglu_cache,
)
from kamerton_triton.kernels.rms_norm._rms_norm_cache import (
    create_cache as create_rms_norm_cache,
)
from kamerton_triton.kernels.rms_norm._rms_norm_cache import require_matching_cache

from ..parameters.parameter_registry import ParameterRegistry
from .activation_cache import (
    ActivationCache,
    ActivationCacheCandidate,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
    create_activation_cache,
    require_activation_cache,
)


def _snapshot_rms_norm_cache(
    cache: RmsNormForwardCache,
    scope: KernelExecutionScope,
) -> RmsNormForwardCache:
    authenticated = require_matching_cache(cache, scope)
    return create_rms_norm_cache(
        scope,
        authenticated.residual_stream,
        authenticated.normalization_scale,
        authenticated.mean_square,
        authenticated.inverse_root_mean_square,
    )


def _snapshot_block(
    block: BlockActivationCacheEntry,
    scope: KernelExecutionScope,
) -> BlockActivationCacheEntry:
    normalization = _snapshot_rms_norm_cache(block.normalization, scope)
    swiglu = require_swiglu_cache(block.swiglu, scope)
    return BlockActivationCacheEntry(
        block.block_number,
        normalization,
        block.normalized,
        block.up_projection,
        create_swiglu_cache(scope, swiglu.up_projection, swiglu.gate_projection),
        block.gated_activation,
        block.next_residual_stream,
    )


def create_backward_working_cache(
    cache: ActivationCache,
    configuration_sha256: str,
    configuration: AdmittedConfiguration,
    scope: KernelExecutionScope,
    parameter_registry: ParameterRegistry,
) -> ActivationCache:
    """Mint disposable leaf authorities while retaining one authenticated graph view set."""

    authenticated = require_activation_cache(
        cache,
        configuration_sha256,
        scope,
        parameter_registry,
    )
    blocks = tuple(_snapshot_block(block, scope) for block in authenticated.blocks)
    final = authenticated.final_normalization
    return create_activation_cache(
        ActivationCacheCandidate(
            configuration_sha256,
            configuration,
            scope,
            authenticated.input_tensor,
            authenticated.output,
            blocks,
            FinalNormalizationCacheEntry(
                _snapshot_rms_norm_cache(final.normalization, scope),
                final.normalized,
            ),
            authenticated.compute_parameters,
        ),
        parameter_registry,
        tuple(entry.tensor_view for entry in parameter_registry.entries),
    )
