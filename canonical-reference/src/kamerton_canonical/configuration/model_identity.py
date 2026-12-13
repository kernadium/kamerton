"""Closed NAMESPACE-001 model-graph identity projection."""

import hashlib
from typing import Any, Final, cast

import rfc8785

from .errors import ConfigurationError
from .model import ModelConfiguration, _revalidate_model_configuration

MODEL_GRAPH_SEMANTICS_ID: Final = "residual_swiglu_mlp_v1"
MODEL_SHA256_PROJECTION_NAME: Final = "model_sha256"


def model_identity_bytes(configuration: ModelConfiguration) -> bytes:
    """Serialize the exact closed model-only identity projection as RFC 8785 JSON."""

    model = _revalidate_model_configuration(configuration)
    document = {
        "projection_name": MODEL_SHA256_PROJECTION_NAME,
        "model_graph_semantics_id": MODEL_GRAPH_SEMANTICS_ID,
        "input_width": model.input_width,
        "model_width": model.model_width,
        "intermediate_width": model.intermediate_width,
        "block_count": model.block_count,
        "output_width": model.output_width,
        "output_bias": model.output_bias,
        "rms_epsilon": model.rms_epsilon,
    }
    try:
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise ConfigurationError("model identity cannot be represented as RFC 8785 JSON") from error


def model_sha256(configuration: ModelConfiguration) -> str:
    """Return the model-only SHA-256 without workload or execution inputs."""

    return hashlib.sha256(model_identity_bytes(configuration)).hexdigest()


__all__ = [
    "MODEL_GRAPH_SEMANTICS_ID",
    "MODEL_SHA256_PROJECTION_NAME",
    "model_identity_bytes",
    "model_sha256",
]
