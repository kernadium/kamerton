"""Shared Triton producer report projection and cache-specific inventory/current-build joins."""

import hashlib
import re
from typing import Any

from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.producer_records.reader import CacheProducerReader
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    parse_configuration,
)
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.cache.cache_persistence import validate_cache_records
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack

from .._ordinary_admission import resolved_execution
from .._ordinary_artifacts import (
    FORWARD_RESOURCE_BUDGET,
    read_authenticated_artifact,
)
from .._ordinary_errors import ForwardRequestError, invalid
from .._transaction_identity import _inventory_sha256, payload_inventory_reader
from .._update_evidence import _reader

_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)


def authenticated_cache_records(
    payload: bytes, reference: RequestArtifactReference, snapshot: dict[str, Any]
) -> tuple[AdmittedConfiguration, tuple[TensorRecord, ...]]:
    """Recover the producer's complete configuration and validate every native record before use."""

    records = read_tensor_pack(payload, reference.sha256, FORWARD_RESOURCE_BUDGET).records
    metadata = tuple(
        record for record in records if record.name == "activation_cache.configuration"
    )
    if (
        len(metadata) != 1
        or metadata[0].element_data_type is not ElementDataType.UINT8
        or metadata[0].shape != (len(metadata[0].payload),)
    ):
        raise ForwardRequestError(
            "io_or_format_error", 4, "native cache configuration record differs"
        )
    content = metadata[0].payload
    try:
        configuration = parse_configuration(
            content,
            expected_byte_count=len(content),
            expected_sha256=hashlib.sha256(content).hexdigest(),
        )
        tensors = tuple(
            record for record in records if record.name != "activation_cache.configuration"
        )
        validate_cache_records(configuration, tensors)
    except (ConfigurationError, ValueError) as error:
        raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
    if snapshot.get("configuration_sha256") != configuration.configuration_sha256 or snapshot.get(
        "parameter_inventory_sha256"
    ) != _inventory_sha256(configuration):
        raise invalid("cache metadata differs from its authenticated producer configuration")
    return configuration, tensors


cache_producer = CacheProducerReader(
    _reader,
    (
        read_authenticated_artifact,
        PROTOCOL_FORMAT,
    ),
    (
        resolved_execution,
        payload_inventory_reader.read,
    ),
)
