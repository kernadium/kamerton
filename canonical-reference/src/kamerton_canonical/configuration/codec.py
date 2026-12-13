"""Strict configuration parsing, validation, canonical serialization, and digest ownership."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, Never, cast, final

import rfc8785

from .errors import ConfigurationError
from .json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
)
from .model import ModelConfiguration
from .optimizer import OptimizerConfiguration, OptimizerVariant, OptimizerVariantPayload
from .records import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationContractIdentity,
    ConfigurationRecord,
    ExecutionConfiguration,
    NumericDtype,
    _revalidate_configuration_record,
)
from .workload import LossIdentity, WorkloadConfiguration

_TOP_LEVEL_FIELDS: Final = frozenset(
    {
        "contract_id",
        "execution_configuration",
        "model_configuration",
        "optimizer_configuration",
        "workload_configuration",
    }
)
_MODEL_FIELDS: Final = frozenset(
    {
        "block_count",
        "input_width",
        "intermediate_width",
        "model_width",
        "output_bias",
        "output_width",
        "rms_epsilon",
    }
)
_WORKLOAD_FIELDS: Final = frozenset({"batch_size", "loss_identity"})
_TRAINING_OPTIMIZER_FIELDS: Final = frozenset(
    {
        "beta_one",
        "beta_two",
        "learning_rate",
        "optimizer_epsilon",
        "optimizer_variant",
        "variant_payload",
        "weight_decay",
    }
)
_EXECUTION_FIELDS: Final = frozenset(
    {
        "accumulation_dtype",
        "backend_id",
        "compute_dtype",
        "configuration_id",
        "device_id",
        "engine_id",
        "master_dtype",
        "materialization_permission",
        "provider_id",
        "storage_dtype",
        "target_id",
    }
)
_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_MAXIMUM_SAFE_JSON_INTEGER: Final = 9_007_199_254_740_991
_PARSED_CONFIGURATION_TOKEN: Final = object()


@final
class _ParsedConfiguration:
    """Retain only immutable authenticated bytes between parse and validation."""

    __slots__ = ("_canonical_bytes", "_expected_byte_count", "_expected_sha256")

    def __init__(
        self,
        *,
        construction_token: object,
        canonical_bytes: bytes,
        expected_byte_count: int,
        expected_sha256: str,
    ) -> None:
        if construction_token is not _PARSED_CONFIGURATION_TOKEN:
            raise ConfigurationError(
                "parsed configuration is constructed only by parse_configuration"
            )
        _authenticate_payload(
            canonical_bytes,
            expected_byte_count=expected_byte_count,
            expected_sha256=expected_sha256,
        )
        object.__setattr__(self, "_canonical_bytes", canonical_bytes)
        object.__setattr__(self, "_expected_byte_count", expected_byte_count)
        object.__setattr__(self, "_expected_sha256", expected_sha256)

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError("parsed configuration is immutable")

    def _authenticated_payload(self) -> bytes:
        try:
            payload = object.__getattribute__(self, "_canonical_bytes")
            expected_byte_count = object.__getattribute__(self, "_expected_byte_count")
            expected_sha256 = object.__getattribute__(self, "_expected_sha256")
        except AttributeError as error:
            raise ConfigurationError("parsed_configuration has incomplete forged state") from error
        _authenticate_payload(
            payload,
            expected_byte_count=expected_byte_count,
            expected_sha256=expected_sha256,
        )
        return cast(bytes, payload)

    def __reduce__(self) -> Never:
        raise ConfigurationError("parsed configuration is deliberately non-persisted")

    def __reduce_ex__(self, _protocol: object) -> Never:
        raise ConfigurationError("parsed configuration is deliberately non-persisted")


def configuration_sha256(canonical_configuration_bytes: bytes) -> str:
    """Return the sole configuration-owned SHA-256 over exact complete canonical bytes."""

    if type(canonical_configuration_bytes) is not bytes:
        raise ConfigurationError("configuration bytes must be exact bytes")
    return hashlib.sha256(canonical_configuration_bytes).hexdigest()


_CONFIGURATION_AUTH_SPEC: Final = CanonicalPayloadAuthSpec(
    role="configuration",
    error_type=ConfigurationError,
    count_qualifier="nonnegative exact integer",
)


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return reject_duplicate_json_keys(
        pairs,
        message_prefix="duplicate configuration field",
        error_factory=ConfigurationError,
    )


def _freeze_json(value: object) -> object:
    """Recursively remove every mutation route from one already parsed JSON value."""

    if type(value) is dict:
        document = cast(dict[str, object], value)
        return MappingProxyType({name: _freeze_json(item) for name, item in document.items()})
    if type(value) is list:
        return tuple(_freeze_json(item) for item in cast(list[object], value))
    return value


def _reject_nonfinite(value: str) -> Never:
    raise ConfigurationError(f"non-finite configuration number: {value}")


def canonical_bytes(value: object) -> bytes:
    """Serialize configuration-owned JSON through the admitted RFC 8785 codec."""
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise ConfigurationError("configuration cannot be represented as RFC 8785 JSON") from error


def _authenticate_payload(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> None:
    authenticate_canonical_payload(
        payload,
        expected_byte_count,
        expected_sha256,
        _CONFIGURATION_AUTH_SPEC,
    )


def _parse_strict_json(payload: bytes) -> object:
    try:
        return cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_nonfinite,
            ),
        )
    except ConfigurationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ConfigurationError("configuration must be strict UTF-8 JSON") from error


def _parse_document(payload: bytes) -> Mapping[str, object]:
    decoded = _parse_strict_json(payload)
    if canonical_bytes(decoded) != payload:
        raise ConfigurationError("configuration bytes must be canonical RFC 8785 JSON")
    if type(decoded) is not dict:
        raise ConfigurationError("configuration must be one JSON object")
    document = cast(dict[str, object], decoded)
    if document.get("contract_id") != CONFIGURATION_CONTRACT_ID:
        raise ConfigurationError("configuration contract_id is unsupported")
    frozen_document = _freeze_json(document)
    if type(frozen_document) is not MappingProxyType:
        raise AssertionError("configuration object freezing must retain an object root")
    return cast(Mapping[str, object], frozen_document)


def parse_configuration(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> object:
    """Authenticate and strictly parse one current canonical configuration document."""

    _authenticate_payload(
        payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )
    _parse_document(payload)
    return _ParsedConfiguration(
        construction_token=_PARSED_CONFIGURATION_TOKEN,
        canonical_bytes=payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )


def _closed(value: object, fields: frozenset[str], role: str) -> Mapping[str, object]:
    if type(value) is not MappingProxyType or frozenset(value) != fields:
        raise ConfigurationError(f"{role} fields are incomplete or unknown")
    return cast(Mapping[str, object], value)


def _json_float(value: object, role: str) -> float:
    if type(value) is int:
        if not -_MAXIMUM_SAFE_JSON_INTEGER <= value <= _MAXIMUM_SAFE_JSON_INTEGER:
            raise ConfigurationError(f"{role} is an unsafe JSON integer")
    elif type(value) is not float:
        raise ConfigurationError(f"{role} must be an exact JSON number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ConfigurationError(f"{role} must be finite") from error
    if not math.isfinite(result):
        raise ConfigurationError(f"{role} must be finite")
    return result


def _model_from_document(value: object) -> ModelConfiguration:
    document = _closed(value, _MODEL_FIELDS, "model_configuration")
    return ModelConfiguration(
        input_width=cast(int, document["input_width"]),
        model_width=cast(int, document["model_width"]),
        intermediate_width=cast(int, document["intermediate_width"]),
        block_count=cast(int, document["block_count"]),
        output_width=cast(int, document["output_width"]),
        output_bias=cast(bool, document["output_bias"]),
        rms_epsilon=_json_float(document["rms_epsilon"], "rms_epsilon"),
    )


def _workload_from_document(value: object) -> WorkloadConfiguration | None:
    if value is None:
        return None
    document = _closed(value, _WORKLOAD_FIELDS, "workload_configuration")
    return WorkloadConfiguration(
        batch_size=cast(int, document["batch_size"]),
        loss_identity=cast(LossIdentity | None, document["loss_identity"]),
    )


def _optimizer_from_document(value: object) -> OptimizerConfiguration | None:
    if value is None:
        return None
    muon = isinstance(value, Mapping) and value.get("optimizer_variant") in (
        "muon_hybrid32",
        "muon_hybrid_blockwise8bit",
    )
    fields = _TRAINING_OPTIMIZER_FIELDS | {"momentum"} if muon else _TRAINING_OPTIMIZER_FIELDS
    document = _closed(value, fields, "optimizer_configuration")
    if (
        type(document["variant_payload"]) is not MappingProxyType
        or len(cast(Mapping[str, object], document["variant_payload"])) != 0
    ):
        raise ConfigurationError("variant_payload must be the empty closed record")
    return OptimizerConfiguration(
        optimizer_variant=cast(OptimizerVariant, document["optimizer_variant"]),
        learning_rate=_json_float(document["learning_rate"], "learning_rate"),
        beta_one=_json_float(document["beta_one"], "beta_one"),
        beta_two=_json_float(document["beta_two"], "beta_two"),
        optimizer_epsilon=_json_float(document["optimizer_epsilon"], "optimizer_epsilon"),
        weight_decay=_json_float(document["weight_decay"], "weight_decay"),
        variant_payload=OptimizerVariantPayload(),
        momentum=_json_float(document["momentum"], "momentum") if muon else None,
    )


def _execution_from_document(value: object) -> ExecutionConfiguration:
    document = _closed(value, _EXECUTION_FIELDS, "execution_configuration")
    return ExecutionConfiguration(
        engine_id=cast(str, document["engine_id"]),
        backend_id=cast(str, document["backend_id"]),
        provider_id=cast(str, document["provider_id"]),
        configuration_id=cast(str, document["configuration_id"]),
        target_id=cast(str, document["target_id"]),
        device_id=cast(str, document["device_id"]),
        master_dtype=cast(NumericDtype, document["master_dtype"]),
        compute_dtype=cast(NumericDtype, document["compute_dtype"]),
        accumulation_dtype=cast(NumericDtype, document["accumulation_dtype"]),
        storage_dtype=cast(NumericDtype, document["storage_dtype"]),
        materialization_permission=cast(str, document["materialization_permission"]),
    )


def validate_configuration(parsed_configuration: object) -> ConfigurationRecord:
    """Validate one parsed closed branch into exact immutable configuration values."""

    if type(parsed_configuration) is not _ParsedConfiguration:
        raise ConfigurationError("parsed_configuration must come from parse_configuration")
    payload = parsed_configuration._authenticated_payload()
    document = _closed(_parse_document(payload), _TOP_LEVEL_FIELDS, "configuration")
    record = ConfigurationRecord(
        contract_id=cast(ConfigurationContractIdentity, document["contract_id"]),
        model_configuration=_model_from_document(document["model_configuration"]),
        workload_configuration=_workload_from_document(document["workload_configuration"]),
        optimizer_configuration=_optimizer_from_document(document["optimizer_configuration"]),
        execution_configuration=_execution_from_document(document["execution_configuration"]),
    )
    if serialize_configuration(record) != payload:
        raise ConfigurationError("configuration bytes do not match materialized typed values")
    return record


def _model_document(value: ModelConfiguration) -> dict[str, object]:
    return {
        "block_count": value.block_count,
        "input_width": value.input_width,
        "intermediate_width": value.intermediate_width,
        "model_width": value.model_width,
        "output_bias": value.output_bias,
        "output_width": value.output_width,
        "rms_epsilon": value.rms_epsilon,
    }


def _workload_document(value: WorkloadConfiguration | None) -> dict[str, object] | None:
    if value is None:
        return None
    return {"batch_size": value.batch_size, "loss_identity": value.loss_identity}


def _optimizer_document(value: OptimizerConfiguration | None) -> dict[str, object] | None:
    if value is None:
        return None
    document: dict[str, object] = {
        "beta_one": value.beta_one,
        "beta_two": value.beta_two,
        "learning_rate": value.learning_rate,
        "optimizer_epsilon": value.optimizer_epsilon,
        "optimizer_variant": value.optimizer_variant,
        "variant_payload": {},
        "weight_decay": value.weight_decay,
    }
    if value.optimizer_variant in ("muon_hybrid32", "muon_hybrid_blockwise8bit"):
        document["momentum"] = value.momentum
    return document


def _execution_document(value: ExecutionConfiguration) -> dict[str, object]:
    return {
        field: getattr(value, field)
        for field in (
            "accumulation_dtype",
            "backend_id",
            "compute_dtype",
            "configuration_id",
            "device_id",
            "engine_id",
            "master_dtype",
            "materialization_permission",
            "provider_id",
            "storage_dtype",
            "target_id",
        )
    }


def serialize_configuration(value: ConfigurationRecord) -> bytes:
    """Serialize one exact validated record as canonical RFC 8785 UTF-8 bytes."""

    snapshot = _revalidate_configuration_record(value)
    document = {
        "contract_id": snapshot.contract_id,
        "execution_configuration": _execution_document(snapshot.execution_configuration),
        "model_configuration": _model_document(snapshot.model_configuration),
        "optimizer_configuration": _optimizer_document(snapshot.optimizer_configuration),
        "workload_configuration": _workload_document(snapshot.workload_configuration),
    }
    payload = canonical_bytes(document)
    if payload.startswith(b"\xef\xbb\xbf") or payload.endswith(b"\n"):
        raise ConfigurationError("canonical configuration bytes have a forbidden envelope")
    return payload


__all__ = [
    "configuration_sha256",
    "parse_configuration",
    "serialize_configuration",
    "validate_configuration",
]
