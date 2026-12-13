"""Shape-derived TensorPack extents for declared training weights and optimizer states."""

from __future__ import annotations

from importlib import import_module

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
)

# Inspection-only CLI commands must not require the optional canonical/numerical package.
# Shape bounds, unlike inspection, cannot substitute another shape implementation.
_SHAPE_DEPENDENCY_ERROR: ModuleNotFoundError | None
try:
    from kamerton_canonical.configuration import (
        ConfigurationError,
        ConfigurationRecord,
        ModelConfiguration,
        parse_configuration,
        plan_parameter_shapes,
        validate_configuration,
    )
    from kamerton_canonical.errors import CanonicalReferenceError
    from kamerton_canonical.tensorpack import TensorDType, tensorpack_extent
except ModuleNotFoundError as missing_dependency:
    if missing_dependency.name not in {"numpy", "kamerton_canonical"}:
        raise
    _SHAPE_DEPENDENCY_ERROR = missing_dependency
else:
    _SHAPE_DEPENDENCY_ERROR = None

_TRAIN_INIT_OUTPUT_NAMES = (
    "initial_parameters",
    "initial_optimizer_state_tensorpack",
    "initialization_record",
    "initial_neuron_reset_ledger",
    "initial_optimizer_state",
)
_TRAIN_PARAMETER_ROLES: dict[tuple[str, str], str] = {
    ("init", "initial_parameters"): "expected_outputs",
    ("train", "parameters"): "inputs",
    ("train", "next_parameters"): "expected_outputs",
}
_TRAIN_OPTIMIZER_ROLES: dict[tuple[str, str], str] = {
    ("init", "initial_optimizer_state_tensorpack"): "expected_outputs",
    ("train", "optimizer_state_tensorpack"): "inputs",
    ("train", "next_optimizer_state_tensorpack"): "expected_outputs",
}


def declared_tensorpack(declarations: JsonValue, reference: JsonObject, label: str) -> bool:
    """False when undeclared; refuse a reference differing from its one TensorPack declaration."""
    if not isinstance(declarations, list):
        return False
    declared = [
        require_object(row, "artifact")
        for row in declarations
        if isinstance(row, dict) and row.get("name") == reference.get("name")
    ]
    if len(declared) != 1 or any(
        reference.get(key) != declared[0].get(key)
        for key in ("name", "path", "contract_id", "media_type")
    ):
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", f"{label} differs from its declaration")
    if (
        reference.get("contract_id") != "kamerton:tensorpack:1.0"
        or reference.get("media_type") != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", f"{label} is not declared TensorPack")
    return True


def identity_within(reference: JsonObject, limit: int, label: str) -> tuple[int, str]:
    """Check a reported artifact identity within its model bound before any binary read."""
    spelling = require_string(reference.get("byte_count"), f"{label} byte count")
    if not spelling.isascii() or not spelling.isdecimal() or not 0 < int(spelling) <= limit:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", f"{label} exceeds its model extent")
    return int(spelling), require_sha256(
        reference.get("sha256"), f"{label} digest", error_code="BENCH_TRAIN_ARTIFACT"
    )


def admitted_shape_configuration(configuration: JsonObject) -> ConfigurationRecord:
    """Parse the same canonical model that determines supported tensor names and extents."""
    if _SHAPE_DEPENDENCY_ERROR is not None:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "activate the existing canonical forward shape dependencies"
        ) from _SHAPE_DEPENDENCY_ERROR
    payload = canonical_json_bytes(configuration)
    try:
        return validate_configuration(
            parse_configuration(
                payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
            )
        )
    except ConfigurationError as error:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "forward model is not admitted") from error


def fp32_parameter_extent(model: ModelConfiguration) -> tuple[int, int, int]:
    """The TensorPack of the network's FP32 parameters, one record per canonical parameter of
    its shape plan: file bytes, tensor count and payload bytes (33,896,832 file bytes for
    network 1, 302,152,064 for network 2)."""
    return tensorpack_extent(
        (descriptor.name.canonical_name, TensorDType.FP32.byte_count, descriptor.shape.dimensions)
        for descriptor in plan_parameter_shapes(model)
    )


def _declared_training_configuration(
    request: JsonObject,
    reference: JsonObject,
    roles: dict[tuple[str, str], str],
    label: str,
) -> JsonObject | None:
    verb = request.get("verb")
    name = reference.get("name")
    if not isinstance(verb, str) or not isinstance(name, str):
        return None
    field = roles.get((verb, name))
    if field is None:
        return None
    declarations = request.get(field)
    if verb == "init" and (
        not isinstance(declarations, list)
        or [require_object(row, "output").get("name") for row in declarations]
        != list(_TRAIN_INIT_OUTPUT_NAMES)
    ):
        return None
    if not declared_tensorpack(declarations, reference, label):
        return None
    configuration = require_object(request.get("configuration"), "training configuration")
    if not isinstance(configuration.get("optimizer_configuration"), dict):
        return None
    return configuration


def train_parameter_limit(request: JsonObject, reference: JsonObject) -> int | None:
    """Exact FP32-master TensorPack extent for a declared training parameter artifact."""
    configuration = _declared_training_configuration(
        request, reference, _TRAIN_PARAMETER_ROLES, "training parameters"
    )
    if configuration is None:
        return None
    admitted = admitted_shape_configuration(configuration)
    return fp32_parameter_extent(admitted.model_configuration)[0]


def train_parameter_identity(request: JsonObject, reference: JsonObject) -> tuple[int, str]:
    """Check declared training parameters within their exact model extent before reading bytes."""
    limit = train_parameter_limit(request, reference)
    if limit is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "training parameter shape is not admitted")
    return identity_within(reference, limit, "training parameters")


def train_optimizer_state_limit(request: JsonObject, reference: JsonObject) -> int | None:
    """Exact TensorPack extent for a declared training optimizer-state artifact."""
    configuration = _declared_training_configuration(
        request, reference, _TRAIN_OPTIMIZER_ROLES, "training optimizer state"
    )
    if configuration is None:
        return None
    admitted = admitted_shape_configuration(configuration)
    if admitted.optimizer_configuration is None:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "training optimizer state lacks optimizer")
    # Load the optimizer-state budget module only for declared training optimizer states so
    # forward-answer imports stay inside the hashed forward canonical source closure.
    state_budget = import_module(
        "kamerton_canonical.optimizer.state_persistence.state_resource_budget"
    )
    try:
        budget = state_budget.optimizer_state_resource_budget(
            plan_parameter_shapes(admitted.model_configuration),
            admitted.optimizer_configuration.optimizer_variant,
        )
    except CanonicalReferenceError as error:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "training optimizer state is not admitted"
        ) from error
    return int(budget.maximum_file_byte_count)


def train_optimizer_state_identity(request: JsonObject, reference: JsonObject) -> tuple[int, str]:
    """Check declared training optimizer-state bytes within their exact extent before reading."""
    limit = train_optimizer_state_limit(request, reference)
    if limit is None:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "training optimizer state shape is not admitted"
        )
    return identity_within(reference, limit, "training optimizer state")


__all__ = [
    "admitted_shape_configuration",
    "declared_tensorpack",
    "fp32_parameter_extent",
    "identity_within",
    "train_optimizer_state_identity",
    "train_optimizer_state_limit",
    "train_parameter_identity",
    "train_parameter_limit",
]
