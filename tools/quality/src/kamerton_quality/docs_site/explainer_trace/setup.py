"""Profile, film story, canonical reference setup, and value-record helpers."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Final, cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.configuration.initialization_input import (
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
)
from kamerton_canonical.data_type import (
    Float64Tensor,
    FloatTensor,
    NumericMode,
    store_float_tensor,
)
from kamerton_canonical.engine import (
    BackwardRequest,
    BackwardResult,
    CachedForwardRequest,
    ForwardEvaluation,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    ForwardResult,
    backward,
    evaluate_forward,
    forward,
    initialize_parameters,
)
from kamerton_canonical.engine.registry import GradientRegistry, ParameterSpec, parameter_specs
from kamerton_canonical.kernels.graph_losses import loss_value
from kamerton_canonical.kernels.numeric_trace import (
    ElementaryFunctionTrace,
    NumericTrace,
    ReductionTrace,
    StoreTrace,
)
from kamerton_canonical.optimizer.ports import OptimizerParameterRegistryPort
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import TensorPackResourceBudget, decode_tensorpack

PROFILE_RELATIVE_PATH: Final = Path(
    "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json"
)
STORY_RELATIVE_PATH: Final = Path("tools/docs-site/data/story.json")
OUTPUT_RELATIVE_PATH: Final = Path("tools/docs-site/data/explainer/trace.json")
IDENTITY_RELATIVE_PATH: Final = Path("tools/docs-site/data/explainer/trace-identity.json")
PARAMETER_SEED: Final = 0x0000000000000123
BATCH_IDENTITY: Final = "explainer.film-story"
MODES: Final[tuple[NumericMode, ...]] = ("fp32", "bf16")
STEP_COUNT: Final = 30
DETAIL_STEP_COUNT: Final = 3
SCHEMA: Final = "kamerton.docs-explainer-trace/v1"
IDENTITY_SCHEMA: Final = "kamerton.docs-explainer-trace-identity/v1"
STORY_INPUT_SOURCE: Final = (
    "film story input: two fictional illustrative evenings "
    "(tools/docs-site/data/story.json), not observed data"
)
STORY_TARGET_SOURCE: Final = (
    "film story target: what happened on the two fictional evenings "
    "(tools/docs-site/data/story.json)"
)
PARAMETER_LABELS: Final[Mapping[str, str]] = {
    "input_projection_weight": "Input projection W_in",
    "block_normalization_scale": "Block {block} RMSNorm gain",
    "block_up_projection_weight": "Block {block} up projection W_up",
    "block_gate_projection_weight": "Block {block} gate projection W_gate",
    "block_down_projection_weight": "Block {block} down projection W_down",
    "final_normalization_scale": "Final RMSNorm gain",
    "output_projection_weight": "Output projection W_out",
    "output_projection_bias": "Output bias b_out",
}
_RATING_DENOMINATOR: Final = 10
_BF16_LOW_MASK: Final = np.uint32(0xFFFF)
_UNIT_LOWER_BOUND: Final = Fraction(0)
_UNIT_UPPER_BOUND: Final = Fraction(1)


def binary32_number(value: float | np.float32 | np.float64) -> float:
    """Shortest decimal that round-trips this binary32 value (Math.fround recovers it exactly)."""
    single = np.float32(value)
    if not math.isfinite(float(single)):
        raise ValueError("non-finite binary32 value")
    text = str(single)
    restored = float(text)
    if np.float32(restored) != single or math.copysign(1.0, restored) != math.copysign(
        1.0, float(single)
    ):
        raise AssertionError(f"binary32 shortest form does not round-trip: {text}")
    return restored


def binary64_number(value: float | np.float32 | np.float64) -> float:
    """Validate and return a finite binary64 Python float."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite binary64 value")
    return number


def nested_numbers(
    array: FloatTensor | Float64Tensor,
    convert: Callable[[float | np.float32 | np.float64], float],
) -> JsonValue:
    """Convert an arbitrary-rank float array into nested JSON numbers."""
    if array.ndim == 0:
        return convert(float(array.item()))
    return [nested_numbers(item, convert) for item in array]


def value_record(
    value: FloatTensor | Float64Tensor,
    storage: str,
    source: str,
    extra: Mapping[str, JsonValue] | None = None,
) -> JsonObject:
    """Record one numeric tensor with its storage semantics and provenance."""
    if storage in ("fp32", "bf16"):
        if value.dtype != np.dtype(np.float32):
            raise TypeError(f"{source}: {storage} value must be binary32, got {value.dtype}")
        if storage == "bf16":
            bits = np.ascontiguousarray(value).view(np.uint32)
            if bool(np.any(bits & _BF16_LOW_MASK)):
                raise AssertionError(f"{source}: bf16 value has nonzero low binary32 bits")
        converted = nested_numbers(value, binary32_number)
    elif storage == "binary64":
        if value.dtype != np.dtype(np.float64):
            raise TypeError(f"{source}: binary64 value must be float64, got {value.dtype}")
        converted = nested_numbers(value, binary64_number)
    else:
        raise ValueError(f"unknown storage {storage}")
    result: JsonObject = {
        "value": converted,
        "storage": storage,
        "shape": list(value.shape),
        "source": source,
    }
    if extra is not None:
        result.update(extra)
    return result


def require_bitwise_equal(
    label: str,
    left: FloatTensor | Float64Tensor | np.float32 | np.float64,
    right: FloatTensor | Float64Tensor | np.float32 | np.float64,
) -> None:
    """Require bitwise equality (same dtype, same shape, identical bytes)."""
    first = np.asarray(left)
    second = np.asarray(right)
    if first.dtype != second.dtype or first.shape != second.shape:
        raise AssertionError(
            f"{label}: dtype/shape {first.dtype}{first.shape} != {second.dtype}{second.shape}"
        )
    if first.tobytes() != second.tobytes():
        raise AssertionError(f"{label}: values differ\n{first!r}\n{second!r}")


def sequential_sum(terms: Float64Tensor, axis: int) -> Float64Tensor:
    """Left-to-right binary64 sum along one axis (matches NumPy below 8 terms)."""
    moved = np.moveaxis(np.asarray(terms, dtype=np.float64), axis, 0)
    total: Float64Tensor = np.array(moved[0], dtype=np.float64, copy=True)
    for term in moved[1:]:
        total = np.asarray(total + term, dtype=np.float64)
    return total


def block_prefix(block_number: int) -> str:
    """Canonical block prefix string."""
    return f"blocks.{block_number:08d}"


def operand_ref(name: str) -> JsonObject:
    """Reference tag for a parameter compute operand."""
    return {"kind": "operand", "parameter": name}


class TraceIndex:
    """Index canonical NumericTrace observations by site."""

    def __init__(self, trace: NumericTrace | None, kind: str) -> None:
        if trace is None:
            raise ValueError(f"{kind} numeric trace was not captured")
        self.kind = kind
        self.stores: dict[str, StoreTrace] = {item.site: item for item in trace.stores}
        self.reductions: dict[str, ReductionTrace] = {item.site: item for item in trace.reductions}
        self.elementary: dict[str, ElementaryFunctionTrace] = {
            item.site: item for item in trace.elementary_functions
        }

    def stored(self, site: str) -> FloatTensor:
        return self.stores[site].stored

    def pre_round(self, site: str) -> Float64Tensor:
        return self.stores[site].pre_round

    def mode(self, site: str) -> NumericMode:
        return self.stores[site].numeric_mode

    def store_ref(self, site: str, part: str = "stored") -> JsonObject:
        if site not in self.stores:
            raise KeyError(f"{self.kind} trace has no store {site}")
        return {"trace": self.kind, "kind": "store", "site": site, "part": part}

    def elementary_ref(self, site: str, part: str) -> JsonObject:
        if site not in self.elementary:
            raise KeyError(f"{self.kind} trace has no elementary route {site}")
        return {"trace": self.kind, "kind": "elementary", "site": site, "part": part}

    def reduction_ref(self, site: str) -> JsonObject:
        if site not in self.reductions:
            raise KeyError(f"{self.kind} trace has no reduction {site}")
        return {"trace": self.kind, "kind": "reduction", "site": site, "part": "signed_result"}

    def store_values(self, site: str, stored_name: str) -> JsonObject:
        store_mode = self.mode(site)
        return {
            f"{stored_name}_pre_round": value_record(
                self.pre_round(site),
                "binary64",
                f"reference store {site}: binary64 value before the store",
                {"ref": self.store_ref(site, "pre_round")},
            ),
            stored_name: value_record(
                self.stored(site),
                store_mode,
                f"reference store {site}: rounded once to {store_mode.upper()}",
                {"ref": self.store_ref(site)},
            ),
        }


def story_tensors(story: JsonObject) -> tuple[FloatTensor, FloatTensor]:
    """Parse the film story's evenings into binary32 input and target tensors."""
    status = str(story.get("status", ""))
    if "fictional" not in status:
        raise AssertionError("the story must say that its evenings are fictional")
    evenings = cast(list[JsonObject], story["evenings"])
    for evening in evenings:
        rating_text = str(evening["rating_out_of_10"])
        input_texts = cast(list[str], evening["input"])
        target_texts = cast(list[str], evening["target"])
        if Fraction(rating_text) / _RATING_DENOMINATOR != Fraction(input_texts[0]):
            raise AssertionError(
                f"{evening['name']}: scaled rating does not equal rating_out_of_10 / 10"
            )
        for text in (*input_texts, *target_texts):
            if not _UNIT_LOWER_BOUND <= Fraction(text) <= _UNIT_UPPER_BOUND:
                raise AssertionError(f"{evening['name']}: {text} is outside 0..1")
    input_rows = [
        [np.float32(float(Fraction(text))) for text in cast(list[str], evening["input"])]
        for evening in evenings
    ]
    target_rows = [
        [np.float32(float(Fraction(text))) for text in cast(list[str], evening["target"])]
        for evening in evenings
    ]
    return np.asarray(input_rows, dtype=np.float32), np.asarray(target_rows, dtype=np.float32)


def story_summary(story: JsonObject) -> JsonObject:
    """Extract story labels for explainer scenes."""
    evenings = cast(list[JsonObject], story["evenings"])
    features = cast(list[JsonObject], story["features"])
    outputs = cast(list[JsonObject], story["outputs"])
    return {
        "title": story["title"],
        "status": story["status"],
        "rows": [evening["name"] for evening in evenings],
        "features": [
            {key: feature[key] for key in ("key", "name", "short", "scale")} for feature in features
        ],
        "outputs": [
            {key: output[key] for key in ("key", "name", "short", "scale", "kind")}
            for output in outputs
        ],
        "rating_out_of_10": {
            "value": [evening["rating_out_of_10"] for evening in evenings],
            "storage": "label",
            "note": "the story's ratings out of 10, as written (decimal text)",
        },
        "source": STORY_RELATIVE_PATH.as_posix(),
    }


def _load_disk_fixture(profile_path: Path, profile: JsonObject, name: str) -> FloatTensor:
    fixtures = cast(JsonObject, profile["fixtures"])
    item = cast(JsonObject, fixtures[name])
    fixture_path = (profile_path.parent / str(item["path"])).resolve(strict=True)
    raw_bytes = fixture_path.read_bytes()
    expected_bytes = int(cast(int, item["byte_count"]))
    if len(raw_bytes) != expected_bytes:
        raise ValueError(f"fixture {name} has {len(raw_bytes)} bytes; expected {expected_bytes}")
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=len(raw_bytes),
        maximum_tensor_count=1,
        maximum_total_payload_byte_count=len(raw_bytes),
    )
    (tensor_record,) = decode_tensorpack(
        raw_bytes, expected_sha256=str(item["sha256"]), resource_budget=budget
    )
    return (
        np.frombuffer(tensor_record.payload, dtype="<f4")
        .reshape(tensor_record.shape)
        .astype(np.float32)
    )


def _model_from_profile(profile: JsonObject) -> ModelConfiguration:
    model = cast(JsonObject, profile["model_configuration"])
    return ModelConfiguration(
        input_width=int(cast(int, model["input_width"])),
        model_width=int(cast(int, model["model_width"])),
        intermediate_width=int(cast(int, model["intermediate_width"])),
        block_count=int(cast(int, model["block_count"])),
        output_width=int(cast(int, model["output_width"])),
        output_bias=bool(model["output_bias"]),
        rms_epsilon=float(cast(float, model["rms_epsilon"])),
    )


def _workload_from_profile(profile: JsonObject) -> WorkloadConfiguration:
    workload = cast(JsonObject, profile["workload_configuration"])
    return WorkloadConfiguration(
        batch_size=int(cast(int, workload["batch_size"])),
        loss_identity=cast(LossIdentity, workload["loss_identity"]),
    )


def _initial_parameters(model_configuration: ModelConfiguration) -> dict[str, FloatTensor]:
    payload = initialization_input_bytes(PARAMETER_SEED)
    initialization_input = decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_input_sha256(payload),
    )
    return {
        name: np.asarray(tensor, dtype=np.float32).copy()
        for name, tensor in initialize_parameters(model_configuration, initialization_input).items()
    }


@dataclass(frozen=True)
class ExplainerSetup:
    """Immutable loaded profile, story tensors, initial weights, and canonical runner context."""

    repository_root: Path
    profile_sha256: str
    profile: JsonObject
    story_bytes: bytes
    story: JsonObject
    model_configuration: ModelConfiguration
    workload: WorkloadConfiguration
    optimizer_configuration: OptimizerConfiguration
    parameter_plan: ParameterShapePlan
    registry_port: OptimizerParameterRegistryPort
    input_tensor: FloatTensor
    target_tensor: FloatTensor
    initial_parameters: Mapping[str, FloatTensor]
    specs: tuple[ParameterSpec, ...]
    run_identity: str

    @classmethod
    def load(cls, repository_root: Path) -> ExplainerSetup:
        resolved_root = repository_root.resolve(strict=True)
        profile_path = resolved_root / PROFILE_RELATIVE_PATH
        profile_bytes = profile_path.read_bytes()
        profile = cast(JsonObject, json.loads(profile_bytes))
        story_bytes = (resolved_root / STORY_RELATIVE_PATH).read_bytes()
        story = cast(JsonObject, json.loads(story_bytes))
        input_tensor, target_tensor = story_tensors(story)
        fixture_input = _load_disk_fixture(profile_path, profile, "input")
        fixture_target = _load_disk_fixture(profile_path, profile, "target")
        if np.array_equal(input_tensor, fixture_input) or np.array_equal(
            target_tensor, fixture_target
        ):
            raise AssertionError("the story's evenings must not be the profile's fixtures")
        model_configuration = _model_from_profile(profile)
        workload = _workload_from_profile(profile)
        optimizer_section = cast(JsonObject, profile["optimizer_configuration"])
        optimizer_configuration = _build_optimizer_configuration(
            optimizer_section,
            weight_decay=float(cast(float, optimizer_section["weight_decay"])),
        )
        run_identity = hashlib.sha256(
            canonical_bytes(
                {
                    "model_configuration": profile["model_configuration"],
                    "workload_configuration": profile["workload_configuration"],
                }
            )
        ).hexdigest()
        return cls(
            repository_root=resolved_root,
            profile_sha256=hashlib.sha256(profile_bytes).hexdigest(),
            profile=profile,
            story_bytes=story_bytes,
            story=story,
            model_configuration=model_configuration,
            workload=workload,
            optimizer_configuration=optimizer_configuration,
            parameter_plan=plan_parameter_shapes(model_configuration),
            registry_port=canonical_optimizer_parameter_registry_port(),
            input_tensor=input_tensor,
            target_tensor=target_tensor,
            initial_parameters=_initial_parameters(model_configuration),
            specs=parameter_specs(model_configuration),
            run_identity=run_identity,
        )

    def optimizer_config(
        self,
        weight_decay: float,
        *,
        variant: OptimizerVariant | None = None,
        momentum: float | None = None,
    ) -> OptimizerConfiguration:
        optimizer_section = cast(JsonObject, self.profile["optimizer_configuration"])
        return _build_optimizer_configuration(
            optimizer_section,
            weight_decay=weight_decay,
            variant=variant,
            momentum=momentum,
        )

    def evaluate_uncached(
        self,
        parameters: Mapping[str, FloatTensor],
        mode: NumericMode,
        *,
        capture_trace: bool,
    ) -> ForwardEvaluation:
        numeric = ForwardNumericRequest(mode, capture_trace)
        request = ForwardEvaluationRequest(BATCH_IDENTITY, self.run_identity, numeric, False)
        return evaluate_forward(
            self.model_configuration, self.workload, parameters, self.input_tensor, request
        )

    def evaluate_cached(
        self,
        parameters: Mapping[str, FloatTensor],
        mode: NumericMode,
        *,
        capture_trace: bool,
    ) -> ForwardResult:
        numeric = ForwardNumericRequest(mode, capture_trace)
        request = CachedForwardRequest(BATCH_IDENTITY, self.run_identity, numeric)
        return forward(
            self.model_configuration, self.workload, parameters, self.input_tensor, request
        )

    def run_backward(
        self,
        parameters: Mapping[str, FloatTensor],
        forward_result: ForwardResult,
    ) -> BackwardResult:
        request = BackwardRequest(self.target_tensor, self.run_identity)
        return backward(
            self.model_configuration, self.workload, parameters, forward_result, request
        )

    def loss_and_gradients(
        self, parameters: Mapping[str, FloatTensor]
    ) -> tuple[np.float32, dict[str, FloatTensor], GradientRegistry]:
        cached = self.evaluate_cached(parameters, "fp32", capture_trace=False)
        result = self.run_backward(parameters, cached)
        gradients = {
            name: np.asarray(tensor, dtype=np.float32).copy()
            for name, tensor in result.gradient_registry.entries.items()
        }
        return np.float32(result.loss), gradients, result.gradient_registry

    def loss_only(self, parameters: Mapping[str, FloatTensor]) -> np.float32:
        evaluation = self.evaluate_uncached(parameters, "fp32", capture_trace=False)
        return np.float32(
            loss_value(
                self.model_configuration,
                self.workload,
                evaluation.output,
                self.target_tensor,
                "fp32",
            )
        )

    def operand(self, tensor: FloatTensor, mode: NumericMode) -> FloatTensor:
        return store_float_tensor(np.asarray(tensor, dtype=np.float32).astype(np.float64), mode)


def _build_optimizer_configuration(
    optimizer_section: JsonObject,
    *,
    weight_decay: float,
    variant: OptimizerVariant | None = None,
    momentum: float | None = None,
) -> OptimizerConfiguration:
    chosen_variant = cast(
        OptimizerVariant,
        optimizer_section["optimizer_variant"] if variant is None else variant,
    )
    return OptimizerConfiguration(
        optimizer_variant=chosen_variant,
        learning_rate=float(cast(float, optimizer_section["learning_rate"])),
        beta_one=float(cast(float, optimizer_section["beta_one"])),
        beta_two=float(cast(float, optimizer_section["beta_two"])),
        optimizer_epsilon=float(cast(float, optimizer_section["optimizer_epsilon"])),
        weight_decay=float(weight_decay),
        momentum=momentum,
        variant_payload=OptimizerVariantPayload(),
    )
