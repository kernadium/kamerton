"""Assemble, write, and check the docs explainer trace and trace-identity artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.configuration.source_closure import (
    canonical_source_closure,
    imported_canonical_modules,
)
from kamerton_canonical.data_type import CANONICAL_NUMERICS_ID, NumericMode

from .backward import BackwardContext, build_backward_steps, loss_step
from .forward import build_forward_steps
from .learning import DATA_SEED, EVENING_COUNT, ORDER_SEED, build_learning_section
from .muon import run_canonical_muon
from .optimizers import run_canonical_adamw, run_comparison_adam, run_comparison_sgd
from .setup import (
    BATCH_IDENTITY,
    DETAIL_STEP_COUNT,
    IDENTITY_RELATIVE_PATH,
    IDENTITY_SCHEMA,
    MODES,
    OUTPUT_RELATIVE_PATH,
    PARAMETER_LABELS,
    PARAMETER_SEED,
    PROFILE_RELATIVE_PATH,
    SCHEMA,
    STEP_COUNT,
    STORY_INPUT_SOURCE,
    STORY_RELATIVE_PATH,
    STORY_TARGET_SOURCE,
    ExplainerSetup,
    TraceIndex,
    require_bitwise_equal,
    story_summary,
    value_record,
)

_PACKAGE_MODULES: Final[tuple[str, ...]] = (
    "__init__.py",
    "__main__.py",
    "setup.py",
    "forward_operations.py",
    "forward.py",
    "backward_operations.py",
    "backward.py",
    "optimizers.py",
    "newton_schulz.py",
    "muon.py",
    "learning.py",
    "assemble.py",
)
_OPTIMIZER_ORDER: Final[list[JsonValue]] = ["adamw", "adam", "sgd_momentum", "muon"]


def reference_sources_digest(repository_root: Path) -> str:
    """Hash the full canonical-reference source closure imported by explainer_trace."""
    resolved_root = repository_root.resolve(strict=True)
    source_root = resolved_root / "canonical-reference/src/kamerton_canonical"
    package_dir = Path(__file__).resolve().parent
    package_paths = tuple(package_dir / module_name for module_name in _PACKAGE_MODULES)
    entries = imported_canonical_modules(source_root, package_paths)
    identities = {
        path.relative_to(resolved_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in canonical_source_closure(source_root, entries)
    }
    return hashlib.sha256(canonical_bytes(identities)).hexdigest()


def _parameters_section(setup: ExplainerSetup) -> JsonObject:
    section: JsonObject = {}
    for spec in setup.specs:
        block_index = (spec.block_number or 0) + 1
        label = PARAMETER_LABELS[spec.role].format(block=block_index)
        layout = "[output row][input column]" if spec.kind == "matrix_weight" else "[position]"
        section[spec.name] = value_record(
            setup.initial_parameters[spec.name],
            "fp32",
            f"reference initialize_parameters (seed {PARAMETER_SEED:#x}, provisional)",
            {
                "label": label,
                "role": spec.role,
                "kind": spec.kind,
                "ref": {"kind": "initial_parameter", "name": spec.name},
                "layout": layout,
            },
        )
    return section


def _verify_cached_matches_uncached(
    mode: NumericMode, uncached_index: TraceIndex, cached_index: TraceIndex
) -> None:
    if list(uncached_index.stores) != list(cached_index.stores):
        raise AssertionError("inference and training forward record different store sites")
    for site in uncached_index.stores:
        require_bitwise_equal(
            f"{mode} {site} stored (cache vs no cache)",
            uncached_index.stored(site),
            cached_index.stored(site),
        )
        require_bitwise_equal(
            f"{mode} {site} pre-round (cache vs no cache)",
            uncached_index.pre_round(site),
            cached_index.pre_round(site),
        )


def _mode_inference_and_training(
    setup: ExplainerSetup, mode: NumericMode
) -> tuple[JsonObject, JsonObject]:
    uncached = setup.evaluate_uncached(setup.initial_parameters, mode, capture_trace=True)
    cached = setup.evaluate_cached(setup.initial_parameters, mode, capture_trace=True)
    uncached_index = TraceIndex(uncached.numeric_trace, "forward")
    cached_index = TraceIndex(cached.numeric_trace, "forward")
    _verify_cached_matches_uncached(mode, uncached_index, cached_index)
    base = f"/inference/{mode}"
    order, steps = build_forward_steps(setup, uncached_index, mode, base, cached.activation_record)
    inference_entry: JsonObject = {
        "mode": mode,
        "path": (
            "evaluate_forward(retain_activation_cache=False): prediction only, no activation cache"
        ),
        "order": list(order),
        "steps": steps,
        "output": f"{base}/steps/output_projection/values/output",
    }
    backward_result = setup.run_backward(setup.initial_parameters, cached)
    backward_index = TraceIndex(backward_result.numeric_trace, "backward")
    loss = loss_step(setup, uncached_index, backward_index, mode)
    backward_order, backward_steps_map = build_backward_steps(
        BackwardContext(
            setup=setup,
            backward_index=backward_index,
            forward_index=uncached_index,
            mode=mode,
            base=f"/training/{mode}/backward",
            forward_base=base,
            cached_record=cached.activation_record,
        )
    )
    gradients: JsonObject = {
        name: value_record(
            np.asarray(tensor, dtype=np.float32),
            "fp32",
            "reference backward gradient_registry "
            "(weight gradients are stored in FP32 in every mode)",
            {"ref": {"kind": "gradient", "name": name}},
        )
        for name, tensor in backward_result.gradient_registry.entries.items()
    }
    require_bitwise_equal(
        f"{mode} loss",
        np.float32(backward_result.loss),
        np.asarray(backward_index.stored("loss"), dtype=np.float32).reshape(()),
    )
    training_entry: JsonObject = {
        "mode": mode,
        "forward": {
            "same_as": base,
            "bitwise_identical": True,
            "note": (
                "forward(retain_activation_cache=True) stores the same values bit for bit; "
                "the cache keeps them for the backward pass"
            ),
        },
        "loss": loss,
        "backward": {"order": list(backward_order), "steps": backward_steps_map},
        "gradients": gradients,
        "input_gradient": value_record(
            np.asarray(backward_result.input_gradient, dtype=np.float32),
            mode,
            "reference backward input_gradient (dL/dx)",
            {"ref": {"kind": "input_gradient"}},
        ),
    }
    return inference_entry, training_entry


def _inference_and_training(setup: ExplainerSetup) -> tuple[JsonObject, JsonObject]:
    inference: JsonObject = {}
    training: JsonObject = {}
    for mode in MODES:
        inference[mode], training[mode] = _mode_inference_and_training(setup, mode)
    return inference, training


def _about_section(setup: ExplainerSetup, reference_sha256: str) -> JsonObject:
    return {
        "generated_by": "kamerton_quality.docs_site.explainer_trace",
        "reference": {
            "reference_sources_sha256": reference_sha256,
            "numerics_id": CANONICAL_NUMERICS_ID,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "device": "CPU",
        },
        "profile": {
            "path": PROFILE_RELATIVE_PATH.as_posix(),
            "sha256": setup.profile_sha256,
            "note": (
                "configuration, seed and optimizer settings from the profile; input and target "
                "from the film story instead of the profile's fixtures"
            ),
        },
        "inputs": {
            "kind": "story",
            "path": STORY_RELATIVE_PATH.as_posix(),
            "sha256": hashlib.sha256(setup.story_bytes).hexdigest(),
            "status": setup.story["status"],
            "batch_identity": BATCH_IDENTITY,
        },
        "seed": {
            "value": f"{PARAMETER_SEED:#018x}",
            "status": "provisional",
            "note": "the conformance scenario's seed, the same one the other network pages use",
        },
        "pointers": (
            "Paths into this file are JSON Pointers (RFC 6901), for example "
            "/inference/fp32/steps/block0.rmsnorm/values/mean_square/value/0"
        ),
        "outline": {
            "/network": (
                "configuration, parameter_order, parameters (starting weights), input, target"
            ),
            "/inference/{mode}": (
                "mode = fp32 | bf16; order (step ids in execution order); steps/{id}: title, op, "
                "site, equation, reads (pointers to inputs), values/{name}: a value record"
            ),
            "/training/{mode}": (
                "forward (same_as /inference/{mode}, bitwise identical); loss (a step); "
                "backward (order, steps); gradients/{parameter}; input_gradient"
            ),
            "/optimizers": (
                "order, steps, detail_steps, then one run per optimizer id: label, provenance, "
                "settings, loss/value[k] (loss after k steps), history/{k}: gradient and "
                "parameters_after, detail/{k}/{parameter}: per-element update arithmetic for "
                "k <= detail_steps; muon also definition and newton_schulz/{k}/{parameter}"
            ),
            "value record": (
                "{value, storage, shape, source, ref?, layout?}: ref locates the value in the "
                "reference run (store, elementary, reduction, operand, cache, gradient, fixture)"
            ),
        },
        "real_values_only": (
            "Every number in this file is a real computed value. An animation may interpolate "
            "between two recorded values for presentation, but an interpolated frame is never a "
            "real network or optimizer state and must not be captioned as one."
        ),
    }


def _semantics_section() -> JsonObject:
    return {
        "storage": {
            "fp32": "IEEE binary32 as the reference stores it (round to nearest, ties to even)",
            "bf16": (
                "bfloat16 as the reference stores it: rounded once directly from binary64 "
                "(round to nearest, ties to even), held in a binary32 container whose low 16 bits "
                "are zero"
            ),
            "binary64": (
                "IEEE binary64 as the reference holds it in memory: unstored intermediates "
                "(dot-product terms, sums before the store, sigmoid values) and binary64 "
                "statistics (the inverse RMS)"
            ),
            "exact": "an integer",
            "label": "text, not a number",
        },
        "numbers": (
            "fp32 and bf16 values are written as the shortest decimal that round-trips binary32 "
            "(Math.fround(x) gives the exact stored value back); binary64 values are written as "
            "the shortest decimal that round-trips binary64"
        ),
        "graph_arithmetic": (
            "Each operation reads stored operands (rounded into the execution mode), computes in "
            "binary64 and rounds once at its declared store. Weight, bias and gain gradients and "
            "the loss are stored in FP32 in both modes; activations and activation gradients use "
            "the execution mode."
        ),
        "modes": {
            "fp32": "every store rounds to binary32 (the running example on the network pages)",
            "bf16": (
                "activation stores and compute operands round to bfloat16; master weights, weight "
                "gradients, the loss and the optimizer stay FP32"
            ),
        },
        "provenance": {
            "canonical-reference": "computed by the project's canonical reference implementation",
            "derived-comparison": (
                "computed by this package for educational comparison only; not an engine optimizer"
            ),
        },
    }


def _network_section(setup: ExplainerSetup) -> JsonObject:
    configuration = setup.model_configuration
    names: list[JsonValue] = [spec.name for spec in setup.specs]
    parameter_count = int(sum(tensor.size for tensor in setup.initial_parameters.values()))
    return {
        "configuration": {
            "input_width": configuration.input_width,
            "model_width": configuration.model_width,
            "intermediate_width": configuration.intermediate_width,
            "block_count": configuration.block_count,
            "output_width": configuration.output_width,
            "output_bias": configuration.output_bias,
            "rms_epsilon": configuration.rms_epsilon,
            "batch_size": setup.workload.batch_size,
            "loss": setup.workload.loss_identity,
            "parameter_count": parameter_count,
        },
        "parameter_order": names,
        "parameters": _parameters_section(setup),
        "input": value_record(
            setup.input_tensor,
            "fp32",
            STORY_INPUT_SOURCE,
            {"layout": "[row b][input k]", "ref": {"kind": "story", "name": "input"}},
        ),
        "target": value_record(
            setup.target_tensor,
            "fp32",
            STORY_TARGET_SOURCE,
            {"layout": "[row b][output o]", "ref": {"kind": "story", "name": "target"}},
        ),
        "story": story_summary(setup.story),
    }


def build_trace(repository_root: Path) -> JsonObject:
    """Compute the complete docs explainer trace document from canonical owners."""
    setup = ExplainerSetup.load(repository_root)
    reference_sha256 = reference_sources_digest(setup.repository_root)
    inference, training = _inference_and_training(setup)
    adamw = run_canonical_adamw(setup)
    adam = run_comparison_adam(setup)
    sgd = run_comparison_sgd(setup)
    muon = run_canonical_muon(setup)
    adamw_start = cast(list[float], cast(JsonObject, adamw["loss"])["value"])[0]
    for run in (adam, sgd, muon):
        run_start = cast(list[float], cast(JsonObject, run["loss"])["value"])[0]
        if run_start != adamw_start:
            raise AssertionError("every optimizer run must start from the same weights and loss")
    learning = build_learning_section(setup, reference_sha256)
    return {
        "schema": SCHEMA,
        "about": _about_section(setup, reference_sha256),
        "semantics": _semantics_section(),
        "network": _network_section(setup),
        "inference": inference,
        "training": training,
        "learning": learning,
        "optimizers": {
            "order": list(_OPTIMIZER_ORDER),
            "steps": STEP_COUNT,
            "detail_steps": DETAIL_STEP_COUNT,
            "mode": "fp32 (every run uses the reference forward and backward in FP32 mode)",
            "same_batch_every_step": (
                "each step trains on the same two rows (the profile's only batch)"
            ),
            "adamw": adamw,
            "adam": adam,
            "sgd_momentum": sgd,
            "muon": muon,
        },
    }


def _is_json_leaf(item: JsonValue) -> bool:
    if isinstance(item, list):
        return all(_is_json_leaf(element) for element in item)
    return not isinstance(item, dict)


def format_trace_json(value: JsonValue, depth: int = 0) -> str:
    """Format readable JSON: objects indented one space per level, numeric arrays on one line."""
    if isinstance(value, dict):
        if not value:
            return "{}"
        padding = " " * (depth + 1)
        members = [
            f"{padding}{json.dumps(key, ensure_ascii=False)}: {format_trace_json(item, depth + 1)}"
            for key, item in value.items()
        ]
        return "{\n" + ",\n".join(members) + "\n" + " " * depth + "}"
    if isinstance(value, list) and not _is_json_leaf(value):
        padding = " " * (depth + 1)
        items = ",\n".join(padding + format_trace_json(item, depth + 1) for item in value)
        return "[\n" + items + "\n" + " " * depth + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def build_identity(trace: Mapping[str, JsonValue], trace_bytes: bytes) -> JsonObject:
    """Build tools/docs-site/data/explainer/trace-identity.json from the assembled trace."""
    about = cast(JsonObject, trace["about"])
    reference = cast(JsonObject, about["reference"])
    profile = cast(JsonObject, about["profile"])
    seed = cast(JsonObject, about["seed"])
    learning = cast(JsonObject, trace["learning"])
    learning_about = cast(JsonObject, learning["about"])
    learning_training = cast(JsonObject, learning_about["training"])
    learning_bytes = (json.dumps(learning, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    return {
        "schema": IDENTITY_SCHEMA,
        "about": "The explainer's trace and its inputs.",
        "current": {
            "path": OUTPUT_RELATIVE_PATH.as_posix(),
            "sha256": hashlib.sha256(trace_bytes).hexdigest(),
            "bytes": len(trace_bytes),
            "generator": "kamerton_quality.docs_site.explainer_trace",
            "inputs": about["inputs"],
            "reference_sources_sha256": reference["reference_sources_sha256"],
            "profile": {"path": profile["path"], "sha256": profile["sha256"]},
            "seed": seed["value"],
        },
        "learning": {
            "embedded_in": OUTPUT_RELATIVE_PATH.as_posix(),
            "pointer": "/learning",
            "sha256": hashlib.sha256(learning_bytes).hexdigest(),
            "bytes": len(learning_bytes),
            "generator": "kamerton_quality.docs_site.explainer_trace.learning",
            "data_seed": DATA_SEED,
            "order_seed": ORDER_SEED,
            "evening_count": EVENING_COUNT,
            "steps": learning_training["steps"],
            "reference_sources_sha256": reference["reference_sources_sha256"],
        },
    }


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def write_explainer_trace(repository_root: Path) -> tuple[Path, Path]:
    """Generate and atomically write trace.json and trace-identity.json."""
    resolved_root = repository_root.resolve(strict=True)
    trace = build_trace(resolved_root)
    trace_bytes = (format_trace_json(trace) + "\n").encode("utf-8")
    identity = build_identity(trace, trace_bytes)
    identity_bytes = (json.dumps(identity, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    output_path = resolved_root / OUTPUT_RELATIVE_PATH
    identity_path = resolved_root / IDENTITY_RELATIVE_PATH
    _atomic_write_bytes(output_path, trace_bytes)
    _atomic_write_bytes(identity_path, identity_bytes)
    return output_path, identity_path


def check_explainer_trace(repository_root: Path) -> None:
    """Verify existing trace.json and trace-identity.json match freshly generated bytes."""
    resolved_root = repository_root.resolve(strict=True)
    trace = build_trace(resolved_root)
    trace_bytes = (format_trace_json(trace) + "\n").encode("utf-8")
    identity_bytes = (
        json.dumps(build_identity(trace, trace_bytes), ensure_ascii=False, indent=1) + "\n"
    ).encode("utf-8")
    output_path = resolved_root / OUTPUT_RELATIVE_PATH
    identity_path = resolved_root / IDENTITY_RELATIVE_PATH
    if output_path.read_bytes() != trace_bytes:
        raise SystemExit(f"{output_path} differs from freshly generated explainer trace")
    if identity_path.read_bytes() != identity_bytes:
        raise SystemExit(f"{identity_path} differs from freshly generated trace identity")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to generate or check the docs explainer trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).resolve().parents[6])
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--write", action="store_true")
    operation.add_argument("--check", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.check:
        check_explainer_trace(arguments.repository_root)
        print("Explainer trace and trace-identity match canonical reference outputs.")
        return
    output_path, identity_path = write_explainer_trace(arguments.repository_root)
    print(f"wrote {output_path} ({output_path.stat().st_size} bytes)")
    print(f"wrote {identity_path} ({identity_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
