"""CPU-safe unit tests for deterministic StableHLO export, shared gradient builder, and softmax."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_python_test_support.softmax_reference import (
    binary32_ulp_distance,
    binary64_softmax_cross_entropy_reference,
)

from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._differentiable_graph import complete_graph_forward
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    build_cached_jax_gradient_step,
)
from kamerton_jax.engine.stablehlo_export import export_graph_modules
from kamerton_jax.kernels.softmax_cross_entropy import _stable_softmax_cross_entropy_with_rows
from kamerton_jax.runner.stablehlo_export import export_configuration_bundle, main

from .graph_test_support import LossIdentity, graph_configuration

_BF16_DOT_PATTERN = re.compile(r"stablehlo\.dot_general[^\n]*")


@dataclasses.dataclass(frozen=True, slots=True)
class _ExportCase:
    compute_dtype: Literal["bf16", "fp32"]
    loss_identity: LossIdentity
    optimizer_variant: Literal["adamw32", "hybrid_blockwise_adamw8bit"]
    output_bias: bool
    expected_q8_count: int


def _export_configuration(
    *,
    compute_dtype: Literal["bf16", "fp32"] = "bf16",
    loss_identity: LossIdentity | None,
    optimizer_variant: Literal["adamw32", "hybrid_blockwise_adamw8bit"] | None,
    widths: tuple[int, int] = (4, 5),
    output_bias: bool = False,
) -> ConfigurationRecord:
    base = graph_configuration(
        compute_dtype=compute_dtype,
        loss_identity="mean_squared_error" if loss_identity is None else loss_identity,
    )
    assert base.workload_configuration is not None
    workload = dataclasses.replace(base.workload_configuration, loss_identity=loss_identity)
    model_width, intermediate_width = widths
    model = ModelConfiguration(
        input_width=3,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=2,
        output_width=2,
        output_bias=output_bias,
        rms_epsilon=1.0e-5,
    )
    optimizer = (
        None
        if optimizer_variant is None
        else OptimizerConfiguration(
            optimizer_variant=optimizer_variant,
            learning_rate=1.0e-3,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1.0e-8,
            weight_decay=0.01,
            variant_payload=OptimizerVariantPayload(),
        )
    )
    return dataclasses.replace(
        base,
        model_configuration=model,
        workload_configuration=workload,
        optimizer_configuration=optimizer,
    )


class WhenExportingStableHloBundles:
    @pytest.mark.parametrize(
        "case",
        (
            _ExportCase("bf16", "mean_squared_error", "adamw32", False, 0),
            _ExportCase("bf16", "softmax_cross_entropy", "hybrid_blockwise_adamw8bit", True, 0),
            _ExportCase("fp32", "mean_squared_error", "adamw32", False, 0),
        ),
        ids=("bf16-mse-adamw32", "bf16-ce-hybrid-q8-bias", "fp32-mse-adamw32"),
    )
    def should_emit_deterministic_graph_and_optimizer_mlir_modules(
        self,
        tmp_path: Path,
        case: _ExportCase,
    ) -> None:
        # Given: a canonical configuration serialized to JSON bytes
        configuration = _export_configuration(
            compute_dtype=case.compute_dtype,
            loss_identity=case.loss_identity,
            optimizer_variant=case.optimizer_variant,
            output_bias=case.output_bias,
        )
        config_bytes = serialize_configuration(configuration)
        first_dir = tmp_path / "run1"
        second_dir = tmp_path / "run2"

        # When: exporting the same configuration twice (once via API, once via CLI)
        first_bundle = export_configuration_bundle(config_bytes, first_dir)
        config_file = tmp_path / "configuration.json"
        config_file.write_bytes(config_bytes)
        exit_code = main(["--configuration", str(config_file), "--output-dir", str(second_dir)])

        # Then: both runs emit byte-identical StableHLO modules and manifests, the exported
        # jax.grad backward emits exactly 2x forward dot_general count (zero forward recomputation),
        # and every BF16 forward and backward dot_general keeps BF16 operands with FP32 accumulation
        assert exit_code == 0
        assert first_bundle.compute_dtype == case.compute_dtype
        assert first_bundle.loss is not None
        assert first_bundle.backward is not None
        assert (first_dir / "manifest.json").read_bytes() == (
            second_dir / "manifest.json"
        ).read_bytes()
        assert (
            first_bundle.forward.stablehlo_sha256
            == json.loads((second_dir / "manifest.json").read_text(encoding="utf-8"))["forward"][
                "stablehlo_sha256"
            ]
        )
        forward_mlir = (first_dir / first_bundle.forward.mlir_filename).read_text(encoding="utf-8")
        backward_mlir = (first_dir / first_bundle.backward.mlir_filename).read_text(
            encoding="utf-8"
        )
        # 2 + 3 * block_count projections: input, 3 per block (up, gate, down), output = 8
        expected_forward_dots = 2 + 3 * configuration.model_configuration.block_count
        forward_dots = _BF16_DOT_PATTERN.findall(forward_mlir)
        backward_dots = _BF16_DOT_PATTERN.findall(backward_mlir)
        assert len(forward_dots) == expected_forward_dots
        assert len(backward_dots) == 2 * expected_forward_dots
        if case.compute_dtype == "bf16":
            for dot_line in (*forward_dots, *backward_dots):
                assert "xbf16>, tensor<" in dot_line
                assert "xbf16>) -> tensor<" in dot_line
                assert "xf32>" in dot_line
                assert "lhs_precision_type = bf16" in dot_line
                assert "rhs_precision_type = bf16" in dot_line
                assert "accumulation_type = f32" in dot_line
                assert "allow_imprecise_accumulation = false" in dot_line
        assert first_bundle.optimizer_advance is not None
        assert len(first_bundle.optimizer_parameters) == len(first_bundle.parameter_names)
        q8_modules = [
            spec
            for spec in first_bundle.optimizer_parameters
            if spec.storage_kind == "blockwise_q8"
        ]
        assert len(q8_modules) == case.expected_q8_count

    @pytest.mark.parametrize(
        "compute_dtype",
        ("bf16", "fp32"),
        ids=("bf16-forward-only", "fp32-forward-only"),
    )
    def should_export_forward_only_bundle_when_selected_loss_is_absent(
        self,
        tmp_path: Path,
        compute_dtype: Literal["bf16", "fp32"],
    ) -> None:
        # Given: a forward-only configuration without a selected loss or optimizer
        configuration = _export_configuration(
            compute_dtype=compute_dtype,
            loss_identity=None,
            optimizer_variant=None,
        )

        # When: exporting the bundle through the runner entrypoint
        bundle = export_configuration_bundle(
            serialize_configuration(configuration), tmp_path / compute_dtype
        )

        # Then: only graph_forward is emitted, and loss/backward/optimizer slots are None
        assert bundle.compute_dtype == compute_dtype
        assert bundle.loss_identity is None
        assert bundle.loss is None
        assert bundle.backward is None
        assert bundle.optimizer_advance is None
        assert bundle.optimizer_parameters == ()
        assert (tmp_path / compute_dtype / bundle.forward.mlir_filename).is_file()

    def should_flag_f64_requirements_for_q8_eligible_matrix_weights(self, tmp_path: Path) -> None:
        # Given: a hybrid_blockwise_adamw8bit configuration with >= 4096-element matrix weights
        configuration = _export_configuration(
            loss_identity="softmax_cross_entropy",
            optimizer_variant="hybrid_blockwise_adamw8bit",
            widths=(64, 64),
        )
        config_bytes = serialize_configuration(configuration)

        # When: exporting the StableHLO bundle
        bundle = export_configuration_bundle(config_bytes, tmp_path / "q8")

        # Then: Q8 matrix weights request f64 preservation while binary32 parameters do not
        q8_specs = [
            spec for spec in bundle.optimizer_parameters if spec.storage_kind == "blockwise_q8"
        ]
        fp32_specs = [
            spec for spec in bundle.optimizer_parameters if spec.storage_kind == "binary32"
        ]
        assert q8_specs
        assert fp32_specs
        assert all(spec.artifact.needs_f64 for spec in q8_specs)
        assert all(not spec.artifact.needs_f64 for spec in fp32_specs)

    def should_refuse_export_when_workload_or_dtype_or_loss_contract_is_violated(
        self, tmp_path: Path
    ) -> None:
        # Given: configurations violating workload, optimizer-loss, or compute/storage dtype rules
        base = _export_configuration(
            loss_identity="mean_squared_error", optimizer_variant="adamw32"
        )
        no_workload = dataclasses.replace(base, workload_configuration=None)
        assert base.workload_configuration is not None
        no_loss_with_opt = dataclasses.replace(
            base,
            workload_configuration=dataclasses.replace(
                base.workload_configuration, loss_identity=None
            ),
        )
        mismatched_dtype = dataclasses.replace(
            base,
            execution_configuration=dataclasses.replace(
                base.execution_configuration, compute_dtype="bf16", storage_dtype="fp32"
            ),
        )
        plan = plan_parameter_shapes(base.model_configuration)

        # When: each invalid configuration or unsupported compute dtype is passed to export
        with pytest.raises(
            ValueError, match="StableHLO export requires a workload configuration"
        ) as no_workload_err:
            export_configuration_bundle(serialize_configuration(no_workload), tmp_path / "no-wl")
        with pytest.raises(
            ValueError,
            match=(
                "StableHLO optimizer export requires a workload configuration with a selected loss"
            ),
        ) as no_loss_err:
            export_configuration_bundle(
                serialize_configuration(no_loss_with_opt), tmp_path / "no-loss-opt"
            )
        with pytest.raises(
            ValueError, match=r"matching compute_dtype and storage_dtype in \('bf16', 'fp32'\)"
        ) as mismatch_err:
            export_configuration_bundle(
                serialize_configuration(mismatched_dtype), tmp_path / "mismatch"
            )
        with pytest.raises(
            ValueError, match="unsupported compute_dtype for StableHLO graph export"
        ) as fp16_err:
            export_graph_modules(
                base.model_configuration,
                base.workload_configuration,
                plan,
                tmp_path / "bad-dtype",
                compute_dtype=ElementDataType.FP16,
            )

        # Then: every violation fails closed with its exact contract refusal message
        assert "StableHLO export requires a workload configuration" in str(no_workload_err.value)
        assert (
            "StableHLO optimizer export requires a workload configuration with a selected loss"
            in str(no_loss_err.value)
        )
        assert "matching compute_dtype and storage_dtype in ('bf16', 'fp32')" in str(
            mismatch_err.value
        )
        assert "unsupported compute_dtype for StableHLO graph export" in str(fp16_err.value)


class WhenSharingSingleCachedGradientBuilderBetweenXlaAndExport:
    def should_lower_identical_dot_general_ops_from_shared_builder(self, tmp_path: Path) -> None:
        # Given: one BF16 model and workload lowered via both XLA's cached builder and export
        configuration = _export_configuration(
            loss_identity="softmax_cross_entropy",
            optimizer_variant=None,
            widths=(8, 12),
            output_bias=True,
        )
        model = configuration.model_configuration
        workload = configuration.workload_configuration
        assert workload is not None
        plan = plan_parameter_shapes(model)
        rng = np.random.default_rng(20261124)
        parameters = tuple(
            jnp.asarray(rng.normal(0.0, 0.35, size=tuple(item.shape.dimensions)).astype(np.float32))
            for item in plan
        )
        input_fp32 = jnp.asarray(
            rng.normal(0.0, 0.5, size=(workload.batch_size, model.input_width)).astype(np.float32)
        )
        target = jnp.asarray(
            rng.integers(0, model.output_width, size=(workload.batch_size,), dtype=np.uint32)
        )

        # When: evaluating the single cached gradient step directly and exporting StableHLO
        route = GraphNumericRoute(ElementDataType.BF16)
        graph = jax.jit(
            lambda params, inp: complete_graph_forward(
                model, route, params, route.store_activation_array(inp)
            )
        )(parameters, input_fp32)
        cached_step = build_cached_jax_gradient_step(model, workload, ElementDataType.BF16)
        direct_lowered = (
            jax.jit(cached_step)
            .lower(parameters, graph, target)
            .as_text("stablehlo", debug_info=False)
        )
        shared_dir = tmp_path / "shared"
        shared_dir.mkdir()
        exported = export_graph_modules(
            model, workload, plan, shared_dir, compute_dtype=ElementDataType.BF16
        )
        assert exported.backward is not None
        exported_mlir = (shared_dir / exported.backward.mlir_filename).read_text(encoding="utf-8")

        # Then: both lowerings emit the exact same count and BF16-operand FP32-accumulated dots
        direct_dots = _BF16_DOT_PATTERN.findall(direct_lowered)
        exported_dots = _BF16_DOT_PATTERN.findall(exported_mlir)
        assert len(direct_dots) == len(exported_dots) == 2 * (2 + 3 * model.block_count)
        assert all("lhs_precision_type = bf16" in line and "xf32>" in line for line in direct_dots)
        assert all(
            "lhs_precision_type = bf16" in line and "xf32>" in line for line in exported_dots
        )


class WhenDifferentiatingPureAddSoftmaxCrossEntropy:
    def should_match_binary64_loss_and_exact_symmetric_vjp_gradients(self) -> None:
        # Given: confident, ultra-confident, and tied-maxima rows
        confident = np.asarray([[10.0, 2.0, 1.0, 0.0]], dtype=np.float32)
        ultra = np.asarray([[18.0, 0.0, -1.0, -2.0]], dtype=np.float32)
        mixed = np.asarray([[10.0, 2.0, 1.0, 0.0], [5.0, 5.0, -2.0, -3.0]], dtype=np.float32)
        mixed_targets = np.asarray([0, 1], dtype=np.uint32)

        expected_confident, _, _ = binary64_softmax_cross_entropy_reference(
            confident, np.asarray([0], dtype=np.uint32)
        )
        expected_ultra, _, _ = binary64_softmax_cross_entropy_reference(
            ultra, np.asarray([0], dtype=np.uint32)
        )
        expected_mixed, expected_probs, expected_grads = binary64_softmax_cross_entropy_reference(
            mixed, mixed_targets
        )

        # When: evaluating forward and jax.vjp gradients on JAX CPU
        conf_loss, _, conf_finite, _ = _stable_softmax_cross_entropy_with_rows(
            jnp.asarray(confident), jnp.asarray([0], dtype=jnp.uint32)
        )
        ultra_loss, _, ultra_finite, _ = _stable_softmax_cross_entropy_with_rows(
            jnp.asarray(ultra), jnp.asarray([0], dtype=jnp.uint32)
        )
        mixed_logits = jnp.asarray(mixed)
        mixed_target_arr = jnp.asarray(mixed_targets)
        mixed_loss, mixed_probs, mixed_finite, _ = _stable_softmax_cross_entropy_with_rows(
            mixed_logits, mixed_target_arr
        )
        _val, pullback = jax.vjp(
            lambda values: _stable_softmax_cross_entropy_with_rows(values, mixed_target_arr)[0],
            mixed_logits,
        )
        (mixed_grads,) = pullback(jnp.asarray(1.0, dtype=jnp.float32))

        # Then: losses (<= 1 ULP), probabilities (<= 2 ULP), and jax.vjp gradients (<= 2 ULP)
        # stay within derived binary32 ULP bounds of independent binary64 references (all integer
        # logits make shifted_logits exact, B in {1, 2} makes / B exact, and zeroing row_shift
        # when y == k avoids 1/B cancellation in the target-column gradient).
        assert bool(conf_finite) and bool(ultra_finite) and bool(mixed_finite)
        assert float(ultra_loss) > 0.0
        assert binary32_ulp_distance(np.float32(conf_loss), expected_confident) <= 1
        assert binary32_ulp_distance(np.float32(ultra_loss), expected_ultra) <= 1
        assert binary32_ulp_distance(np.float32(mixed_loss), expected_mixed) <= 1
        prob_array = np.asarray(mixed_probs, dtype=np.float32)
        prob_bits = prob_array.view(np.uint32)
        assert int(prob_bits[1, 0]) == int(prob_bits[1, 1])
        assert all(
            binary32_ulp_distance(actual, expected) <= 2
            for actual, expected in zip(prob_array.flat, expected_probs.flat, strict=True)
        )
        grad_array = np.asarray(mixed_grads, dtype=np.float32)
        assert all(
            binary32_ulp_distance(actual, expected) <= 2
            for actual, expected in zip(grad_array.flat, expected_grads.flat, strict=True)
        )
