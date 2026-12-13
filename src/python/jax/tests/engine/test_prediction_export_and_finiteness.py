"""CPU-safe regression tests for two-stage finiteness reductions and lean prediction export."""

from __future__ import annotations

import dataclasses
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

from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._differentiable_graph import complete_graph_forward
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.stablehlo_export import export_prediction_module, shape_spec
from kamerton_jax.kernels._finiteness import _all_finite, _row_finite
from kamerton_jax.optimizer.device_program.programs import _finite_status
from kamerton_jax.runner.stablehlo_export import export_configuration_bundle, main

from .graph_test_support import LossIdentity, graph_configuration

_REDUCE_2D_PATTERN = re.compile(r"across dimensions = \[0, 1\]")


def _prediction_configuration(
    *,
    compute_dtype: Literal["bf16", "fp32"],
    output_bias: bool,
    loss_identity: LossIdentity | None = None,
    with_optimizer: bool = False,
) -> ConfigurationRecord:
    base = graph_configuration(
        compute_dtype=compute_dtype,
        loss_identity="mean_squared_error" if loss_identity is None else loss_identity,
    )
    assert base.workload_configuration is not None
    workload = dataclasses.replace(base.workload_configuration, loss_identity=loss_identity)
    model = ModelConfiguration(
        input_width=4,
        model_width=6,
        intermediate_width=8,
        block_count=2,
        output_width=3,
        output_bias=output_bias,
        rms_epsilon=1.0e-5,
    )
    optimizer = (
        OptimizerConfiguration(
            optimizer_variant="adamw32",
            learning_rate=1.0e-3,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1.0e-8,
            weight_decay=0.01,
            variant_payload=OptimizerVariantPayload(),
        )
        if with_optimizer
        else None
    )
    return dataclasses.replace(
        base,
        model_configuration=model,
        workload_configuration=workload,
        optimizer_configuration=optimizer,
    )


class WhenEvaluatingTwoStageFiniteness:
    @pytest.mark.parametrize(
        "shape",
        ((), (16,), (1, 32), (8, 16), (2, 4, 8)),
        ids=("rank0", "rank1", "rank2-b1", "rank2", "rank3"),
    )
    @pytest.mark.parametrize("dtype_name", ("float32", "bfloat16"), ids=("fp32", "bf16"))
    @pytest.mark.parametrize(
        ("planted", "expected"),
        (
            (None, True),
            (-0.0, True),
            (1.0e-38, True),
            (float("nan"), False),
            (float("inf"), False),
            (float("-inf"), False),
        ),
        ids=("finite", "neg-zero", "subnormal", "nan", "pos-inf", "neg-inf"),
    )
    def should_match_direct_isfinite_across_ranks_dtypes_and_special_values(
        self,
        shape: tuple[int, ...],
        dtype_name: Literal["float32", "bfloat16"],
        planted: float | None,
        expected: bool,
    ) -> None:
        # Given: an array of the selected rank and dtype with an optional planted special value
        host = np.linspace(-1.5, 1.5, int(np.prod(shape)) if shape else 1, dtype=np.float32)
        if planted is not None:
            host[-1] = np.float32(planted)
        reshaped = host.reshape(shape) if shape else np.float32(host[0])
        target_dtype = jnp.float32 if dtype_name == "float32" else jnp.bfloat16
        array = jnp.asarray(reshaped, dtype=target_dtype)

        # When: comparing two-stage _all_finite against direct jnp.all(jnp.isfinite(...))
        two_stage = bool(_all_finite(array))
        direct = bool(jnp.all(jnp.isfinite(array)))

        # Then: both boolean results match identically and equal the expected truth value
        assert two_stage is expected
        assert two_stage is direct

    @pytest.mark.parametrize(
        ("corrupt_index", "expected"),
        ((None, True), (0, False), (1, False), (2, False)),
        ids=("all-finite", "bad-first", "bad-middle", "bad-last"),
    )
    def should_match_conjunction_when_checking_multiple_same_shape_arrays(
        self,
        corrupt_index: int | None,
        expected: bool,
    ) -> None:
        # Given: three same-shape 2D arrays with an optional nonfinite value in one operand
        arrays = [np.ones((4, 8), dtype=np.float32) for _ in range(3)]
        if corrupt_index is not None:
            arrays[corrupt_index][2, 5] = np.float32("inf")
        jax_arrays = tuple(jnp.asarray(item) for item in arrays)

        # When: evaluating multi-operand _all_finite and direct conjunction
        observed = bool(_all_finite(*jax_arrays))
        direct = bool(
            jnp.all(jnp.isfinite(jax_arrays[0]))
            & jnp.all(jnp.isfinite(jax_arrays[1]))
            & jnp.all(jnp.isfinite(jax_arrays[2]))
        )

        # Then: multi-operand _all_finite matches the exact conjunction
        assert observed is expected
        assert observed is direct

    def should_emit_two_stage_reductions_without_zero_parallel_dim_2d_reduce(self) -> None:
        # Given: a 2D StableHLO lowering of _all_finite
        lowered = jax.jit(_all_finite).lower(shape_spec((16, 32), jnp.float32))
        mlir_text = lowered.as_text("stablehlo", debug_info=False)

        # When: inspecting emitted stablehlo.reduce dimension lists
        # Then: reduction lowers to [1] then [0] in int32, never 2D [0, 1] or i1 reduce
        assert "across dimensions = [1]" in mlir_text
        assert "across dimensions = [0]" in mlir_text
        assert _REDUCE_2D_PATTERN.search(mlir_text) is None
        assert "stablehlo.add" in mlir_text
        assert "tensor<i32>" in mlir_text
        assert "reducer(%arg1: tensor<i1>" not in mlir_text

    def should_preserve_per_row_boolean_mask_from_row_finite(self) -> None:
        # Given: a 2D array with one nonfinite entry in row 2
        host = np.ones((4, 8), dtype=np.float32)
        host[2, 5] = np.float32("nan")
        array = jnp.asarray(host)

        # When: evaluating _row_finite
        row_mask = np.asarray(_row_finite(array))

        # Then: the rank-1 per-row boolean mask marks only row 2 false
        assert row_mask.shape == (4,)
        assert row_mask.dtype == np.bool_
        assert row_mask.tolist() == [True, True, False, True]

    def should_emit_int32_status_reductions_for_optimizer_finite_status(self) -> None:
        # Given: a 1D StableHLO lowering of optimizer _finite_status
        lowered = jax.jit(_finite_status).lower(
            shape_spec((1024,), jnp.float32),
            shape_spec((1024,), jnp.float32),
        )
        mlir_text = lowered.as_text("stablehlo", debug_info=False)

        # When: inspecting emitted optimizer status reduction ops
        # Then: reduction accumulates in int32 and avoids boolean stablehlo.reduce
        assert "tensor<i32>" in mlir_text
        assert "stablehlo.reduce(" in mlir_text
        assert "tensor<i1>, %arg" not in mlir_text

    def should_bound_each_int32_accumulator_axis_rather_than_total_tensor_elements(self) -> None:
        # Given: a wide batch of short rows exceeding 2^31 total elements with each axis < 2^31
        wide_short = shape_spec((2_000_000_000, 4), jnp.float32)
        oversize_rows = shape_spec((1 << 31, 4), jnp.float32)
        oversize_cols = shape_spec((4, 1 << 31), jnp.float32)
        oversize_flat = shape_spec((1 << 31,), jnp.float32)

        # When: tracing per-row and full reductions at the 2^31 per-accumulator boundary
        wide_row_lowered = jax.jit(_row_finite).lower(wide_short)
        wide_all_lowered = jax.jit(_all_finite).lower(wide_short)
        oversize_row_mask_lowered = jax.jit(_row_finite).lower(oversize_rows)

        # Then: multi-axis tensors whose individual reduced axes stay below 2^31 trace cleanly,
        # while any single accumulator axis >= 2^31 refuses at trace time
        assert "stablehlo.reduce(" in wide_row_lowered.as_text("stablehlo", debug_info=False)
        assert "stablehlo.reduce(" in wide_all_lowered.as_text("stablehlo", debug_info=False)
        assert "stablehlo.reduce(" in oversize_row_mask_lowered.as_text(
            "stablehlo", debug_info=False
        )
        with pytest.raises(ValueError, match="fewer than 2\\^31 flags per accumulator"):
            jax.jit(_all_finite).lower(oversize_rows)
        with pytest.raises(ValueError, match="fewer than 2\\^31 flags per accumulator"):
            jax.jit(_row_finite).lower(oversize_cols)
        with pytest.raises(ValueError, match="fewer than 2\\^31 flags per accumulator"):
            jax.jit(_finite_status).lower(oversize_flat)


class WhenExportingLeanPredictionStableHlo:
    @pytest.mark.parametrize(
        ("compute_dtype", "output_bias"),
        (("bf16", False), ("bf16", True), ("fp32", False)),
        ids=("bf16-no-bias", "bf16-bias", "fp32-no-bias"),
    )
    def should_emit_two_output_prepared_parameter_module_matching_full_forward_bits(
        self,
        tmp_path: Path,
        compute_dtype: Literal["bf16", "fp32"],
        output_bias: bool,
    ) -> None:
        # Given: a weights-only configuration exported with prediction_only=True via API and CLI
        configuration = _prediction_configuration(
            compute_dtype=compute_dtype, output_bias=output_bias
        )
        config_bytes = serialize_configuration(configuration)
        api_dir = tmp_path / "api"
        cli_dir = tmp_path / "cli"
        config_file = tmp_path / "configuration.json"
        config_file.write_bytes(config_bytes)

        # When: exporting through the Python API and CLI --graph-only --prediction-only
        bundle = export_configuration_bundle(
            config_bytes, api_dir, include_optimizer=False, prediction_only=True
        )
        exit_code = main(
            [
                "--configuration",
                str(config_file),
                "--output-dir",
                str(cli_dir),
                "--graph-only",
                "--prediction-only",
            ]
        )

        # Then: export is deterministic, emits 2 outputs with prepared parameters and zero 2D
        # finiteness reductions, and matches full unprepared forward bit-for-bit on JAX CPU
        assert exit_code == 0
        assert (api_dir / "manifest.json").read_bytes() == (cli_dir / "manifest.json").read_bytes()
        assert bundle.prepared_parameters is True
        assert bundle.forward_leaf_names == ("activation_cache.output_projection",)
        assert bundle.forward_leaf_dtypes == (compute_dtype,)
        assert bundle.forward.output_names == ("activation_cache.output_projection", "finite")
        assert bundle.loss is None and bundle.backward is None

        mlir_text = (api_dir / bundle.forward.mlir_filename).read_text(encoding="utf-8")
        assert _REDUCE_2D_PATTERN.search(mlir_text) is None
        main_line = next(
            line for line in mlir_text.splitlines() if "func.func public @main" in line
        )
        expected_param_type = "xbf16>" if compute_dtype == "bf16" else "xf32>"
        for param_index in range(len(bundle.parameter_names)):
            assert f"%arg{param_index}: tensor<" in main_line
            assert f"stablehlo.is_finite %arg{param_index} " not in mlir_text
            assert f"stablehlo.reduce_precision %arg{param_index}," not in mlir_text
        assert expected_param_type in main_line

        model = configuration.model_configuration
        workload = configuration.workload_configuration
        assert workload is not None
        dtype_enum = ElementDataType.BF16 if compute_dtype == "bf16" else ElementDataType.FP32
        plan = plan_parameter_shapes(model)
        rng = np.random.default_rng(20261203)
        masters = tuple(
            jnp.asarray(rng.normal(0.0, 0.25, size=tuple(item.shape.dimensions)), dtype=jnp.float32)
            for item in plan
        )
        raw_input = jnp.asarray(
            rng.normal(0.0, 0.5, size=(workload.batch_size, model.input_width)), dtype=jnp.float32
        )
        full_route = GraphNumericRoute(dtype_enum, prepared_parameters=False)
        lean_route = GraphNumericRoute(dtype_enum, prepared_parameters=True)
        prepared_params = tuple(full_route.matrix_parameter_operand(param) for param in masters)
        full_graph = complete_graph_forward(
            model, full_route, masters, full_route.store_activation_array(raw_input)
        )
        lean_graph = complete_graph_forward(
            model, lean_route, prepared_params, lean_route.store_activation_array(raw_input)
        )
        assert bool(full_graph.finite) is True
        assert bool(lean_graph.finite) is True
        assert np.asarray(full_graph.output).tobytes() == np.asarray(lean_graph.output).tobytes()

    def should_refuse_prediction_only_when_loss_or_optimizer_is_selected(
        self, tmp_path: Path
    ) -> None:
        # Given: configurations that declare a loss or an optimizer
        with_loss = _prediction_configuration(
            compute_dtype="bf16", output_bias=False, loss_identity="mean_squared_error"
        )
        with_opt = _prediction_configuration(
            compute_dtype="bf16",
            output_bias=False,
            loss_identity=None,
            with_optimizer=True,
        )
        assert with_loss.workload_configuration is not None
        plan = plan_parameter_shapes(with_loss.model_configuration)

        # When: prediction_only=True is passed to graph or bundle export
        with pytest.raises(
            ValueError, match="prediction-only StableHLO export requires null loss_identity"
        ) as graph_err:
            export_prediction_module(
                with_loss.model_configuration,
                with_loss.workload_configuration,
                plan,
                tmp_path / "graph_loss",
            )
        with pytest.raises(
            ValueError, match="prediction-only StableHLO export requires null loss_identity"
        ) as bundle_loss_err:
            export_configuration_bundle(
                serialize_configuration(with_loss),
                tmp_path / "bundle_loss",
                include_optimizer=False,
                prediction_only=True,
            )
        with pytest.raises(
            ValueError, match="prediction-only StableHLO export cannot include an optimizer"
        ) as bundle_opt_err:
            export_configuration_bundle(
                serialize_configuration(with_opt),
                tmp_path / "bundle_opt",
                include_optimizer=True,
                prediction_only=True,
            )

        # Then: every invalid combination fails closed with its exact refusal
        assert "null loss_identity" in str(graph_err.value)
        assert "null loss_identity" in str(bundle_loss_err.value)
        assert "cannot include an optimizer" in str(bundle_opt_err.value)
