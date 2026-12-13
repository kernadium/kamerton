"""GRAPH-001 complete-stage semantic work/bytes, extending the forward GEMMs.

These are logical operator-boundary read/write inventories, NOT measured bus or
DRAM traffic. Fusion, rematerialization, caches, padding, workspace, control/status
and host transport can change actual traffic/work and are never inferred here.
No elementary function is converted to a GEMM-equivalent operation count.
"""

from dataclasses import replace

from .model_types import GraphShape, StageWork, TrainingFormats, extent, total


def _projection(
    name: str,
    shape: tuple[int, int, int],
    formats: TrainingFormats,
    count: int = 1,
    *,
    bias: bool = False,
) -> tuple[StageWork, ...]:
    rows, contraction, columns = shape
    widths = formats.storage
    input_count = extent(rows, contraction)
    output_count = extent(rows, columns)
    parameters = extent(contraction, columns)
    forward = StageWork(
        "forward",
        name,
        "affine" if bias else "projection",
        total(
            (
                extent(input_count, widths.activation),
                extent(parameters, widths.compute_parameter),
                extent(columns, widths.compute_parameter) if bias else 0,
            )
        ),
        extent(output_count, widths.activation),
        shape,
        replace(formats.forward, output="fp32") if bias else formats.forward,
        ("output_bias_add",) if bias else (),
        count,
    )
    input_gradient = StageWork(
        "backward",
        name + ".input_gradient",
        "input_gradient",
        total(
            (
                extent(output_count, widths.activation_gradient),
                extent(parameters, widths.compute_parameter),
            )
        ),
        extent(input_count, widths.activation_gradient),
        (rows, columns, contraction),
        formats.input_gradient,
        count=count,
    )
    weight_gradient = StageWork(
        "backward",
        name + ".weight_gradient",
        "weight_gradient",
        total(
            (
                extent(input_count, widths.activation),
                extent(output_count, widths.activation_gradient),
            )
        ),
        extent(parameters, widths.parameter_gradient),
        (columns, rows, contraction),
        formats.weight_gradient,
        count=count,
    )
    bias_gradient = (
        ()
        if not bias
        else (
            StageWork(
                "backward",
                name + ".bias_gradient",
                "bias_gradient",
                extent(output_count, widths.activation_gradient),
                extent(columns, widths.parameter_gradient),
                unmatched_compute=("column_reduction",),
                count=count,
            ),
        )
    )
    return forward, input_gradient, weight_gradient, *bias_gradient


def _normalization(
    name: str, shape: GraphShape, formats: TrainingFormats, count: int = 1
) -> tuple[StageWork, StageWork]:
    widths = formats.storage
    elements = extent(shape.batch_size, shape.model_width)
    activations = extent(elements, widths.activation)
    gradients = extent(elements, widths.activation_gradient)
    scale = extent(shape.model_width, widths.compute_parameter)
    statistic = extent(shape.batch_size, widths.statistic)
    return (
        StageWork(
            "forward",
            name,
            "rms_norm",
            total((activations, scale)),
            total((activations, extent(2, statistic))),
            unmatched_compute=("square/reduction/divide/epsilon/sqrt/reciprocal/scale",),
            count=count,
        ),
        StageWork(
            "backward",
            name + ".gradient",
            "rms_norm_gradient",
            total((activations, gradients, scale, statistic)),
            total((gradients, extent(shape.model_width, widths.parameter_gradient))),
            unmatched_compute=("rms_derivative/reductions/scale_gradient",),
            count=count,
        ),
    )


def graph_work(shape: GraphShape, formats: TrainingFormats) -> tuple[StageWork, ...]:
    """All forward, MSE and backward stages; repeated blocks use multiplicity, not huge lists."""
    batch, width = shape.batch_size, shape.model_width
    intermediate, blocks = shape.intermediate_width, shape.block_count
    widths = formats.storage
    activation = extent(batch, width, widths.activation)
    branch = extent(batch, intermediate, widths.activation)
    activation_gradient = extent(batch, width, widths.activation_gradient)
    branch_gradient = extent(batch, intermediate, widths.activation_gradient)
    stages = [
        *_projection("input_projection", (batch, shape.input_width, width), formats),
        *_normalization("blocks.*.rms_norm", shape, formats, blocks),
        *_projection("blocks.*.up_projection", (batch, width, intermediate), formats, blocks),
        *_projection("blocks.*.gate_projection", (batch, width, intermediate), formats, blocks),
        StageWork(
            "forward",
            "blocks.*.swiglu",
            "swiglu",
            extent(2, branch),
            branch,
            unmatched_compute=("stable_sigmoid/exp/multiply",),
            count=blocks,
        ),
        StageWork(
            "backward",
            "blocks.*.swiglu_gradient",
            "swiglu_gradient",
            total((extent(2, branch), branch_gradient)),
            extent(2, branch_gradient),
            unmatched_compute=("sigmoid_derivative/multiply",),
            count=blocks,
        ),
        *_projection("blocks.*.down_projection", (batch, intermediate, width), formats, blocks),
        StageWork(
            "forward",
            "blocks.*.residual",
            "residual_add",
            extent(2, activation),
            activation,
            unmatched_compute=("add",),
            count=blocks,
        ),
        StageWork(
            "backward",
            "blocks.*.residual_fanin",
            "gradient_add",
            extent(2, activation_gradient),
            activation_gradient,
            unmatched_compute=("add",),
            count=blocks,
        ),
        StageWork(
            "backward",
            "blocks.*.branch_fanin",
            "gradient_add",
            extent(2, activation_gradient),
            activation_gradient,
            unmatched_compute=("add",),
            count=blocks,
        ),
        *_normalization("final_rms_norm", shape, formats),
        *_projection(
            "output_projection", (batch, width, shape.output_width), formats, bias=shape.output_bias
        ),
        *_loss_work(shape, formats),
    ]
    # Aggregate overflow is checked even when each individual stage fits uint64.
    total(tuple(stage.semantic_bytes for stage in stages))
    total(tuple(stage.matrix_operations for stage in stages))
    return tuple(stages)


def _loss_work(shape: GraphShape, formats: TrainingFormats) -> tuple[StageWork, StageWork]:
    """Logical MSE value and its backward seed are one explicit loss boundary."""
    widths = formats.storage
    output = extent(shape.batch_size, shape.output_width, widths.activation)
    target = extent(shape.batch_size, shape.output_width, widths.target)
    output_gradient = extent(shape.batch_size, shape.output_width, widths.activation_gradient)
    return (
        StageWork(
            "loss",
            "mean_squared_error",
            "mse",
            total((output, target)),
            widths.statistic,
            unmatched_compute=("subtract/square/reduce/divide",),
        ),
        StageWork(
            "backward",
            "mean_squared_error.gradient",
            "mse_gradient",
            total((output, target, widths.statistic)),
            output_gradient,
            unmatched_compute=("subtract/two_divide/multiply",),
        ),
    )
