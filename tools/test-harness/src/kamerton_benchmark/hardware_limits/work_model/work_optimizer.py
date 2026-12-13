"""Whole-step master/moment/cohort/compute-store inventory; no copied update arithmetic."""

from .model_types import GraphShape, StageWork, TrainingFormats, extent, total

# contract: OPT-STATE-001 eligible matrices, block size, and two 256-entry codebooks.
_Q8_MATRIX_THRESHOLD = 4096
_Q8_BLOCK_SIZE = 256
_Q8_CODEBOOK_ENTRIES = 2 * 256


def optimizer_work(shape: GraphShape, formats: TrainingFormats) -> tuple[StageWork, ...]:
    widths = formats.storage
    parameters, cohorts = shape.parameter_count, shape.cohort_count
    master = extent(parameters, widths.master)
    gradient = extent(parameters, widths.parameter_gradient)
    products = extent(2, cohorts, widths.statistic)
    # Semantic indexed cohort lookups, NOT a claim that DRAM reloads shared entries.
    selected_products = extent(2, parameters, widths.statistic)
    activity = extent(cohorts, widths.cohort_activity)
    state_bytes = extent(2, parameters, widths.moment)
    stages = [
        StageWork(
            "optimizer",
            "root_update_count",
            "uint64_step_count",
            8,
            8,
            unmatched_compute=("checked_uint64_increment",),
        ),
        StageWork(
            "optimizer",
            "cohort_products",
            "cohort_products",
            total((products, activity)),
            products,
            unmatched_compute=("two_product_updates/freeze_mask",),
        ),
        StageWork(
            "optimizer",
            formats.optimizer,
            formats.optimizer,
            total(
                (
                    master,
                    gradient,
                    state_bytes,
                    selected_products,
                    extent(parameters, widths.cohort_activity),
                )
            ),
            total((master, state_bytes)),
            unmatched_compute=("adamw_moments/bias_correction/sqrt/divide/decay",),
        ),
        *_q8_boundaries(shape, formats),
    ]
    if formats.refresh_compute_parameters:
        stages.append(
            StageWork(
                "optimizer",
                "compute_parameter_refresh",
                "compute_parameter_refresh",
                master,
                extent(parameters, widths.compute_parameter),
                unmatched_compute=("declared_compute_conversion/copy",),
            )
        )
    total(tuple(stage.semantic_bytes for stage in stages))
    return tuple(stages)


def _q8_boundaries(shape: GraphShape, formats: TrainingFormats) -> tuple[StageWork, ...]:
    """OPT-STATE-001: only matrices >=4096 elements, two codebooks, per-tensor blocks."""
    if formats.optimizer != "hybrid_blockwise_adamw8bit":
        return ()
    matrices = (
        (extent(shape.input_width, shape.model_width), 1),
        (extent(shape.model_width, shape.intermediate_width), extent(3, shape.block_count)),
        (extent(shape.output_width, shape.model_width), 1),
    )
    eligible = tuple((count, repeat) for count, repeat in matrices if count >= _Q8_MATRIX_THRESHOLD)
    if not eligible:
        return ()
    widths = formats.storage
    elements = total(tuple(extent(count, repeat) for count, repeat in eligible))
    blocks = total(
        tuple(
            extent((count + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE, repeat)
            for count, repeat in eligible
        )
    )
    scales = extent(2, blocks, widths.statistic)
    codes = extent(2, elements, widths.q8_code)
    codebooks = extent(_Q8_CODEBOOK_ENTRIES, widths.statistic)
    decoded = extent(2, elements, widths.moment)
    return (
        StageWork(
            "optimizer",
            "q8_decode",
            "q8_decode",
            total((codes, scales, codebooks)),
            decoded,
            unmatched_compute=("q8_codebook_lookup/scale",),
        ),
        StageWork(
            "optimizer",
            "q8_encode",
            "q8_encode",
            total((decoded, codebooks)),
            total((codes, scales)),
            unmatched_compute=("q8_block_absmax/reduce/scale/nearest_code/encode",),
        ),
    )
