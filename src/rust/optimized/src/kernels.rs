//! Owned CPU partitions and output-axis matrix microkernels, with no runtime libraries.

mod column_sums;
mod error;
mod matrix_product;
mod matrix_view;
mod output_lanes;
mod output_partition;
mod output_tile;
mod packed_panel;
mod partition_executor;

pub use column_sums::column_sums;
pub use error::KernelError;
pub use matrix_product::{MatrixProductExecution, matrix_product};
pub(crate) use matrix_product::{
    matrix_product_into, matrix_product_packed, matrix_product_packed_into,
};
pub use matrix_view::{MatrixElement, MatrixLayout, MatrixView};
pub use output_lanes::{
    MatrixOperand, OutputLaneArithmetic, OutputLaneEvaluator, OutputLaneMechanism,
    SCALAR_OUTPUT_LANES, ScalarOutputLanes, evaluate_output_lanes,
};
pub use output_partition::{
    OutputPartition, OutputTileBuffer, OutputTilePartition, OutputTilePlan, OutputTileSplitKind,
    OutputTileValues, RowPartitionPlan, RowPartitionValues,
};
pub use packed_panel::{PackedBFloat16Panel, PackedBFloat16Slice};
pub use partition_executor::{PartitionExecutor, ScopedPartitionJob};

#[cfg(test)]
mod when_matrix_product_is_evaluated_tests;
#[cfg(test)]
mod when_output_partition_is_resolved_tests;
#[cfg(test)]
mod when_output_tile_plan_is_resolved_tests;
#[cfg(test)]
mod when_persistent_execution_is_composed_tests;
#[cfg(test)]
mod when_portable_output_lanes_are_used_tests;
#[cfg(test)]
pub(crate) mod when_portable_pool_output_lanes_are_used_tests;
