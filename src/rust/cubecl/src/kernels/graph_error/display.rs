//! Display implementation for typed CubeCL graph-probe failures.

use core::fmt;

use super::CubeClGraphError;

impl fmt::Display for CubeClGraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRank { .. }
            | Self::HostDimensionOutOfRange { .. }
            | Self::HostElementCountOutOfRange { .. }
            | Self::ElementCountMismatch { .. }
            | Self::SharedDimensionMismatch { .. }
            | Self::MatrixResultShapeOutOfRange { .. } => format_shape_error(self, formatter),
            Self::UnsupportedDestinationDataType { .. }
            | Self::UnsupportedSourceDataType { .. }
            | Self::ZeroViewStride { .. }
            | Self::ViewExtentOverflow
            | Self::ViewOutOfBounds { .. }
            | Self::OverlappingViewElements => format_dtype_conversion_error(self, formatter),
            Self::SoftmaxBatchSizeMismatch { .. }
            | Self::ClassIndexOutOfRange { .. }
            | Self::NonPositiveSoftmaxDenominator { .. }
            | Self::StaleOrMissingSoftmaxProbability => format_softmax_error(self, formatter),
            Self::InvalidRmsEpsilon { value_bits } => write!(
                formatter,
                "CubeCL RMSNorm epsilon bits {value_bits:08x} are not finite and positive"
            ),
            Self::NonFiniteHostInput { role, index } => write!(
                formatter,
                "CubeCL {} host element {index} is nonfinite",
                role.identifier()
            ),
            Self::DispatchGridOutOfRange {
                stage,
                element_count,
            } => write!(
                formatter,
                "CubeCL {} extent {element_count} exceeds the launch grid",
                stage.identifier()
            ),
            Self::AllocationByteCountOutOfRange {
                stage,
                element_count,
            } => write!(
                formatter,
                "CubeCL {} allocation for {element_count} storage elements exceeds this host",
                stage.identifier()
            ),
            Self::NativeBinary32Unavailable
            | Self::Runtime { .. }
            | Self::ReadbackByteCountMismatch { .. } => format_runtime_error(self, formatter),
            Self::NonFiniteMaterialized { stage, index } => write!(
                formatter,
                "CubeCL {} element {index} is nonfinite",
                stage.identifier()
            ),
        }
    }
}

fn format_runtime_error(
    error: &CubeClGraphError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        CubeClGraphError::NativeBinary32Unavailable => {
            formatter.write_str("CubeCL runtime does not expose native fp32 storage")
        }
        CubeClGraphError::Runtime { operation, detail } => {
            write!(formatter, "CubeCL {operation} failed: {detail}")
        }
        CubeClGraphError::ReadbackByteCountMismatch {
            stage,
            expected,
            actual,
        } => write!(
            formatter,
            "CubeCL {} readback returned {actual} bytes; expected {expected}",
            stage.identifier()
        ),
        _other => unreachable!("runtime formatter received another error"),
    }
}

fn format_softmax_error(
    error: &CubeClGraphError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        CubeClGraphError::SoftmaxBatchSizeMismatch {
            score_batch_size,
            class_index_batch_size,
        } => write!(
            formatter,
            "CubeCL softmax has {score_batch_size} score rows but {class_index_batch_size} class indices"
        ),
        CubeClGraphError::ClassIndexOutOfRange {
            batch_index,
            class_index,
            output_width,
        } => write!(
            formatter,
            "CubeCL softmax class index {class_index} at batch {batch_index} exceeds width {output_width}"
        ),
        CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index } => write!(
            formatter,
            "CubeCL softmax denominator at batch {batch_index} is not positive"
        ),
        CubeClGraphError::StaleOrMissingSoftmaxProbability => {
            formatter.write_str("CubeCL softmax probability cache is stale or missing")
        }
        _other => unreachable!("softmax formatter received another error"),
    }
}

fn format_dtype_conversion_error(
    error: &CubeClGraphError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        CubeClGraphError::UnsupportedDestinationDataType { destination } => write!(
            formatter,
            "CubeCL dtype conversion does not support {destination} as a destination"
        ),
        CubeClGraphError::UnsupportedSourceDataType {
            source,
            destination,
        } => write!(
            formatter,
            "CubeCL dtype conversion does not support {source} to {destination}"
        ),
        CubeClGraphError::ZeroViewStride { axis } => {
            write!(formatter, "CubeCL source-view stride {axis} is zero")
        }
        CubeClGraphError::ViewExtentOverflow => {
            formatter.write_str("CubeCL source-view extent arithmetic overflowed")
        }
        CubeClGraphError::ViewOutOfBounds {
            maximum_address,
            storage_extent,
        } => write!(
            formatter,
            "CubeCL source-view address {maximum_address} exceeds storage extent {storage_extent}"
        ),
        CubeClGraphError::OverlappingViewElements => {
            formatter.write_str("CubeCL source-view elements may overlap")
        }
        _other => unreachable!("dtype-conversion formatter received another error"),
    }
}

fn format_shape_error(error: &CubeClGraphError, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        CubeClGraphError::InvalidRank {
            role,
            expected,
            actual,
        } => write!(
            formatter,
            "CubeCL {} rank is {actual}; expected {expected}",
            role.identifier()
        ),
        CubeClGraphError::HostDimensionOutOfRange { role, dimension } => write!(
            formatter,
            "CubeCL {} dimension {dimension} does not fit this host",
            role.identifier()
        ),
        CubeClGraphError::HostElementCountOutOfRange {
            role,
            element_count,
        } => write!(
            formatter,
            "CubeCL {} element count {element_count} does not fit this host",
            role.identifier()
        ),
        CubeClGraphError::ElementCountMismatch {
            role,
            expected,
            actual,
        } => write!(
            formatter,
            "CubeCL {} has {actual} elements; expected {expected}",
            role.identifier()
        ),
        CubeClGraphError::SharedDimensionMismatch { left, right } => write!(
            formatter,
            "CubeCL matrix left shared dimension {left} differs from right {right}"
        ),
        CubeClGraphError::MatrixResultShapeOutOfRange {
            output_rows,
            output_columns,
        } => write!(
            formatter,
            "CubeCL matrix result shape [{output_rows},{output_columns}] is out of range"
        ),
        _other => unreachable!("format_shape_error received a non-shape error"),
    }
}
