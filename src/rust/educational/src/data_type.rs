//! Frozen scalar data-type values, conversions, and finite validation.

mod layout_transform;
mod storage_identity;
mod tensor;
mod tensor_conversion;
mod tensor_element;
mod tensor_view;

pub(crate) use kamerton_contracts::v1::ElementDataType;
pub use kamerton_dtypes::{
    BFloat16, DataTypeError, validate_bfloat16_finite, validate_binary32_finite,
    validate_binary32_finite_bits, validate_binary64_finite,
};
pub use kamerton_dtypes::{
    direct_round_binary64_to_bfloat16_bits, direct_round_binary64_to_binary32_bits,
};
pub use layout_transform::NormalizedLayoutTransform;
pub(crate) use storage_identity::RetainedStorageIdentity;
pub use storage_identity::StorageIdentity;
pub use tensor::Tensor;
pub use tensor_conversion::{TensorConversionDestination, TensorConversionError, convert_tensor};
pub(crate) use tensor_conversion::{TensorConversionTraversalError, convert_tensor_values};
pub use tensor_element::TensorElement;
pub use tensor_view::{TensorView, TensorViewClass, TensorViewError};

#[cfg(test)]
mod when_tensor_conversion_is_evaluated_tests;
#[cfg(test)]
mod when_tensor_view_is_admitted_tests;
