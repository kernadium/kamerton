//! Backend-free exact data-type and persisted representation primitives.

mod bfloat16;
mod blockwise_q8;
mod blockwise_q8_codebook;
mod error;
mod finite;
mod scalar_conversion;
mod tensor_conversion;

pub use bfloat16::BFloat16;
pub use error::DataTypeError;
pub use finite::{
    validate_bfloat16_finite, validate_binary32_finite, validate_binary32_finite_bits,
    validate_binary64_finite,
};
pub(crate) use kamerton_contracts::v1::ElementDataType;

pub use tensor_conversion::{
    TensorConversionError, TensorConversionErrorMapping, TensorConversionHostRequest,
    TensorConversionResult, TensorConversionValues, convert_tensor,
};

pub use blockwise_q8::{
    BLOCKWISE_Q8_BLOCK_SIZE, BLOCKWISE_Q8_CODEBOOK_BYTE_COUNT, BlockwiseQ8CodecError,
    BlockwiseQ8MomentKind, BlockwiseQ8ValuesDecodeError, SIGNED_Q8_CODEBOOK_SHA256,
    UNSIGNED_Q8_CODEBOOK_SHA256, decode_blockwise_q8_codebook_payload,
    decode_blockwise_q8_moment_block, decode_blockwise_q8_moment_values,
    reconstruct_blockwise_q8_codebook_payload, validate_blockwise_q8_block,
};
pub use scalar_conversion::{
    BFloat16Bits, Binary32Bits, ScalarConversionDestination, ScalarConversionError,
    ScalarConversionRoute, convert_scalar, direct_round_binary64_to_bfloat16_bits,
    direct_round_binary64_to_binary32_bits,
};
