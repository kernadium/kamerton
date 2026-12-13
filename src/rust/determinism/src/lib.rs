//! Shared backend-free Rust-family determinism value primitives.
//!
//! This leaf owns the exact Philox permutation, frozen numeric stream constants, checked PRNG-001 /
//! SCEN-001 stream membership and word-range traversal, normal sampling, full24 conversion, and
//! pure strict scalar operations used by parameter initialization. Engines retain parameter-role
//! scheduling, storage, and consumption.

mod core_math_logarithm;
mod error;
mod neuron_reset;
mod normal_address;
mod normal_conversion;
mod normal_math;
mod normal_sampler;
mod normal_word;
mod parameter_scale;
mod philox;
mod stream_constants;
mod uniform;
mod word_range;

pub use error::RandomInputError;
pub use neuron_reset::{indexed_neuron_reset_normal, neuron_reset_address};
pub use normal_address::{NormalAddress, normal_address};
pub use normal_conversion::convert_normal_word_pair;
pub use normal_math::{
    NormalMath, StrictNormalMath, StrictScalarAssessment, StrictScalarWitnessResult,
};
pub use normal_sampler::indexed_normal;
pub use parameter_scale::{inverse_square_root, multiply_positive_normal};
pub use philox::{philox4x32_10, words_at_coordinates};
pub use stream_constants::{
    CASE_GENERATION_STREAM_BASE, CASE_GENERATION_STREAM_MAXIMUM, INPUT_STREAM_BASE, INPUT_STREAMS,
    MAXIMUM_LANE, NEURON_RESET_STREAM_BASE, NEURON_RESET_STREAM_MAXIMUM, NORMAL_STREAM_BASE,
    NORMAL_STREAM_MAXIMUM, PARAMETER_UNIFORM_STREAM_BASE, PARAMETER_UNIFORM_STREAM_MAXIMUM,
    TARGET_STREAM_BASE, TARGET_STREAMS,
};
pub use uniform::uniform_fraction;
pub use word_range::{
    RandomStream, construct_stream, decode_word_offset, generate_words, philox_word_at,
};

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
