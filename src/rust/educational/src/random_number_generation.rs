//! Engine-owned address scheduling over the existing Rust-family determinism primitives.

pub use kamerton_determinism::RandomInputError;
#[cfg(test)]
pub(crate) use kamerton_determinism::StrictScalarWitnessResult;
pub use kamerton_determinism::philox4x32_10;
pub use kamerton_determinism::uniform_fraction;
pub use kamerton_determinism::{NormalAddress, normal_address};
pub use kamerton_determinism::{
    RandomStream, construct_stream, decode_word_offset, generate_words, philox_word_at,
};
pub(crate) use kamerton_determinism::{StrictNormalMath, StrictScalarAssessment};
pub use kamerton_determinism::{inverse_square_root, multiply_positive_normal};

#[cfg(test)]
mod when_random_input_errors_are_reported_tests;
#[cfg(test)]
mod when_random_streams_are_generated_tests;

#[cfg(test)]
mod when_philox_vectors_are_evaluated_tests;
#[cfg(test)]
mod when_uniform_vectors_are_evaluated_tests;
