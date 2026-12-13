//! External consumer checks the public caller-owned prediction surface, not private workspace types.

use kamerton_optimized::engine::{
    EngineError, LogicalTensor, PreparedPredictionInput, ResidentPredictionOwner,
};

#[test]
fn should_keep_destination_allocation_and_prediction_usable_without_private_types() {
    // Given: function pointer signatures for public allocation and prediction.
    // When: resolving function types from outside the library.
    // Then: every public operand and result stays usable without private types.
    let allocate: fn(&ResidentPredictionOwner) -> Result<LogicalTensor, EngineError> =
        ResidentPredictionOwner::allocate_output;
    let predict: fn(
        &mut ResidentPredictionOwner,
        &PreparedPredictionInput,
        &mut LogicalTensor,
    ) -> Result<(), EngineError> = ResidentPredictionOwner::predict_into;
    let owning: fn(
        &mut ResidentPredictionOwner,
        &PreparedPredictionInput,
    ) -> Result<LogicalTensor, EngineError> = ResidentPredictionOwner::predict;
    // Resolving these function types from outside the library requires every public operand
    // and result to stay public, without exposing or borrowing the private workspace.
    let _public_operations = (allocate, predict, owning);
}
