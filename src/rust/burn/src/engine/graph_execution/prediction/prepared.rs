//! Burn-specific value-dependent compute preparation; status-only readback, no full-state offload.

use super::super::{
    BurnGraphForwardError, BurnParameterGenerationId, BurnParameterInitializationError,
    BurnParameterRegistry,
    cached_primitives::{PreparedMatrix, PreparedVector},
    projection::ProjectionContext,
};
use super::BurnResidentPredictionError;
use burn::tensor::{FloatDType, TensorData, Transaction};

#[derive(Debug)]
enum PreparedParameter {
    Matrix(PreparedMatrix),
    Vector(PreparedVector),
}

#[derive(Debug)]
pub(in crate::engine) struct PreparedPredictionParameters {
    pub(in crate::engine) generation: BurnParameterGenerationId,
    pub(in crate::engine) projection_context: ProjectionContext,
    entries: Vec<(String, PreparedParameter)>,
}

impl PreparedPredictionParameters {
    pub(in crate::engine) fn new(
        registry: &BurnParameterRegistry,
        dtype: FloatDType,
        context: ProjectionContext,
        flex: bool,
    ) -> Result<Self, BurnResidentPredictionError> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(registry.len())
            .map_err(|_| BurnGraphForwardError::AllocationFailed)?;
        let mut completion = Transaction::default();
        for entry in registry.entries() {
            let prepared = if let Some(master) = entry.rank_two_tensor() {
                let mut matrix = super::super::cached_primitives::matrix_round_in(
                    master.clone().without_autodiff(),
                    dtype,
                );
                if flex {
                    // Flex's BF16 cast materializes the transpose and widens exactly once.
                    // ROCm retains its selected BF16 projection operand and route unchanged.
                    matrix.projection_operand = matrix.projection_operand.cast(FloatDType::F32);
                }
                completion = completion.register(matrix.stored.clone().is_finite().all());
                completion =
                    completion.register(matrix.projection_operand.clone().is_finite().all());
                PreparedParameter::Matrix(matrix)
            } else if let Some(master) = entry.rank_one_tensor() {
                let vector = super::super::cached_primitives::parameter_round_in(
                    master.clone().without_autodiff(),
                    dtype,
                );
                completion = completion.register(vector.stored.clone().is_finite().all());
                completion = completion.register(vector.wide.clone().is_finite().all());
                PreparedParameter::Vector(vector)
            } else {
                return Err(BurnResidentPredictionError::ParameterRank {
                    name: entry.canonical_name().to_owned(),
                });
            };
            entries.push((entry.canonical_name().to_owned(), prepared));
        }
        let observations = completion.try_execute().map_err(|error| {
            BurnGraphForwardError::BoundaryTransaction {
                detail: format!("{error:?}"),
            }
        })?;
        if observations.len() != entries.len() * 2 {
            return Err(BurnResidentPredictionError::BoundaryStatusCount {
                expected: entries.len() * 2,
                observed: observations.len(),
            });
        }
        for observed in observations {
            require_finite_status(&observed)?;
        }
        Ok(Self {
            generation: registry.generation_id().clone(),
            projection_context: context,
            entries,
        })
    }

    pub(in crate::engine) fn matrix(
        &self,
        name: &str,
    ) -> Result<PreparedMatrix, BurnGraphForwardError> {
        let prepared = self
            .entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value);
        match prepared {
            Some(PreparedParameter::Matrix(matrix)) => Ok(matrix.clone()),
            _ => Err(BurnGraphForwardError::RetainedStateMismatch),
        }
    }

    pub(in crate::engine) fn vector(
        &self,
        name: &str,
    ) -> Result<PreparedVector, BurnGraphForwardError> {
        let prepared = self
            .entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value);
        match prepared {
            Some(PreparedParameter::Vector(vector)) => Ok(vector.clone()),
            _ => Err(BurnGraphForwardError::RetainedStateMismatch),
        }
    }
}

fn require_finite_status(status: &TensorData) -> Result<(), BurnResidentPredictionError> {
    let finite = super::super::boolean_status::read_boolean_status(status).ok_or_else(|| {
        BurnGraphForwardError::BoundaryTransaction {
            detail: "preparation status requires one canonically encoded Boolean".into(),
        }
    })?;
    if !finite {
        return Err(BurnResidentPredictionError::Preparation(
            BurnParameterInitializationError::NonFiniteValue,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod when_preparation_status_is_decoded_tests {
    use super::*;
    use burn::tensor::{BoolStore, DType};

    #[rstest::rstest]
    #[case::native(TensorData::new(vec![true], [1]))]
    #[case::unsigned8(TensorData::from_bytes_vec(vec![1], [1], DType::Bool(BoolStore::U8)))]
    #[case::unsigned32(TensorData::from_bytes_vec(1_u32.to_ne_bytes().to_vec(), [1], DType::Bool(BoolStore::U32)))]
    fn should_accept_finite_status_when_the_backend_boolean_store_differs(
        #[case] status: TensorData,
    ) {
        // Given: an actual supported backend's canonically true scalar Boolean representation.
        // When: the production preparation boundary consumes the finite flag.
        let observed = require_finite_status(&status);
        // Then: native, unsigned8 and unsigned32 stores preserve the same successful completion.
        assert!(observed.is_ok());
    }

    #[rstest::rstest]
    #[case::native(TensorData::new(vec![false], [1]))]
    #[case::unsigned8(TensorData::from_bytes_vec(vec![0], [1], DType::Bool(BoolStore::U8)))]
    #[case::unsigned32(TensorData::from_bytes_vec(0_u32.to_ne_bytes().to_vec(), [1], DType::Bool(BoolStore::U32)))]
    fn should_refuse_nonfinite_status_when_the_backend_boolean_is_false(
        #[case] status: TensorData,
    ) {
        // Given: an authenticated false finite flag in each supported backend store.
        // When: the production preparation boundary consumes the flag.
        let observed = require_finite_status(&status);
        // Then: false remains a nonfinite preparation failure, never successful preparation.
        assert!(matches!(
            observed,
            Err(BurnResidentPredictionError::Preparation(
                BurnParameterInitializationError::NonFiniteValue
            ))
        ));
    }

    #[rstest::rstest]
    #[case::wrong_dtype(TensorData::new(vec![1_u8], [1]))]
    #[case::wrong_shape(TensorData::new(vec![true], [1, 1]))]
    #[case::native_encoding(TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::Native)))]
    #[case::unsigned8_encoding(TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::U8)))]
    #[case::unsigned32_encoding(TensorData::from_bytes_vec(2_u32.to_ne_bytes().to_vec(), [1], DType::Bool(BoolStore::U32)))]
    fn should_refuse_malformed_status_when_the_completion_flag_is_not_authenticated(
        #[case] status: TensorData,
    ) {
        // Given: independently malformed dtype, shape or Boolean encoding at the status boundary.
        // When: the production preparation boundary authenticates the finite flag.
        let observed = require_finite_status(&status);
        // Then: a malformed receipt cannot be accepted or misreported as observed nonfinite math.
        assert!(matches!(
            observed,
            Err(BurnResidentPredictionError::Graph(
                BurnGraphForwardError::BoundaryTransaction { .. }
            ))
        ));
    }
}
