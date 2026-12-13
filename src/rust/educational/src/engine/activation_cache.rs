//! Engine-owned authenticated GRAPH-001 activation-cache lifecycle.

pub(super) mod cache_artifact;
pub(super) mod cache_authority;
pub(super) mod cache_error;
pub(super) mod cache_records;
pub(super) mod cache_restore;
pub(super) mod cache_tensor;
#[cfg(test)]
pub(super) mod when_activation_cache_is_restored_tests;

pub use cache_error::ActivationCacheError;

use kamerton_contracts::v1::TensorShape;

use crate::data_type::{
    ElementDataType, NormalizedLayoutTransform, RetainedStorageIdentity, TensorView,
};
use crate::kernels::{ActivationCachePort, KernelStorage, OperatorError};

use super::ParameterRegistry;

/// One engine-owned cache bound to a parameter generation and input batch.
///
/// Forward wrappers append ordered records and matching backward wrappers consume each once.
/// Consumption closes recording. Retained bindings are opaque with no public mutation surface.
#[derive(Debug)]
pub struct ActivationCache {
    parameter_generation_id: String,
    batch_identity: String,
    phase: CachePhase,
    entries: Vec<CacheEntry>,
}

impl ActivationCache {
    /// Creates an empty cache bound to one exact parameter registry and validated batch identity.
    ///
    /// # Errors
    ///
    /// Returns [`ActivationCacheError::InvalidBatchIdentity`] when `batch_identity` does not
    /// match the bounded ASCII identifier grammar.
    pub fn new(
        parameter_registry: &ParameterRegistry,
        batch_identity: &str,
    ) -> Result<Self, ActivationCacheError> {
        Self::from_generation_id(parameter_registry.generation_id(), batch_identity)
    }

    /// Returns the exact bound parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the exact bound input-batch identity.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    fn from_generation_id(
        parameter_generation_id: &str,
        batch_identity: &str,
    ) -> Result<Self, ActivationCacheError> {
        if !is_valid_identifier(batch_identity) {
            return Err(ActivationCacheError::InvalidBatchIdentity);
        }
        Ok(Self {
            parameter_generation_id: parameter_generation_id.to_owned(),
            batch_identity: batch_identity.to_owned(),
            phase: CachePhase::Recording,
            entries: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(batch_identity: &str) -> Result<Self, ActivationCacheError> {
        let parameter_registry = ParameterRegistry::new(Vec::new());
        Self::new(&parameter_registry, batch_identity)
    }

    fn record(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        payload: CachePayload,
    ) -> Result<(), OperatorError> {
        if self.parameter_generation_id != parameter_generation_id
            || self.batch_identity != batch_identity
            || !is_valid_identifier(batch_identity)
            || self.phase != CachePhase::Recording
            || !is_valid_identifier(invocation_identity)
            || self
                .entries
                .iter()
                .any(|entry| entry.invocation_identity == invocation_identity)
        {
            return Err(OperatorError::StaleOrMissingCache);
        }
        self.entries
            .try_reserve(1)
            .map_err(|_| OperatorError::ExtentOverflow)?;
        self.entries.push(CacheEntry {
            invocation_identity: invocation_identity.to_owned(),
            payload,
            consumed: false,
        });
        Ok(())
    }

    fn consume(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        payload: &CachePayload,
    ) -> Result<(), OperatorError> {
        if self.parameter_generation_id != parameter_generation_id
            || self.batch_identity != batch_identity
            || !is_valid_identifier(batch_identity)
            || !is_valid_identifier(invocation_identity)
        {
            return Err(OperatorError::StaleOrMissingCache);
        }
        let Some(entry_index) = self
            .entries
            .iter()
            .position(|entry| entry.invocation_identity == invocation_identity)
        else {
            return Err(OperatorError::StaleOrMissingCache);
        };
        let Some(entry) = self.entries.get(entry_index) else {
            return Err(OperatorError::StaleOrMissingCache);
        };
        if entry.consumed || entry.payload != *payload {
            return Err(OperatorError::StaleOrMissingCache);
        }
        let Some(entry) = self.entries.get_mut(entry_index) else {
            return Err(OperatorError::StaleOrMissingCache);
        };
        entry.consumed = true;
        self.phase = CachePhase::Backward;
        Ok(())
    }
}

impl crate::kernels::activation_cache::activation_cache_port::sealed::Sealed for ActivationCache {
    fn record_dense<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        input: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::Dense {
                input: TensorBinding::new(input),
            },
        )
    }

    fn consume_dense<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        input: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::Dense {
                input: TensorBinding::new(input),
            },
        )
    }

    fn record_mean_squared_error<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        prediction: &TensorView<'_, Element>,
        target: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::MeanSquaredError {
                prediction: TensorBinding::new(prediction),
                target: TensorBinding::new(target),
            },
        )
    }

    fn consume_mean_squared_error<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        prediction: &TensorView<'_, Element>,
        target: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::MeanSquaredError {
                prediction: TensorBinding::new(prediction),
                target: TensorBinding::new(target),
            },
        )
    }

    fn record_softmax_cross_entropy(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        softmax_probability: &TensorView<'_, f32>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::SoftmaxCrossEntropy(TensorBinding::new(softmax_probability)),
        )
    }

    fn consume_softmax_cross_entropy(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        softmax_probability: &TensorView<'_, f32>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::SoftmaxCrossEntropy(TensorBinding::new(softmax_probability)),
        )
    }

    fn record_rms_norm<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        residual_stream: &TensorView<'_, Element>,
        normalization_scale: &TensorView<'_, Element>,
        inverse_root_mean_square: &TensorView<'_, f32>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::RmsNorm {
                residual_stream: TensorBinding::new(residual_stream),
                normalization_scale: TensorBinding::new(normalization_scale),
                inverse_root_mean_square: TensorBinding::new(inverse_root_mean_square),
            },
        )
    }

    fn consume_rms_norm<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        residual_stream: &TensorView<'_, Element>,
        normalization_scale: &TensorView<'_, Element>,
        inverse_root_mean_square: &TensorView<'_, f32>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::RmsNorm {
                residual_stream: TensorBinding::new(residual_stream),
                normalization_scale: TensorBinding::new(normalization_scale),
                inverse_root_mean_square: TensorBinding::new(inverse_root_mean_square),
            },
        )
    }

    fn record_silu<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        gate_projection: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::Silu {
                gate_projection: TensorBinding::new(gate_projection),
            },
        )
    }

    fn consume_silu<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        gate_projection: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::Silu {
                gate_projection: TensorBinding::new(gate_projection),
            },
        )
    }

    fn record_swiglu<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        up_projection: &TensorView<'_, Element>,
        gate_projection: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.record(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            CachePayload::SwiGlu {
                up_projection: TensorBinding::new(up_projection),
                gate_projection: TensorBinding::new(gate_projection),
            },
        )
    }

    fn consume_swiglu<Element: KernelStorage>(
        &mut self,
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identity: &str,
        up_projection: &TensorView<'_, Element>,
        gate_projection: &TensorView<'_, Element>,
    ) -> Result<(), OperatorError> {
        self.consume(
            parameter_generation_id,
            batch_identity,
            invocation_identity,
            &CachePayload::SwiGlu {
                up_projection: TensorBinding::new(up_projection),
                gate_projection: TensorBinding::new(gate_projection),
            },
        )
    }
}

impl ActivationCachePort for ActivationCache {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CachePhase {
    Recording,
    Backward,
}

#[derive(Debug)]
struct CacheEntry {
    invocation_identity: String,
    payload: CachePayload,
    consumed: bool,
}

#[derive(Debug, Eq, PartialEq)]
enum CachePayload {
    Dense {
        input: TensorBinding,
    },
    MeanSquaredError {
        prediction: TensorBinding,
        target: TensorBinding,
    },
    SoftmaxCrossEntropy(TensorBinding),
    RmsNorm {
        residual_stream: TensorBinding,
        normalization_scale: TensorBinding,
        inverse_root_mean_square: TensorBinding,
    },
    Silu {
        gate_projection: TensorBinding,
    },
    SwiGlu {
        up_projection: TensorBinding,
        gate_projection: TensorBinding,
    },
}

#[derive(Debug, Eq, PartialEq)]
struct TensorBinding {
    shape: TensorShape,
    strides_elements: Box<[u64]>,
    storage_offset_elements: u64,
    storage_extent_elements: u64,
    storage_identity: RetainedStorageIdentity,
    axis_order: Box<[u8]>,
    transform: NormalizedLayoutTransform,
    element_data_type: ElementDataType,
}

impl TensorBinding {
    fn new<Element: KernelStorage>(view: &TensorView<'_, Element>) -> Self {
        Self {
            shape: view.shape().clone(),
            strides_elements: view.strides_elements().into(),
            storage_offset_elements: view.storage_offset_elements(),
            storage_extent_elements: view.storage_extent_elements(),
            storage_identity: view.retained_storage_identity(),
            axis_order: view.axis_order().into(),
            transform: view.transform().clone(),
            element_data_type: view.element_data_type(),
        }
    }
}

fn is_valid_identifier(value: &str) -> bool {
    kamerton_contracts::v1::is_valid_execution_identifier(value)
}
