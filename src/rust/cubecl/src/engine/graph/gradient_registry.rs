//! Complete synchronized rust_cubecl parameter gradients in canonical parameter order.

use std::collections::BTreeMap;

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::CubeClGraphStage;

use super::forward_state::{PublishedTensor, ResidentTensor};
use super::registry::{HostParameter, upload_values};
use super::{
    CubeClGraphBackwardError, CubeClParameterGenerationId, CubeClParameterInitializationError,
    CubeClParameterRegistry,
};

/// One immutable parameter gradient and its exact canonical parameter name.
pub struct CubeClGradientRegistryEntry<Values = Box<[f32]>> {
    canonical_name: String,
    gradient: PublishedTensor<Values>,
}

impl<Values> CubeClGradientRegistryEntry<Values> {
    /// Returns the exact canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the immutable canonical gradient shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.gradient.shape()
    }

    pub(crate) const fn tensor(&self) -> &TensorHandle {
        self.gradient.tensor()
    }
}

impl CubeClGradientRegistryEntry {
    /// Returns the synchronized finite gradient values in canonical row-major order.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        self.gradient.values()
    }
}

/// One complete gradient generation bound to its exact source parameter generation.
pub struct CubeClGradientRegistry<Values = Box<[f32]>> {
    entries: Box<[CubeClGradientRegistryEntry<Values>]>,
    source_parameter_generation_id: CubeClParameterGenerationId,
}

pub(super) struct PendingGradient {
    pub(super) resident: ResidentTensor,
    pub(super) stage: CubeClGraphStage,
}

impl PendingGradient {
    pub(super) const fn new(resident: ResidentTensor, stage: CubeClGraphStage) -> Self {
        Self { resident, stage }
    }
}

impl<Values> CubeClGradientRegistry<Values> {
    pub(super) fn from_named(
        client: &Client,
        parameters: &CubeClParameterRegistry,
        mut gradients: BTreeMap<String, PendingGradient>,
        publish: impl Fn(
            &Client,
            &ResidentTensor,
            CubeClGraphStage,
        ) -> Result<Values, CubeClGraphBackwardError>,
    ) -> Result<Self, CubeClGraphBackwardError> {
        if gradients.len() != parameters.len() {
            return Err(CubeClGraphBackwardError::GradientInventoryMismatch);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(parameters.len())
            .map_err(|_| CubeClGraphBackwardError::AllocationFailed)?;
        for parameter in parameters.entries() {
            let Some(pending) = gradients.remove(parameter.canonical_name()) else {
                return Err(CubeClGraphBackwardError::GradientInventoryMismatch);
            };
            if pending.resident.shape() != parameter.shape() {
                return Err(CubeClGraphBackwardError::GradientInventoryMismatch);
            }
            if !pending.resident.is_consistent() {
                return Err(CubeClGraphBackwardError::GradientInventoryMismatch);
            }
            let values = publish(client, &pending.resident, pending.stage)?;
            let gradient = PublishedTensor::retained(pending.resident, values);
            entries.push(CubeClGradientRegistryEntry {
                canonical_name: copy_name(parameter.canonical_name())?,
                gradient,
            });
        }
        if !gradients.is_empty() {
            return Err(CubeClGraphBackwardError::GradientInventoryMismatch);
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            source_parameter_generation_id: parameters.generation_id().clone(),
        })
    }
}

impl CubeClGradientRegistry {
    /// Uploads one authenticated host gradient generation bound to `parameters`' generation.
    ///
    /// The caller has authenticated that these gradients were produced from exactly that
    /// generation; every name and shape must equal the registry's in canonical order.
    pub(super) fn from_host(
        client: &Client,
        parameters: &CubeClParameterRegistry,
        gradients: Vec<HostParameter>,
    ) -> Result<Self, CubeClParameterInitializationError> {
        if gradients.len() != parameters.len() {
            return Err(CubeClParameterInitializationError::PlanMismatch);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(parameters.len())
            .map_err(|_| CubeClParameterInitializationError::AllocationFailed)?;
        for (parameter, gradient) in parameters.entries().iter().zip(gradients) {
            let (descriptor, values) = gradient.into_parts();
            if descriptor.canonical_name() != parameter.canonical_name()
                || descriptor.shape() != parameter.shape()
            {
                return Err(CubeClParameterInitializationError::PlanMismatch);
            }
            let tensor = upload_values(client, descriptor.shape(), &values)?;
            let resident = ResidentTensor::binary32(descriptor.shape().clone(), tensor);
            entries.push(CubeClGradientRegistryEntry {
                canonical_name: descriptor.canonical_name().to_owned(),
                gradient: PublishedTensor::new(resident, Vec::from(values)),
            });
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            source_parameter_generation_id: parameters.generation_id().clone(),
        })
    }
}

impl<Values> CubeClGradientRegistry<Values> {
    /// Returns all gradients in canonical parameter order.
    #[must_use]
    pub fn entries(&self) -> &[CubeClGradientRegistryEntry<Values>] {
        &self.entries
    }

    /// Returns the complete gradient count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether this complete registry has no gradients.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns one gradient by exact canonical parameter name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&CubeClGradientRegistryEntry<Values>> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name == canonical_name)
    }

    /// Returns the exact source parameter-generation identity.
    #[must_use]
    pub fn source_parameter_generation_id(&self) -> &str {
        self.source_parameter_generation_id.as_str()
    }
}

fn copy_name(value: &str) -> Result<String, CubeClGraphBackwardError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_| CubeClGraphBackwardError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
