//! Generation-owned stored and widened operands over the ordinary parameter registry.

use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::super::{
    CubeClGraphForwardError, CubeClParameterRegistry, CubeClParameterRegistryEntry,
};
use crate::CubeClGraphStage;
use crate::graph_support::PassStatus;
use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;
use std::{
    collections::BTreeMap,
    ops::Deref,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(test)]
thread_local! {
    static PREPARATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::engine) fn preparation_count() -> u64 {
    PREPARATIONS.with(std::cell::Cell::get)
}

pub(in crate::engine) struct Operand {
    pub(in crate::engine) stored: ResidentTensor,
    pub(in crate::engine) wide: TensorHandle,
}

impl Clone for Operand {
    fn clone(&self) -> Self {
        Self {
            stored: ResidentTensor::new(
                self.stored.shape().clone(),
                self.stored.tensor().clone(),
                self.stored.storage_data_type(),
            ),
            wide: self.wide.clone(),
        }
    }
}

impl Operand {
    pub(super) fn prepare(
        client: &Client,
        status: &PassStatus,
        entry: &CubeClParameterRegistryEntry,
        storage: GraphStorageDataType,
        stage: CubeClGraphStage,
    ) -> Result<Self, CubeClGraphForwardError> {
        let dimensions = entry.tensor().shape();
        let stored =
            storage.round_binary32_in_pass(client, status, entry.tensor(), dimensions, stage)?;
        let wide = storage.widen_to_binary32(client, &stored, dimensions, stage)?;
        #[cfg(test)]
        PREPARATIONS.with(|count| count.set(count.get() + 1));
        Ok(Self {
            stored: ResidentTensor::new(entry.shape().clone(), stored, storage),
            wide,
        })
    }
}

pub(in crate::engine) struct PreparedParameters {
    operands: BTreeMap<String, Operand>,
    projections: AtomicU64,
}

impl PreparedParameters {
    /// Rounds every parameter into its compute storage once, at load; the stores' finite checks
    /// are read together when preparation ends.
    pub(in crate::engine) fn prepare(
        client: &Client,
        registry: &CubeClParameterRegistry,
        storage: GraphStorageDataType,
    ) -> Result<Self, CubeClGraphForwardError> {
        let status = PassStatus::default();
        let operands = Self::prepare_operands(client, &status, registry, storage);
        // A failed check is reported before any later refusal, as it happened first.
        status.finish(client)?;
        Ok(Self {
            operands: operands?,
            projections: AtomicU64::new(0),
        })
    }

    fn prepare_operands(
        client: &Client,
        status: &PassStatus,
        registry: &CubeClParameterRegistry,
        storage: GraphStorageDataType,
    ) -> Result<BTreeMap<String, Operand>, CubeClGraphForwardError> {
        let mut operands = BTreeMap::new();
        for entry in registry.entries() {
            super::operations::parameter(registry, entry.canonical_name(), entry.shape())?;
            let operand = Operand::prepare(
                client,
                status,
                entry,
                storage,
                parameter_stage(entry.canonical_name()),
            )?;
            operands.insert(entry.canonical_name().to_owned(), operand);
        }
        Ok(operands)
    }

    #[cfg(test)]
    pub(in crate::engine) fn remove_operand(&mut self, name: &str) {
        self.operands.remove(name);
    }

    pub(in crate::engine) fn len(&self) -> usize {
        self.operands.len()
    }

    pub(in crate::engine) fn completed_projections(&self) -> u64 {
        self.projections.load(Ordering::Relaxed)
    }
}

/// A numerical call either prepares ordinary operands or borrows its generation's closed cache.
pub(in crate::engine) struct Parameters<'registry> {
    registry: &'registry CubeClParameterRegistry,
    prepared: Option<&'registry PreparedParameters>,
}

impl<'registry> Parameters<'registry> {
    pub(super) const fn ordinary(registry: &'registry CubeClParameterRegistry) -> Self {
        Self {
            registry,
            prepared: None,
        }
    }

    pub(in crate::engine) const fn prepared(
        registry: &'registry CubeClParameterRegistry,
        prepared: &'registry PreparedParameters,
    ) -> Self {
        Self {
            registry,
            prepared: Some(prepared),
        }
    }

    pub(super) fn operand(
        &self,
        client: &Client,
        status: &PassStatus,
        name: &str,
        shape: &TensorShape,
        storage: GraphStorageDataType,
        stage: CubeClGraphStage,
    ) -> Result<Operand, CubeClGraphForwardError> {
        let entry = super::operations::parameter(self.registry, name, shape)?;
        match self.prepared {
            Some(prepared) => prepared
                .operands
                .get(name)
                .filter(|operand| {
                    operand.stored.shape() == shape && operand.stored.storage_data_type() == storage
                })
                .cloned()
                .ok_or(CubeClGraphForwardError::RetainedStateMismatch),
            None => Operand::prepare(client, status, entry, storage, stage),
        }
    }

    pub(super) fn projection_completed(&self) -> Result<(), CubeClGraphForwardError> {
        if let Some(prepared) = self.prepared {
            prepared
                .projections
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                    value.checked_add(1)
                })
                .map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)?;
        }
        Ok(())
    }
}

impl Deref for Parameters<'_> {
    type Target = CubeClParameterRegistry;
    fn deref(&self) -> &Self::Target {
        self.registry
    }
}

fn parameter_stage(name: &str) -> CubeClGraphStage {
    if name.ends_with("normalization_scale") {
        CubeClGraphStage::RmsNormalized
    } else if name.ends_with("up_projection.weight") {
        CubeClGraphStage::UpProjection
    } else if name.ends_with("gate_projection.weight") {
        CubeClGraphStage::GateProjection
    } else if name.ends_with("down_projection.weight") {
        CubeClGraphStage::DownProjection
    } else if name == "output_projection.bias" {
        CubeClGraphStage::Prediction
    } else if name == "output_projection.weight" {
        CubeClGraphStage::OutputProjection
    } else {
        CubeClGraphStage::InputProjection
    }
}
