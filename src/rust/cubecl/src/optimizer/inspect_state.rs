//! Immutable descriptor/state inspection reuses load validation but grants no ledger/load authority.
use super::load_artifact::authenticate_descriptor_bytes;
use super::load_layout::{StateRecordLayout, StateRecordRole, entry_for_role, physical_layout};
use super::load_validation::decode_state_records;
use super::{OptimizerMomentKind, OptimizerStateLoadError};
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_tensorpack::TensorRecord;

pub(crate) enum InspectedMoment<'a> {
    Binary32(&'a TensorRecord),
    BlockwiseQ8 {
        kind: kamerton_dtypes::BlockwiseQ8MomentKind,
        codes: &'a [u8],
        scales: &'a TensorRecord,
    },
}

pub(crate) struct InspectedOptimizerState {
    layout: Vec<StateRecordLayout>,
    records: Vec<TensorRecord>,
    variant: OptimizerVariant,
}

pub(crate) fn inspect_state(
    configuration: &AdmittedConfiguration,
    descriptor: (&[u8], u64, &str),
    bytes: &[u8],
    generation: &str,
    snapshot_authority: bool,
) -> Result<InspectedOptimizerState, OptimizerStateLoadError> {
    let artifact = authenticate_descriptor_bytes(configuration, descriptor)?;
    if artifact.configuration_sha256() != configuration.configuration_sha256() {
        return Err(OptimizerStateLoadError::CompatibilityMismatch(
            "configuration_sha256",
        ));
    }
    artifact.require_generation(generation)?;
    let layout = physical_layout(
        configuration.model_configuration(),
        artifact.optimizer_variant(),
    )?;
    let records = decode_state_records(bytes, &artifact.state(), &layout)?;
    let captured = InspectedOptimizerState {
        layout,
        records,
        variant: artifact.optimizer_variant(),
    };
    if !snapshot_authority && captured.update_count()? != 0 {
        return Err(OptimizerStateLoadError::ParameterGenerationMismatch);
    }
    Ok(captured)
}

impl InspectedOptimizerState {
    pub(crate) const fn variant(&self) -> OptimizerVariant {
        self.variant
    }

    pub(crate) fn update_count(&self) -> Result<u64, OptimizerStateLoadError> {
        let bytes = self
            .record(StateRecordRole::UpdateCount)?
            .payload()
            .try_into()
            .map_err(|_| OptimizerStateLoadError::StateInventoryMismatch)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn products(
        &self,
        kind: OptimizerMomentKind,
    ) -> Result<&TensorRecord, OptimizerStateLoadError> {
        self.record(match kind {
            OptimizerMomentKind::First => StateRecordRole::FirstBetaProduct,
            OptimizerMomentKind::Second => StateRecordRole::SecondBetaProduct,
        })
    }

    pub(crate) fn moment(
        &self,
        index: u64,
        kind: OptimizerMomentKind,
    ) -> Result<InspectedMoment<'_>, OptimizerStateLoadError> {
        let (binary32, codes, scales, q8kind) = match kind {
            OptimizerMomentKind::First => (
                StateRecordRole::Binary32First(index),
                StateRecordRole::Q8FirstCode(index),
                StateRecordRole::Q8FirstScale(index),
                kamerton_dtypes::BlockwiseQ8MomentKind::First,
            ),
            OptimizerMomentKind::Second => (
                StateRecordRole::Binary32Second(index),
                StateRecordRole::Q8SecondCode(index),
                StateRecordRole::Q8SecondScale(index),
                kamerton_dtypes::BlockwiseQ8MomentKind::Second,
            ),
        };
        if self.layout.iter().any(|entry| entry.role() == binary32) {
            Ok(InspectedMoment::Binary32(self.record(binary32)?))
        } else {
            Ok(InspectedMoment::BlockwiseQ8 {
                kind: q8kind,
                codes: self.record(codes)?.payload(),
                scales: self.record(scales)?,
            })
        }
    }

    fn record(&self, role: StateRecordRole) -> Result<&TensorRecord, OptimizerStateLoadError> {
        let name = entry_for_role(&self.layout, role)?
            .descriptor()
            .canonical_name();
        self.records
            .binary_search_by(|record| record.name().as_str().cmp(name))
            .ok()
            .and_then(|index| self.records.get(index))
            .ok_or(OptimizerStateLoadError::StateInventoryMismatch)
    }
}
