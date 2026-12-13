//! Shared fixtures for optimizer-state persistence behavior tests.

use std::cell::Cell;
use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use crate::configuration::{
    ConfigurationError, OptimizerConfiguration, OptimizerVariant, ParameterShapePlan,
};

use super::cohort_layout::CohortLayout;
use super::state_artifact::{decode_descriptor, encode_descriptor};
use super::{
    NeuronResetGenerationLedger, OptimizerMomentStorage, OptimizerParameterDescriptor,
    OptimizerParameterMomentState, OptimizerParameterSource, OptimizerState,
    OptimizerStateAndLedger, OptimizerStateArtifact, OptimizerStateArtifactPayloads,
    OptimizerStateBindings, ParameterSourceError, PayloadIdentity, UpdateCohortAgeState,
    create_state,
};

pub(super) const GENERATION_ZERO: &str =
    "1111111111111111111111111111111111111111111111111111111111111111";
pub(super) const GENERATION_ONE: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
pub(super) const INITIALIZATION_SHA256: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

pub(super) struct StableParameterSource {
    descriptors: Vec<OptimizerParameterDescriptor>,
    generation_id: String,
    generation_is_unstable: Cell<bool>,
    generation_observations: Cell<u64>,
}

impl StableParameterSource {
    pub(super) fn new(plan: &ParameterShapePlan) -> Result<Self, Box<dyn Error>> {
        let mut descriptors = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(index)?;
            descriptors.push(OptimizerParameterDescriptor::new(
                descriptor.canonical_name().to_owned(),
                descriptor.shape().clone(),
            ));
        }
        Ok(Self {
            descriptors,
            generation_id: GENERATION_ZERO.to_owned(),
            generation_is_unstable: Cell::new(false),
            generation_observations: Cell::new(0),
        })
    }

    pub(super) fn set_generation_id(&mut self, value: impl Into<String>) {
        self.generation_id = value.into();
    }

    pub(super) fn descriptors_mut(&mut self) -> &mut Vec<OptimizerParameterDescriptor> {
        &mut self.descriptors
    }

    pub(super) fn set_generation_unstable(&self, value: bool) {
        self.generation_is_unstable.set(value);
        self.generation_observations.set(0);
    }
}

impl OptimizerParameterSource for StableParameterSource {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        u64::try_from(self.descriptors.len()).map_err(|_| ParameterSourceError::Unavailable)
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        let observation = self.generation_observations.get();
        self.generation_observations.set(observation + 1);
        if self.generation_is_unstable.get() && observation != 0 {
            Ok(GENERATION_ONE.to_owned())
        } else {
            Ok(self.generation_id.clone())
        }
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        let index = usize::try_from(index).map_err(|_| ParameterSourceError::Unavailable)?;
        self.descriptors
            .get(index)
            .cloned()
            .ok_or(ParameterSourceError::Unavailable)
    }

    fn copy_parameter_block(
        &self,
        _parameter_index: u64,
        _element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError> {
        destination.fill(0.0);
        Ok(())
    }
}

pub(super) fn optimizer_configuration(
    variant: OptimizerVariant,
) -> Result<OptimizerConfiguration, ConfigurationError> {
    OptimizerConfiguration::new(variant, 0.001, 0.9, 0.95, 1.0e-8, 0.1)
}

pub(super) fn bindings<'authority>(
    plan: &'authority ParameterShapePlan,
    configuration: &'authority OptimizerConfiguration,
    source: &'authority StableParameterSource,
) -> Result<OptimizerStateBindings<'authority>, Box<dyn Error>> {
    Ok(OptimizerStateBindings::new(
        plan,
        &admitted_configuration(plan, *configuration)?,
        source,
    )?)
}

pub(super) fn fresh_state(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    source: &StableParameterSource,
) -> Result<OptimizerState, Box<dyn Error>> {
    Ok(create_state(configuration, plan, source)?)
}

pub(super) fn candidate(
    plan: &ParameterShapePlan,
    state: OptimizerState,
) -> Result<OptimizerStateAndLedger, Box<dyn Error>> {
    Ok(OptimizerStateAndLedger::new(
        state,
        NeuronResetGenerationLedger::root(&initialization_record(plan)?.sha256()?)?,
    ))
}

pub(super) fn descriptor(
    payloads: &OptimizerStateArtifactPayloads,
) -> Result<OptimizerStateArtifact, Box<dyn Error>> {
    Ok(decode_descriptor(
        payloads.descriptor_bytes(),
        u64::try_from(payloads.descriptor_bytes().len())?,
        &kamerton_cryptography::sha256_hex(payloads.descriptor_bytes()),
    )?)
}

pub(super) fn payloads_with_descriptor(
    payloads: &OptimizerStateArtifactPayloads,
    artifact: &OptimizerStateArtifact,
) -> Result<OptimizerStateArtifactPayloads, Box<dyn Error>> {
    Ok(OptimizerStateArtifactPayloads::capture(
        &encode_descriptor(artifact)?,
        payloads.state_tensorpack_bytes(),
        payloads.neuron_reset_generation_ledger_bytes(),
    )?)
}

pub(super) fn payloads_with_state(
    payloads: &OptimizerStateArtifactPayloads,
    state_bytes: &[u8],
) -> Result<OptimizerStateArtifactPayloads, Box<dyn Error>> {
    let original = descriptor(payloads)?;
    let changed = OptimizerStateArtifact::new(
        original.configuration_sha256(),
        original.optimizer_state_compatibility().clone(),
        original.optimizer_variant(),
        original.parameter_generation_id(),
        PayloadIdentity::from_bytes(state_bytes)?,
        original.neuron_reset_generation_ledger().clone(),
    )?;
    Ok(OptimizerStateArtifactPayloads::capture(
        &encode_descriptor(&changed)?,
        state_bytes,
        payloads.neuron_reset_generation_ledger_bytes(),
    )?)
}

pub(super) fn payloads_with_ledger(
    payloads: &OptimizerStateArtifactPayloads,
    ledger_bytes: &[u8],
) -> Result<OptimizerStateArtifactPayloads, Box<dyn Error>> {
    let original = descriptor(payloads)?;
    let changed = OptimizerStateArtifact::new(
        original.configuration_sha256(),
        original.optimizer_state_compatibility().clone(),
        original.optimizer_variant(),
        original.parameter_generation_id(),
        original.state_tensorpack().clone(),
        PayloadIdentity::from_bytes(ledger_bytes)?,
    )?;
    Ok(OptimizerStateArtifactPayloads::capture(
        &encode_descriptor(&changed)?,
        payloads.state_tensorpack_bytes(),
        ledger_bytes,
    )?)
}

pub(super) enum RecordMutation {
    FirstBinary32Bits(u32),
    FirstByte(u8),
    DataType(ElementDataType),
}

#[derive(Clone, Copy)]
pub(super) enum Q8StateFault {
    NoncanonicalZeroCode,
    MissingNonzeroEndpoint,
    NegativeZeroScale,
}

pub(super) fn mutate_record(
    bytes: &[u8],
    name: &str,
    mutation: RecordMutation,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let digest = kamerton_tensorpack::tensorpack_sha256(bytes);
    let records = decode_tensorpack(
        bytes,
        &digest,
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?;
    let mut mutated = Vec::new();
    for record in records {
        mutated.push(mutate_one_record(record, name, &mutation)?);
    }
    Ok(encode_tensorpack(mutated)?)
}

fn mutate_one_record(
    record: TensorRecord,
    target: &str,
    mutation: &RecordMutation,
) -> Result<TensorRecord, Box<dyn Error>> {
    let mut payload = record.payload().to_vec();
    let mut data_type = record.data_type();
    if record.name().as_str() == target {
        match mutation {
            RecordMutation::FirstBinary32Bits(bits) => {
                payload[..size_of::<f32>()].copy_from_slice(&bits.to_le_bytes());
            }
            RecordMutation::FirstByte(value) => payload[0] = *value,
            RecordMutation::DataType(value) => data_type = *value,
        }
    }
    Ok(TensorRecord::new(
        TensorName::parse(record.name().as_str())?,
        data_type,
        record.dimensions().to_vec(),
        payload,
    )?)
}

pub(super) fn adam_state_with_nonfinite_tail(
    plan: &ParameterShapePlan,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = Vec::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let count = usize::try_from(descriptor.shape().element_count())?;
        let mut first = vec![0.0_f32; count];
        if index + 1 == plan.parameter_count() {
            first[count - 1] = f32::NAN;
        }
        entries.push(OptimizerParameterMomentState::new(
            descriptor,
            OptimizerMomentStorage::binary32(first),
            OptimizerMomentStorage::binary32(vec![0.0_f32; count]),
        ));
    }
    let cohort_count = usize::try_from(CohortLayout::derive(plan)?.cohort_count)?;
    Ok(OptimizerState::fresh(
        OptimizerVariant::AdamW32,
        entries,
        UpdateCohortAgeState::from_persisted(
            vec![1.0_f32; cohort_count],
            vec![1.0_f32; cohort_count],
            0,
        ),
        GENERATION_ZERO.to_owned(),
    ))
}

pub(super) struct StateFixture {
    pub(super) plan: ParameterShapePlan,
    pub(super) source: StableParameterSource,
    pub(super) configuration: OptimizerConfiguration,
    pub(super) candidate: OptimizerStateAndLedger,
    pub(super) dump: OptimizerStateArtifactPayloads,
}

impl StateFixture {
    pub(super) fn bindings(&self) -> Result<OptimizerStateBindings<'_>, Box<dyn Error>> {
        bindings(&self.plan, &self.configuration, &self.source)
    }
}

pub(super) fn adam_fixture() -> Result<StateFixture, Box<dyn Error>> {
    state_fixture(2, 3, 4, OptimizerVariant::AdamW32)
}

pub(super) fn hybrid_fixture() -> Result<StateFixture, Box<dyn Error>> {
    state_fixture(64, 64, 64, OptimizerVariant::HybridBlockwiseAdamW8Bit)
}

pub(super) fn load_exact(
    bindings: &OptimizerStateBindings<'_>,
    payloads: &OptimizerStateArtifactPayloads,
) -> Result<OptimizerStateAndLedger, super::OptimizerStateCodecError> {
    let count = u64::try_from(payloads.descriptor_bytes().len())
        .map_err(|_| super::OptimizerStateCodecError::ResourceBudgetOverflow)?;
    super::load_state(
        bindings,
        payloads,
        count,
        &kamerton_cryptography::sha256_hex(payloads.descriptor_bytes()),
        &initialization_record(bindings.parameter_plan())?,
    )
}

pub(super) fn binary32_first(
    state: &OptimizerState,
    index: usize,
) -> Result<&[f32], Box<dyn Error>> {
    state.parameter_states()[index]
        .first_moment()
        .binary32_values()
        .ok_or_else(|| super::OptimizerStateCodecError::StateRepresentationMismatch.into())
}

pub(super) fn binary32_second(
    state: &OptimizerState,
    index: usize,
) -> Result<&[f32], Box<dyn Error>> {
    state.parameter_states()[index]
        .second_moment()
        .binary32_values()
        .ok_or_else(|| super::OptimizerStateCodecError::StateRepresentationMismatch.into())
}

pub(super) fn mutate_q8_bytes(
    bytes: &[u8],
    fault: Q8StateFault,
) -> Result<Vec<u8>, Box<dyn Error>> {
    const CODE: &str = "input_projection.weight.first_moment.moment_code";
    const SCALE: &str = "input_projection.weight.first_moment.moment_scale";
    match fault {
        Q8StateFault::NoncanonicalZeroCode => {
            mutate_record(bytes, CODE, RecordMutation::FirstByte(128))
        }
        Q8StateFault::MissingNonzeroEndpoint => mutate_record(
            &mutate_record(
                bytes,
                SCALE,
                RecordMutation::FirstBinary32Bits(1.0_f32.to_bits()),
            )?,
            CODE,
            RecordMutation::FirstByte(128),
        ),
        Q8StateFault::NegativeZeroScale => mutate_record(
            bytes,
            SCALE,
            RecordMutation::FirstBinary32Bits((-0.0_f32).to_bits()),
        ),
    }
}

fn state_fixture(
    model_width: i32,
    intermediate_width: i32,
    output_width: i32,
    variant: OptimizerVariant,
) -> Result<StateFixture, Box<dyn Error>> {
    let model = crate::test_support::model_configuration(
        model_width,
        model_width,
        intermediate_width,
        1,
        output_width,
        true,
    )?;
    let plan = ParameterShapePlan::new(&model);
    let source = StableParameterSource::new(&plan)?;
    let configuration = optimizer_configuration(variant)?;
    let exact_candidate = candidate(&plan, fresh_state(&plan, &configuration, &source)?)?;
    let dump = super::dump_state(
        &bindings(&plan, &configuration, &source)?,
        &exact_candidate,
        &initialization_record(&plan)?,
    )?;
    Ok(StateFixture {
        plan,
        source,
        configuration,
        candidate: exact_candidate,
        dump,
    })
}

pub(super) fn admitted_configuration(
    plan: &ParameterShapePlan,
    optimizer: OptimizerConfiguration,
) -> Result<crate::configuration::AdmittedConfiguration, ConfigurationError> {
    use crate::configuration::{
        AdmittedConfiguration, ConfigurationRecord, serialize_configuration,
    };
    let base = AdmittedConfiguration::admit(
        crate::test_support::TRAINING,
        crate::test_support::TRAINING.len() as u64,
        &crate::test_support::TRAINING_SHA256,
    )?;
    let record = ConfigurationRecord::new(
        *plan.model_configuration(),
        Some(optimizer),
        base.execution_configuration().clone(),
        None,
    );
    let bytes = serialize_configuration(&record)?;
    AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )
}

pub(super) fn initialization_record(
    plan: &ParameterShapePlan,
) -> Result<crate::configuration::InitializationRecord, ConfigurationError> {
    crate::test_support::initialization_record(plan.model_configuration(), 0x0123_4567_89ab_cdef)
}
