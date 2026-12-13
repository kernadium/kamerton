//! Test-only independent canonical optimizer-state artifact construction.

use std::error::Error;

use kamerton_configuration::test_support::TRAINING as TRAINING_CONFIGURATION;
use kamerton_configuration::{
    AdmittedConfiguration, OptimizerStateCompatibility, OptimizerVariant, configuration_sha256,
    parse_configuration, validate_configuration,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use super::OptimizerStateLoadArtifacts;
use super::load_layout::{StateRecordRole, physical_layout};

const INITIALIZATION_IDENTITY: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[derive(Clone)]
pub(crate) struct OptimizerStateLoadFixture {
    pub(crate) descriptor_bytes: Vec<u8>,
    pub(crate) state_bytes: Vec<u8>,
    pub(crate) ledger_bytes: Vec<u8>,
    descriptor_sha256: String,
    configuration_sha256: String,
    compatibility: OptimizerStateCompatibility,
    optimizer_variant: OptimizerVariant,
    parameter_generation_id: String,
}

impl OptimizerStateLoadFixture {
    pub(crate) fn replace_descriptor(&mut self, descriptor_bytes: Vec<u8>) {
        self.descriptor_sha256 = sha256_hex(&descriptor_bytes);
        self.descriptor_bytes = descriptor_bytes;
    }
    pub(crate) fn artifacts(&self) -> Result<OptimizerStateLoadArtifacts<'_>, Box<dyn Error>> {
        Ok(OptimizerStateLoadArtifacts::new(
            &self.descriptor_bytes,
            &self.state_bytes,
            &self.ledger_bytes,
            u64::try_from(self.descriptor_bytes.len())?,
            &self.descriptor_sha256,
        ))
    }

    pub(crate) fn replace_state(&mut self, state_bytes: Vec<u8>) -> Result<(), Box<dyn Error>> {
        self.state_bytes = state_bytes;
        self.refresh_descriptor()
    }

    pub(crate) fn replace_ledger(&mut self, ledger_bytes: Vec<u8>) -> Result<(), Box<dyn Error>> {
        self.ledger_bytes = ledger_bytes;
        self.refresh_descriptor()
    }

    pub(crate) fn replace_outer_authority(
        &mut self,
        configuration_sha256: &str,
        optimizer_variant: OptimizerVariant,
        parameter_generation_id: &str,
    ) -> Result<(), Box<dyn Error>> {
        self.configuration_sha256 = configuration_sha256.to_owned();
        self.optimizer_variant = optimizer_variant;
        self.parameter_generation_id = parameter_generation_id.to_owned();
        self.refresh_descriptor()
    }

    pub(crate) fn make_nonzero(&mut self) -> Result<(), Box<dyn Error>> {
        self.state_bytes = nonzero_state_bytes(&self.state_bytes)?;
        self.ledger_bytes = format!(
            "{{\"initialization_event_identity_sha256\":\"{INITIALIZATION_IDENTITY}\",\"neuron_reset_generation_entries\":[{{\"block_number\":\"0\",\"intermediate_index\":\"0\",\"neuron_reset_generation\":1}}],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}}"
        )
        .into_bytes();
        self.refresh_descriptor()
    }

    fn refresh_descriptor(&mut self) -> Result<(), Box<dyn Error>> {
        self.descriptor_bytes = descriptor_bytes(
            &self.configuration_sha256,
            &self.compatibility,
            self.optimizer_variant,
            &self.parameter_generation_id,
            &self.state_bytes,
            &self.ledger_bytes,
        )?;
        self.descriptor_sha256 = sha256_hex(&self.descriptor_bytes);
        Ok(())
    }
}

pub(crate) fn training_configuration(
    width: i32,
    intermediate_width: i32,
    optimizer_variant: OptimizerVariant,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let source = String::from_utf8(TRAINING_CONFIGURATION.to_vec())?;
    let payload = source
        .replacen("\"batch_size\":4", "\"batch_size\":1", 1)
        .replacen("\"block_count\":2", "\"block_count\":1", 1)
        .replacen("\"input_width\":64", &format!("\"input_width\":{width}"), 1)
        .replacen(
            "\"intermediate_width\":170",
            &format!("\"intermediate_width\":{intermediate_width}"),
            1,
        )
        .replacen("\"model_width\":64", &format!("\"model_width\":{width}"), 1)
        .replacen("\"output_bias\":false", "\"output_bias\":true", 1)
        .replacen(
            "\"output_width\":64",
            &format!("\"output_width\":{width}"),
            1,
        )
        .replacen(
            "\"optimizer_variant\":\"adamw32\"",
            &format!(
                "\"optimizer_variant\":\"{}\"",
                optimizer_variant.identifier()
            ),
            1,
        )
        .into_bytes();
    let digest = configuration_sha256(&payload);
    Ok(validate_configuration(parse_configuration(
        &payload,
        u64::try_from(payload.len())?,
        &digest,
    )?)?)
}

pub(crate) fn load_fixture(
    configuration: &AdmittedConfiguration,
    parameter_generation_id: &str,
) -> Result<OptimizerStateLoadFixture, Box<dyn Error>> {
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or("training configuration required")?;
    let state_bytes = fresh_state_bytes(configuration, optimizer.optimizer_variant())?;
    let ledger_bytes = format!(
        "{{\"initialization_event_identity_sha256\":\"{INITIALIZATION_IDENTITY}\",\"neuron_reset_generation_entries\":[],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}}"
    )
    .into_bytes();
    let mut fixture = OptimizerStateLoadFixture {
        descriptor_bytes: Vec::new(),
        state_bytes,
        ledger_bytes,
        descriptor_sha256: String::new(),
        configuration_sha256: configuration.configuration_sha256().to_owned(),
        compatibility: OptimizerStateCompatibility::derive(configuration)?,
        optimizer_variant: optimizer.optimizer_variant(),
        parameter_generation_id: parameter_generation_id.to_owned(),
    };
    fixture.refresh_descriptor()?;
    Ok(fixture)
}

fn fresh_state_bytes(
    configuration: &AdmittedConfiguration,
    variant: OptimizerVariant,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let layout = physical_layout(configuration.model_configuration(), variant)?;
    let mut records = Vec::new();
    records.try_reserve_exact(layout.len())?;
    for entry in layout {
        let descriptor = entry.descriptor();
        let payload = fresh_payload(entry.role(), descriptor.shape().element_count())?;
        records.push(TensorRecord::new(
            TensorName::parse(descriptor.canonical_name())?,
            descriptor.data_type(),
            descriptor.shape().dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(encode_tensorpack(records)?)
}

fn fresh_payload(role: StateRecordRole, element_count: u64) -> Result<Vec<u8>, Box<dyn Error>> {
    let count = usize::try_from(element_count)?;
    let payload = match role {
        StateRecordRole::Q8FirstCode(_) => vec![127_u8; count],
        StateRecordRole::Q8SecondCode(_) => vec![0_u8; count],
        StateRecordRole::UpdateCount => 0_u64.to_le_bytes().to_vec(),
        StateRecordRole::FirstBetaProduct | StateRecordRole::SecondBetaProduct => {
            repeated_binary32(1.0, count)?
        }
        StateRecordRole::Binary32First(_)
        | StateRecordRole::Binary32Second(_)
        | StateRecordRole::Q8FirstScale(_)
        | StateRecordRole::Q8SecondScale(_) => repeated_binary32(0.0, count)?,
    };
    Ok(payload)
}

fn repeated_binary32(value: f32, count: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(count.checked_mul(size_of::<f32>()).ok_or("extent")?)?;
    for _ in 0..count {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(bytes)
}

fn nonzero_state_bytes(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let records = decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?;
    let mut changed = Vec::new();
    changed.try_reserve_exact(records.len())?;
    for record in records {
        let mut payload = record.payload().to_vec();
        overwrite_nonzero(record.name().as_str(), &mut payload);
        changed.push(TensorRecord::new(
            TensorName::parse(record.name().as_str())?,
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(encode_tensorpack(changed)?)
}

fn overwrite_nonzero(name: &str, payload: &mut [u8]) {
    let bits = if name.ends_with(".moment_code") {
        payload[0] = u8::MAX;
        return;
    } else if name.ends_with(".moment_scale") {
        Some(1.0_f32.to_bits())
    } else if name.ends_with(".first_moment") {
        Some(0.25_f32.to_bits())
    } else if name.ends_with(".second_moment") {
        Some(0.5_f32.to_bits())
    } else if name == "optimizer_state.first_beta_product" {
        Some(0.9_f32.to_bits())
    } else if name == "optimizer_state.second_beta_product" {
        Some(0.95_f32.to_bits())
    } else {
        None
    };
    if name == "optimizer_state.update_count" {
        payload.copy_from_slice(&7_u64.to_le_bytes());
    } else if let Some(bits) = bits {
        payload[..4].copy_from_slice(&bits.to_le_bytes());
    }
}

fn descriptor_bytes(
    configuration_sha256: &str,
    compatibility: &OptimizerStateCompatibility,
    variant: OptimizerVariant,
    parameter_generation_id: &str,
    state_bytes: &[u8],
    ledger_bytes: &[u8],
) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(format!(
        "{{\"configuration_sha256\":\"{configuration_sha256}\",\"contract_id\":\"kamerton:optimizer_state:1.0\",\"neuron_reset_generation_ledger\":{{\"byte_count\":\"{}\",\"sha256\":\"{}\"}},\"optimizer_state_compatibility\":{},\"optimizer_state_compatibility_sha256\":\"{}\",\"optimizer_variant\":\"{}\",\"parameter_generation_id\":\"{parameter_generation_id}\",\"state_tensorpack\":{{\"byte_count\":\"{}\",\"sha256\":\"{}\"}}}}",
        ledger_bytes.len(),
        sha256_hex(ledger_bytes),
        std::str::from_utf8(&compatibility.serialize()?)?,
        compatibility.sha256()?,
        variant.identifier(),
        state_bytes.len(),
        sha256_hex(state_bytes),
    )
    .into_bytes())
}
