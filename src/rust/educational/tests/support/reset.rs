//! Actual ordinary init-to-reset fixtures, using the existing executable and artifact helpers.

use crate::fixture::{Fixture, records};
use crate::training_fixture::output;
use kamerton_cryptography::sha256_hex;
use kamerton_educational::{
    configuration::{AdmittedConfiguration, ConfigurationRecord, serialize_configuration},
    engine,
};
use std::{error::Error, process::Output};

pub(crate) fn new(bf16: bool, hybrid: bool) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = crate::training_fixture::new(bf16, hybrid, false)?;
    fixture
        .inputs
        .retain(|role, _| !matches!(role.as_str(), "input" | "target" | "freeze_selection"));
    fixture.inputs.insert(
        "reset_selection".into(),
        br#"{"selected_coordinates":[{"block_number":"1","intermediate_index":"1"}]}"#.to_vec(),
    );
    let source = configuration(&fixture)?;
    let record = ConfigurationRecord::new(
        *source.model_configuration(),
        source.optimizer_configuration().copied(),
        source.execution_configuration().clone(),
        None,
    );
    fixture.configuration = String::from_utf8(serialize_configuration(&record)?)?;
    fixture.outputs = [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
        "neuron_reset_event",
    ]
    .map(str::to_owned)
    .to_vec();
    Ok(fixture)
}

pub(crate) fn run(fixture: &Fixture) -> Result<Output, Box<dyn Error>> {
    crate::training_fixture::run_verb(fixture, "reset-neurons", false)
}

pub(crate) fn configuration(fixture: &Fixture) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes = fixture.configuration.as_bytes();
    Ok(AdmittedConfiguration::admit(
        bytes,
        bytes.len() as u64,
        &sha256_hex(bytes),
    )?)
}

pub(crate) fn text_field<'text>(text: &'text str, key: &str) -> Result<&'text str, Box<dyn Error>> {
    text.split_once(&format!("\"{key}\":\""))
        .and_then(|(_, value)| value.split('"').next())
        .ok_or_else(|| key.to_owned().into())
}

pub(crate) fn assert_selected_parameters(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    let configuration = configuration(fixture)?;
    let material = engine::materialize_neuron_reset_weights(
        configuration.model_configuration(),
        0x123,
        1,
        1,
        1,
    )?;
    let old = records(&fixture.inputs["parameters"])?;
    let new = records(&output(fixture, "next_parameters")?)?;
    assert_eq!(old.len(), new.len());
    for (old, new) in old.iter().zip(&new) {
        assert_eq!(old.name(), new.name());
        let (indices, values): (&[usize], &[f32]) = match new.name().as_str() {
            "blocks.00000001.up_projection.weight" => (&[2, 3], material.up_row()),
            "blocks.00000001.gate_projection.weight" => (&[2, 3], material.gate_row()),
            "blocks.00000001.down_projection.weight" => (&[1, 4], material.down_column()),
            _ => {
                assert_eq!(old, new);
                continue;
            }
        };
        for (index, word) in new.payload().as_chunks::<4>().0.iter().enumerate() {
            if let Some(selected) = indices.iter().position(|candidate| *candidate == index) {
                assert_eq!(word, &values[selected].to_le_bytes());
            } else {
                assert_eq!(word, &old.payload()[index * 4..index * 4 + 4]);
            }
        }
    }
    Ok(())
}
