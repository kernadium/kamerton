//! Standalone backward starts from actual ordinary init artifacts, with no invented state roles.

use crate::fixture::Fixture;
use kamerton_cryptography::sha256_hex;
use kamerton_educational::configuration::{
    AdmittedConfiguration, ConfigurationRecord, serialize_configuration,
};
use std::{error::Error, process::Output};

pub(crate) fn new(bf16: bool, ce: bool, optimizer: bool) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = crate::training_fixture::new(bf16, false, ce)?;
    fixture
        .inputs
        .retain(|role, _| matches!(role.as_str(), "parameters" | "input" | "target"));
    fixture.outputs = vec!["backward_output".into(), "gradient_snapshot".into()];
    if !optimizer {
        let bytes = fixture.configuration.as_bytes();
        let source = AdmittedConfiguration::admit(bytes, bytes.len() as u64, &sha256_hex(bytes))?;
        let record = ConfigurationRecord::new(
            *source.model_configuration(),
            None,
            source.execution_configuration().clone(),
            source.workload_configuration().copied(),
        );
        fixture.configuration = String::from_utf8(serialize_configuration(&record)?)?;
    }
    Ok(fixture)
}

pub(crate) fn run(fixture: &Fixture, source: bool) -> Result<Output, Box<dyn Error>> {
    crate::training_fixture::run_verb(fixture, "backward", source)
}

pub(crate) fn fingerprint(fixture: &Fixture) -> Result<String, Box<dyn Error>> {
    let bytes = fixture.configuration.as_bytes();
    let configuration =
        AdmittedConfiguration::admit(bytes, bytes.len() as u64, &sha256_hex(bytes))?;
    let parameters = &fixture.inputs["parameters"];
    let owner = kamerton_educational::engine::capture_parameters(
        configuration.model_configuration(),
        parameters,
        parameters.len() as u64,
        &sha256_hex(parameters),
    )?;
    Ok(owner
        .parameter_registry()
        .parameter_fingerprint_sha256()
        .to_owned())
}
