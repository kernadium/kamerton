//! Shared mandatory gradient-snapshot projection from exact native and artifact identities.

use super::super::operation_error::OperationFailure;
use super::snapshot_json::{array, content, digest, field, object, string};
use crate::configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

pub(in crate::runner) struct GradientSnapshotBinding<'phase> {
    pub(in crate::runner) generation: &'phase str,
    pub(in crate::runner) fingerprint: &'phase str,
    pub(in crate::runner) payload: &'phase [u8],
    pub(in crate::runner) artifact: &'phase ArtifactReference,
}

pub(in crate::runner) fn project(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    binding: GradientSnapshotBinding<'_>,
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    project_graph(
        request,
        (configuration, configuration.configuration_sha256()),
        binding,
        producer,
        false,
        super::super::training::training_state::reference(request, "input")?,
        Some(super::super::training::training_state::reference(
            request, "target",
        )?),
    )
}

pub(in crate::runner) fn project_cache(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    binding: GradientSnapshotBinding<'_>,
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    project_graph(
        request,
        (configuration, configuration.configuration_sha256()),
        binding,
        producer,
        true,
        super::super::training::training_state::reference(request, "input")?,
        None,
    )
}

pub(in crate::runner) fn project_graph(
    request: &EngineRequest,
    (configuration, configuration_identity): (&AdmittedConfiguration, &str),
    binding: GradientSnapshotBinding<'_>,
    producer: ProtocolJsonValue,
    cache: bool,
    input: &ArtifactReference,
    target: Option<&ArtifactReference>,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let decisions = kamerton_contracts::v1::consumed_versions::read("rust_educational")
        .map_err(OperationFailure::failed)?;
    let records = if cache {
        super::snapshot_inventory::cache(binding.payload)?
    } else {
        super::snapshot_inventory::gradients(binding.payload)?
    };
    let execution = field(request.configuration(), "execution_configuration")?;
    Ok(object(vec![
        ("protocol_versions", decisions.protocol),
        ("file_format_versions", decisions.formats),
        ("spec_versions", decisions.spec),
        ("configuration_sha256", string(configuration_identity)),
        (
            "parameter_inventory_sha256",
            string(super::snapshot_inventory::parameters(
                configuration.model_configuration(),
            )?),
        ),
        ("parameter_generation_id", string(binding.generation)),
        ("parameter_fingerprint_sha256", string(binding.fingerprint)),
        ("optimizer_state_identity", ProtocolJsonValue::Null),
        ("prng_identity", ProtocolJsonValue::Null),
        ("input_artifact_identities", array([content(input)])),
        (
            "target_artifact_identity",
            target.map(content).unwrap_or(ProtocolJsonValue::Null),
        ),
        (
            "execution_identities",
            object(vec![
                ("requested_execution", execution.clone()),
                ("resolved_execution", execution),
            ]),
        ),
        ("producer_identity", producer),
        (
            "snapshot_identity",
            snapshot_identity(if cache { "forward" } else { request.verb() }, cache),
        ),
        (
            "payload_inventory_identity",
            object(vec![
                ("artifact", content(binding.artifact)),
                ("records_sha256", string(digest(&records)?)),
                ("records", records),
            ]),
        ),
    ]))
}

fn snapshot_identity(verb: &str, cache: bool) -> ProtocolJsonValue {
    let (phase, kind, role) = if cache {
        ("forward", "activation_cache_v1", "activation_cache")
    } else {
        ("backward", "gradient_snapshot_v1", "gradient_snapshot")
    };
    object(vec![
        ("producer_verb", string(verb)),
        ("phase", string(phase)),
        ("type", string(kind)),
        ("payload_artifact_name", string(role)),
    ])
}
