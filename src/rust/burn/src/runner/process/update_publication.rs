//! Complete current/next artifact identities for the closed update evidence.

use super::parameter_authority::Failure;
use crate::runner::{
    BurnTrainingState, optimizer_dump::dump_optimizer_state_with_parameter_artifact,
};
use kamerton_contracts::v1::{
    CONSUMED_STATE_ROLES as STATE, EngineRequest, ProtocolJsonValue,
    snapshot_json::{array, content, object, string},
};
use kamerton_runner_support::{PublishedMember, member_reference, member_reference_with_sha256};

pub(super) fn state_products(
    state: &BurnTrainingState,
) -> Result<Vec<PublishedMember<'static>>, Failure> {
    let parameter_dump =
        crate::engine::dump_state(state.engine()).map_err(super::outcome::execution_failure)?;
    let optimizer_dump =
        dump_optimizer_state_with_parameter_artifact(state, parameter_dump.artifact())
            .map_err(super::outcome::execution_failure)?;
    let (parameters, parameter_artifact) = parameter_dump.into_parts();
    let optimizer = optimizer_dump.into_parts_with_member_sha256s();
    Ok(vec![
        PublishedMember::with_sha256(
            "next_parameters",
            parameters,
            parameter_artifact.sha256().to_owned(),
        ),
        PublishedMember::with_sha256(
            "next_optimizer_state",
            optimizer.descriptor_bytes,
            optimizer.descriptor_sha256,
        ),
        PublishedMember::with_sha256(
            "next_optimizer_state_tensorpack",
            optimizer.state_tensorpack_bytes,
            optimizer.state_tensorpack_sha256,
        ),
        PublishedMember::with_sha256(
            "next_neuron_reset_ledger",
            optimizer.neuron_reset_ledger_bytes,
            optimizer.neuron_reset_ledger_sha256,
        ),
    ])
}

pub(super) fn provenance(
    request: &EngineRequest,
    products: &[PublishedMember<'_>],
    snapshots: Vec<ProtocolJsonValue>,
    source: &str,
    before: (&str, u64),
    after: (&str, u64),
) -> Result<ProtocolJsonValue, Failure> {
    provenance_with_steps(
        request,
        products,
        (array(snapshots), array([])),
        source,
        before,
        after,
    )
}

pub(super) fn provenance_with_steps(
    request: &EngineRequest,
    products: &[PublishedMember<'_>],
    (snapshots, steps): (ProtocolJsonValue, ProtocolJsonValue),
    source: &str,
    before: (&str, u64),
    after: (&str, u64),
) -> Result<ProtocolJsonValue, Failure> {
    let mut before_fields = Vec::new();
    let mut after_fields = Vec::new();
    for (role, next) in STATE {
        let input = request
            .inputs()
            .iter()
            .find(|input| input.name() == role)
            .ok_or_else(|| failed("consumed state reference absent"))?;
        before_fields.push((role, content(input)));
        let output = request
            .expected_outputs()
            .iter()
            .find(|output| output.name() == next)
            .ok_or_else(|| failed("next-state declaration absent"))?;
        let member = products
            .iter()
            .find(|member| member.name() == next)
            .ok_or_else(|| failed("next-state bytes absent"))?;
        let reference = match member.sha256() {
            Some(sha256) => member_reference_with_sha256(output, member.bytes().len(), sha256),
            None => member_reference(output, member.bytes()),
        };
        after_fields.push((role, content(&reference)));
    }
    before_fields.extend([
        ("parameter_generation_id", string(before.0)),
        ("update_count", string(before.1)),
    ]);
    after_fields.extend([
        ("parameter_generation_id", string(after.0)),
        ("update_count", string(after.1)),
    ]);
    let freeze = request
        .inputs()
        .iter()
        .find(|input| input.name() == "freeze_selection")
        .ok_or_else(|| failed("freeze reference absent"))?;
    Ok(object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", snapshots),
        ("source_state_configuration_sha256", string(source)),
        ("train_steps", steps),
        (
            "update_evidence",
            object(vec![
                ("before", object(before_fields)),
                ("after", object(after_fields)),
                ("freeze_selection_artifact_identity", content(freeze)),
            ]),
        ),
    ]))
}

fn failed(error: impl core::fmt::Display) -> Failure {
    (1, error.to_string())
}
