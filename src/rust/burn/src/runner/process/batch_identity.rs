//! Exact original graph-content authority, independent of request paths and verb spelling.

use super::parameter_authority::Failure;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue,
    snapshot_json::{content, digest, object},
};

#[cfg(test)]
mod when_original_batch_is_bound_tests;

pub(super) fn of(request: &EngineRequest, roles: (&str, &str)) -> Result<String, Failure> {
    let source = |role: &str| request.inputs().iter().find(|input| input.name() == role);
    let input = source(roles.0).ok_or_else(|| (2, "graph input absent".into()))?;
    let target = source(roles.1).map_or(ProtocolJsonValue::Null, |target| {
        logical_content(target, "target")
    });
    contents(logical_content(input, "input"), target)
}

pub(super) fn logical_content(reference: &ArtifactReference, role: &str) -> ProtocolJsonValue {
    content(&ArtifactReference::new(
        role.into(),
        reference.contract_id().into(),
        reference.media_type().into(),
        reference.path().into(),
        reference.byte_count().into(),
        reference.sha256().into(),
    ))
}

pub(super) fn contents(
    input: ProtocolJsonValue,
    target: ProtocolJsonValue,
) -> Result<String, Failure> {
    digest(&object(vec![("input", input), ("target", target)]))
        .map_err(|reason| (4, reason.to_string()))
}
