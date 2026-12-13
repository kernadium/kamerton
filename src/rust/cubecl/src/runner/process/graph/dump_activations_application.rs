//! Immutable cache republishing: authenticate the original authority and copy exact bytes only.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use crate::engine::CubeClRuntimeRoute;

use super::apply_inputs::authenticated_input;
use super::artifact_authentication::AuthenticatedInputs;
use super::operation_failure::OperationFailure;
use super::snapshot_producer::{self, SourceContext};
use super::verb_publication::PreparedOutcome;

/// Prepares one admitted activation dump: the exact cache bytes under their original producer.
pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    route: CubeClRuntimeRoute,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let configuration = admit(request)?;
    let cache = authenticated_input(request, authenticated, "activation_cache")?;
    let report = authenticated_input(request, authenticated, "activation_cache_report")?;
    let producer = snapshot_producer::actual(source, route)?;
    let evidence =
        super::cache_authority::admit(request, &configuration, report.bytes, cache, &producer)?;
    let provenance = super::forward_application::cache_provenance(evidence.record);
    Ok((
        vec![kamerton_runner_support::PublishedMember::with_sha256(
            "activation_cache",
            cache.bytes.to_vec(),
            cache.reference.sha256().to_owned(),
        )],
        provenance,
    ))
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, OperationFailure> {
    kamerton_host_runner::request_roles::backward_request::admit_dump_activations(request)
        .map_err(OperationFailure::usage)
}
