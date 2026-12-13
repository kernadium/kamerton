//! Host-only closed ordinary cached-backward input/output admission.

use super::admit;
use crate::process::when_ordinary_boundary_is_admitted_tests::base_request;
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OutputDeclaration,
};
use std::error::Error;

pub(in crate::process) fn request(
    dump: bool,
    omitted: &str,
    extra: bool,
) -> Result<EngineRequest, Box<dyn Error>> {
    let base = base_request(if dump {
        "null"
    } else {
        r#"{"batch_size":1,"loss_identity":"mean_squared_error"}"#
    })?;
    let roles: &[&str] = if dump {
        &["activation_cache", "activation_cache_report"]
    } else {
        &[
            "activation_cache",
            "activation_cache_report",
            "parameters",
            "target",
        ]
    };
    let inputs = roles
        .iter()
        .copied()
        .chain(extra.then_some("unknown"))
        .filter(|name| *name != omitted)
        .map(artifact)
        .collect::<Vec<_>>();
    let names: &[&str] = if dump {
        &["activation_cache"]
    } else {
        &["backward_output", "gradient_snapshot"]
    };
    let outputs = names
        .iter()
        .copied()
        .filter(|name| *name != omitted)
        .map(|name| {
            OutputDeclaration::new(
                name.into(),
                kamerton_tensorpack::CONTRACT_ID.into(),
                kamerton_tensorpack::MEDIA_TYPE.into(),
                format!("out/{name}.tpk").into(),
            )
        })
        .collect::<Vec<_>>();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "cache-1".into(),
        verb: if dump {
            "dump-activations"
        } else {
            "backward-from-cache"
        }
        .into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

#[rstest::rstest]
#[case::cache("activation_cache")]
#[case::cache_report("activation_cache_report")]
#[case::parameters("parameters")]
#[case::target("target")]
#[case::backward_output("backward_output")]
#[case::gradient_snapshot("gradient_snapshot")]
fn should_require_every_explicit_cache_parameter_target_and_publication_role(
    #[case] name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the complete cached-backward request and each single missing role.
    assert!(admit(&request(false, "", false)?).is_ok());
    // When: ordinary semantic admission sees a missing authenticated source or output declaration.
    let result = admit(&request(false, name, false)?);
    // Then: no producer inference or implicit target/state source fills the gap.
    assert!(result.is_err(), "{name}");
    assert!(admit(&request(false, "", true)?).is_err());
    Ok(())
}
fn artifact(name: &str) -> ArtifactReference {
    let json = name == "activation_cache_report";
    ArtifactReference::new(
        name.into(),
        if json {
            ENGINE_PROTOCOL_CONTRACT_ID
        } else {
            kamerton_tensorpack::CONTRACT_ID
        }
        .into(),
        if json {
            "application/json"
        } else {
            kamerton_tensorpack::MEDIA_TYPE
        }
        .into(),
        format!("{name}.bin").into(),
        "1".into(),
        kamerton_cryptography::sha256_hex(b"x").into(),
    )
}
