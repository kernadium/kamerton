//! Forward semantic admission without a device or numerical substitute.

use super::admit;
use crate::process::when_ordinary_boundary_is_admitted_tests::base_request;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, OutputDeclaration,
};
use std::error::Error;

#[derive(Clone, Copy)]
pub(in crate::process) struct ForwardPresence {
    pub(in crate::process) loss: bool,
    pub(in crate::process) target: bool,
    pub(in crate::process) scalar: bool,
}

pub(in crate::process) fn request(
    presence: ForwardPresence,
    cache: bool,
) -> Result<EngineRequest, Box<dyn Error>> {
    let ForwardPresence {
        loss,
        target,
        scalar,
    } = presence;
    let workload = if loss {
        r#"{"batch_size":1,"loss_identity":"mean_squared_error"}"#
    } else {
        r#"{"batch_size":1,"loss_identity":null}"#
    };
    let base = base_request(workload)?;
    let artifact = |name: &str| {
        ArtifactReference::new(
            name.into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            format!("{name}.tpk").into(),
            "1".into(),
            kamerton_cryptography::sha256_hex(b"x").into(),
        )
    };
    let output = |name: &str| {
        OutputDeclaration::new(
            name.into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            format!("out/{name}.tpk").into(),
        )
    };
    let mut inputs = vec![artifact("parameters"), artifact("input")];
    if target {
        inputs.push(artifact("target"));
    }
    let mut outputs = vec![output("output")];
    if cache {
        outputs.push(output("activation_cache"));
    }
    if scalar {
        outputs.insert(0, output("loss"));
    }
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "forward-1".into(),
        verb: "forward".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

#[rstest::rstest]
#[case::loss0_target0_scalar0(false, false, false)]
#[case::loss0_target0_scalar1(false, false, true)]
#[case::loss0_target1_scalar0(false, true, false)]
#[case::loss0_target1_scalar1(false, true, true)]
#[case::loss1_target0_scalar0(true, false, false)]
#[case::loss1_target0_scalar1(true, false, true)]
#[case::loss1_target1_scalar0(true, true, false)]
#[case::loss1_target1_scalar1(true, true, true)]
fn should_require_target_configured_loss_and_scalar_output_together(
    #[case] loss: bool,
    #[case] target: bool,
    #[case] scalar: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: all eight presence combinations, retaining a nondefault scalar/output order.
    let request = request(
        ForwardPresence {
            loss,
            target,
            scalar,
        },
        false,
    )?;
    // When: ordinary semantic admission checks all presence claims without device binding.
    // Then: only the two complete paired states admit.
    assert_eq!(
        admit(&request).is_ok(),
        loss == target && target == scalar,
        "loss={loss} target={target} scalar={scalar}"
    );
    Ok(())
}

#[rstest::rstest]
#[case::without_loss(false)]
#[case::with_loss(true)]
fn should_admit_requested_persistent_cache_for_the_same_forward_contract(
    #[case] loss: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: each lawful forward loss pairing with an explicit immutable cache declaration.
    let request = request(
        ForwardPresence {
            loss,
            target: loss,
            scalar: loss,
        },
        true,
    )?;
    // When: ordinary semantic admission sees the current cache role.
    let observed = admit(&request);
    // Then: cache export is an implemented route, independent of native execution qualification.
    assert!(observed.is_ok());
    Ok(())
}
