//! Closed reset envelope for the existing dispatch test roster.

use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequestValues, OutputDeclaration, ProtocolJsonValue,
};

pub(in crate::runner) fn values(profile: EducationalExecutionProfile) -> EngineRequestValues {
    let mut values =
        super::super::protocol::dispatch_test_support::valid_request_values("train-step", profile);
    values.verb = "reset-neurons".into();
    if let ProtocolJsonValue::Object(members) = &mut values.configuration {
        for (name, value) in members.iter_mut() {
            if name.as_ref() == "workload_configuration" {
                *value = ProtocolJsonValue::Null;
            }
        }
    }
    values.inputs = super::reset_request::INPUTS
        .iter()
        .map(|role| {
            let (contract, media) = super::reset_request::input_role(role)
                .unwrap_or_else(|| unreachable!("fixed reset input"));
            ArtifactReference::new(
                (*role).into(),
                contract.into(),
                media.into(),
                format!("{role}.bin").into(),
                "1".into(),
                "0".repeat(64).into(),
            )
        })
        .collect();
    values.expected_outputs = super::reset_request::OUTPUTS
        .iter()
        .map(|role| {
            let (contract, media) = super::reset_request::output_role(role)
                .unwrap_or_else(|| unreachable!("fixed reset output"));
            OutputDeclaration::new(
                (*role).into(),
                contract.into(),
                media.into(),
                "outputs/result.json".into(),
            )
        })
        .collect();
    values
}
