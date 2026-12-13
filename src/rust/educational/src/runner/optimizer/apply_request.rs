//! Family-owned closed ordinary request admission; engine dispatch remains local.

pub(in crate::runner) use kamerton_host_runner::request_roles::apply_request::admit;
#[cfg(test)]
use kamerton_host_runner::request_roles::apply_request::{INPUTS, OUTPUTS, input_role};

#[cfg(test)]
pub(in crate::runner) fn test_values(
    profile: crate::kernels::EducationalExecutionProfile,
) -> kamerton_contracts::v1::EngineRequestValues {
    use super::super::protocol::dispatch_test_support::{base_request_values, placeholder_input};
    let mut values = base_request_values("train-step", profile);
    values.verb = "apply-optimizer".into();
    values.inputs = INPUTS
        .iter()
        .map(|role| {
            let (contract, media) =
                input_role(role).unwrap_or_else(|| unreachable!("fixed input role"));
            placeholder_input(role, contract, media)
        })
        .collect();
    values.expected_outputs = values
        .expected_outputs
        .into_vec()
        .into_iter()
        .filter(|output| OUTPUTS.contains(&output.name()))
        .collect();
    values
}
