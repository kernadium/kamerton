//! CPU-only train admission and private-step/publication representation controls.

use super::admit;
use crate::process::apply_optimizer::when_snapshot_update_is_admitted_tests::{
    reference, request as apply_request,
};
use kamerton_contracts::v1::{EngineRequest, EngineRequestValues};
use std::error::Error;

#[cfg(feature = "rocm")]
#[path = "when_train_is_admitted_tests/batches.rs"]
mod batches;
#[cfg(feature = "rocm")]
#[path = "when_train_is_admitted_tests/evidence.rs"]
mod evidence;

pub(in crate::process) fn request(
    steps: &[&str],
    omit: &str,
    extra: Option<&str>,
) -> Result<EngineRequest, Box<dyn Error>> {
    let base = apply_request(omit, None)?;
    let (input_bytes, target_bytes) = step_extents(&base)?;
    let inputs = base
        .inputs()
        .iter()
        .filter(|input| !["gradient_snapshot", "gradient_snapshot_report"].contains(&input.name()))
        .cloned()
        .chain(extra.map(|role| reference(role, b"{}")))
        .chain(
            steps
                .iter()
                .map(|role| step_reference(role, input_bytes, target_bytes)),
        )
        .collect::<Vec<_>>();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "train-many".into(),
        verb: "train".into(),
        output_directory: base.output_directory().into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: base.expected_outputs().into(),
    }))
}

fn step_extents(request: &EngineRequest) -> Result<(usize, usize), Box<dyn Error>> {
    let admitted = kamerton_configuration::admit_request_configuration(request)?;
    let model = admitted.model_configuration();
    let workload = admitted.workload_configuration().ok_or("workload")?;
    let batch = usize::try_from(workload.batch_size())?;
    let input_width = usize::try_from(model.input_width())?;
    let output_width = usize::try_from(model.output_width())?;
    let align = usize::try_from(kamerton_tensorpack::PAYLOAD_ALIGNMENT_BYTE_COUNT)?;
    let extent = |name: &str, dims: &[usize]| -> usize {
        let header = kamerton_tensorpack::FILE_HEADER_BYTE_COUNT
            + kamerton_tensorpack::TENSOR_RECORD_HEADER_BYTE_COUNT
            + dims.len() * size_of::<u64>()
            + name.len();
        header.next_multiple_of(align) + dims.iter().product::<usize>() * size_of::<f32>()
    };
    let target_dims: &[usize] = match workload.loss_identity().ok_or("loss")? {
        kamerton_configuration::LossIdentity::MeanSquaredError => &[batch, output_width],
        kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => &[batch],
    };
    Ok((
        extent("input", &[batch, input_width]),
        extent("target", target_dims),
    ))
}

fn step_reference(
    role: &str,
    input_bytes: usize,
    target_bytes: usize,
) -> kamerton_contracts::v1::ArtifactReference {
    let base = reference(role, b"{}");
    let byte_count = match (role, kamerton_contracts::v1::train_step_role(role)) {
        ("input", _) | (_, Some((_, true))) => input_bytes.to_string(),
        ("target", _) | (_, Some((_, false))) => target_bytes.to_string(),
        _ => base.byte_count().to_owned(),
    };
    kamerton_contracts::v1::ArtifactReference::new(
        base.name().into(),
        base.contract_id().into(),
        base.media_type().into(),
        base.path().into(),
        byte_count.into(),
        base.sha256().into(),
    )
}

#[rstest::rstest]
#[case::last_reset_event("last_reset_event")]
#[case::input("input")]
#[case::target("target")]
#[case::gradient_snapshot_report("gradient_snapshot_report")]
#[case::diagnostic_selection("diagnostic_capture_selection")]
fn should_admit_ordered_pairs_and_only_complete_shared_state_roles(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: reversed step ordering and four final outputs, with no per-step output declaration.
    let roles = [
        "step_00000001_target",
        "step_00000000_input",
        "step_00000001_input",
        "step_00000000_target",
    ];
    let valid = request(&roles, "", None)?;
    let admission = admit(&valid)?;
    assert_eq!(
        admission
            .steps
            .iter()
            .map(|pair| pair.ordinal.as_str())
            .collect::<Vec<_>>(),
        ["00000000", "00000001"]
    );
    assert_eq!(
        valid.expected_outputs()[0].name(),
        "next_optimizer_state_tensorpack"
    );
    // When: omit each shared state or output role from the ordinary train request.
    for role in valid
        .inputs()
        .iter()
        .filter(|input| !input.name().starts_with("step_"))
        .map(|input| input.name())
        .chain(valid.expected_outputs().iter().map(|output| output.name()))
    {
        let observed = admit(&request(&roles, role, None)?).is_err();
        // Then: omitted state refuses, as do extraneous snapshot authorities.
        assert!(observed, "{role}");
    }
    assert!(admit(&request(&roles, "", Some("parameter_state_report"))?).is_ok());
    assert!(admit(&request(&roles, "", Some(role))?).is_err(), "{role}");
    Ok(())
}

#[rstest::rstest]
#[case::empty(vec![])]
#[case::missing_target(vec!["step_00000000_input"])]
#[case::gapped(vec!["step_00000001_input", "step_00000001_target"])]
#[case::duplicate(vec!["step_00000000_input", "step_00000000_target", "step_00000000_target"])]
#[case::malformed_index(vec!["step_0000000_input", "step_00000000_target"])]
#[case::unknown_role(vec!["step_00000000_input", "step_00000000_other"])]
fn should_refuse_missing_duplicate_gapped_and_malformed_train_roles(
    #[case] roles: Vec<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: missing, duplicate, gapped and malformed step-role sets.
    // When: admit the ordinary request through the shared representation parser.
    let observed = admit(&request(&roles, "", None)?).is_err();
    // Then: every invalid role set refuses before native execution.
    assert!(observed);
    Ok(())
}
