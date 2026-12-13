//! Exact single-record TensorPack extents of forward input and target files.
//!
//! Every Rust engine decodes a forward source as exactly one record: `input` as binary32
//! `[batch, input_width]`, and `target` as binary32 `[batch, output_width]` for mean squared
//! error or unsigned32 `[batch]` for softmax cross entropy. The admitted model and workload batch
//! therefore fix each file's exact extent; no filename or request field can widen it.

use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, EngineRequest, train_step_role};
use kamerton_runner_support::{ArtifactAuthenticationError, InputCapturePolicy};
use kamerton_tensorpack::{
    FILE_HEADER_BYTE_COUNT, PAYLOAD_ALIGNMENT_BYTE_COUNT, TENSOR_RECORD_HEADER_BYTE_COUNT,
};

/// Computes the exact canonical single-record TensorPack extents for `input` and (when a loss is
/// configured) `target` from the admitted model and workload configuration.
pub(in crate::request_roles) fn input_target_extents(
    configuration: &AdmittedConfiguration,
) -> Result<(u64, Option<u64>), ArtifactAuthenticationError> {
    let workload = configuration
        .workload_configuration()
        .ok_or(ArtifactAuthenticationError)?;
    let model = configuration.model_configuration();
    let batch = dimension(workload.batch_size())?;
    let output_width = dimension(model.output_width())?;
    let input_extent = single_record_extent(
        "input",
        &[batch, dimension(model.input_width())?],
        ElementDataType::Binary32,
    )?;
    let target_extent = match workload.loss_identity() {
        Some(LossIdentity::MeanSquaredError) => Some(single_record_extent(
            "target",
            &[batch, output_width],
            ElementDataType::Binary32,
        )?),
        Some(LossIdentity::SoftmaxCrossEntropy) => Some(single_record_extent(
            "target",
            &[batch],
            ElementDataType::Unsigned32,
        )?),
        None => None,
    };
    Ok((input_extent, target_extent))
}

/// Adds the shape-derived allowance of every declared forward input and target role.
/// Ordinary forwards declare `input` (and `target` with a configured loss); resident
/// sequences declare `step_<eight digits>_input` roles holding the same `input` record.
/// # Errors
/// Refuses an absent workload, checked extent overflow or a declaration above its extent.
pub(super) fn with_forward_tensors(
    mut policy: InputCapturePolicy,
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
) -> Result<InputCapturePolicy, ArtifactAuthenticationError> {
    let (input_extent, target_extent) = input_target_extents(configuration)?;
    for declared in request.inputs() {
        let role = declared.name();
        let extent = match (role, train_step_role(role)) {
            ("input", _) | (_, Some((_, true))) => Some(input_extent),
            ("target", _) | (_, Some((_, false))) => target_extent,
            _ => None,
        };
        if let Some(extent) = extent {
            policy = policy.with_forward_tensor(request, role, extent)?;
        }
    }
    Ok(policy)
}

fn dimension(extent: i32) -> Result<u64, ArtifactAuthenticationError> {
    u64::try_from(extent).map_err(|_| ArtifactAuthenticationError)
}

/// Returns the exact canonical encoded size of a one-record TensorPack.
/// size = align64(file header + record header + 8 * rank + name bytes) + product(shape) * width;
/// derived from the TENSORPACK-001 writer layout, so a changed layout changes every bound here.
pub(super) fn single_record_extent(
    name: &str,
    dimensions: &[u64],
    element: ElementDataType,
) -> Result<u64, ArtifactAuthenticationError> {
    let header_byte_count = [
        FILE_HEADER_BYTE_COUNT,
        TENSOR_RECORD_HEADER_BYTE_COUNT,
        dimensions
            .len()
            .checked_mul(size_of::<u64>())
            .ok_or(ArtifactAuthenticationError)?,
        name.len(),
    ]
    .into_iter()
    .try_fold(0_usize, usize::checked_add)
    .and_then(|byte_count| u64::try_from(byte_count).ok())
    .ok_or(ArtifactAuthenticationError)?;
    let payload_byte_count = dimensions
        .iter()
        .try_fold(element.byte_count(), |product, extent| {
            product.checked_mul(*extent)
        })
        .ok_or(ArtifactAuthenticationError)?;
    header_byte_count
        .checked_next_multiple_of(u64::from(PAYLOAD_ALIGNMENT_BYTE_COUNT))
        .and_then(|aligned| aligned.checked_add(payload_byte_count))
        .ok_or(ArtifactAuthenticationError)
}

/// Computes the input capture policy for any runner verb whose input bounds are fixed by shape.
pub(super) fn capture_policy(
    request: &EngineRequest,
) -> Result<InputCapturePolicy, ArtifactAuthenticationError> {
    match request.verb() {
        "forward" => capture_forward_policy(request),
        "train-step" => training_policy(
            request,
            super::super::train_step_request::admit(request)
                .map(|admission| admission.configuration)
                .ok()
                .as_ref(),
        ),
        "train" => training_policy(
            request,
            super::super::train_sequence::admit_for_surface(
                request,
                super::super::train_sequence::TrainAdmissionSurface::Session,
            )
            .map(|admission| admission.configuration)
            .ok()
            .as_ref(),
        ),
        "apply-optimizer" => training_policy(
            request,
            super::super::apply_request::admit(request).ok().as_ref(),
        ),
        "reset-neurons" => training_policy(
            request,
            super::super::reset_request::admit(request)
                .map(|admission| admission.configuration)
                .ok()
                .as_ref(),
        ),
        _ => Ok(InputCapturePolicy::default()),
    }
}

fn capture_forward_policy(
    request: &EngineRequest,
) -> Result<InputCapturePolicy, ArtifactAuthenticationError> {
    let configuration = match super::admit(request).map_err(|_| ArtifactAuthenticationError)? {
        super::ForwardAdmission::Single(admission) => admission.configuration,
        super::ForwardAdmission::Sequence(configuration) => configuration,
    };
    if configuration.optimizer_configuration().is_some() {
        return Ok(InputCapturePolicy::default());
    }
    let policy = if configuration
        .workload_configuration()
        .is_some_and(|workload| workload.loss_identity().is_some())
    {
        InputCapturePolicy::forward_configuration(request)?
    } else {
        let plan =
            kamerton_configuration::ParameterShapePlan::new(configuration.model_configuration());
        let budget = kamerton_host_parameters::parameter_resource_budget(&plan)
            .map_err(|_| ArtifactAuthenticationError)?;
        InputCapturePolicy::forward_parameters(request, budget.maximum_file_byte_count())?
    };
    with_forward_tensors(policy, request, &configuration)
}

/// Adds the shape-derived allowance of declared optimizer and parameter roles for training verbs.
pub(super) fn training_policy(
    request: &EngineRequest,
    configuration: Option<&AdmittedConfiguration>,
) -> Result<InputCapturePolicy, ArtifactAuthenticationError> {
    let Some(configuration) = configuration else {
        return Ok(InputCapturePolicy::default());
    };
    let Some(optimizer) = configuration.optimizer_configuration() else {
        return Ok(InputCapturePolicy::default());
    };
    let plan = kamerton_configuration::ParameterShapePlan::new(configuration.model_configuration());
    let param_budget = kamerton_host_parameters::parameter_resource_budget(&plan)
        .map_err(|_| ArtifactAuthenticationError)?;
    let state_budget =
        kamerton_host_optimizer::state_resource_budget(&plan, optimizer.optimizer_variant())
            .map_err(|_| ArtifactAuthenticationError)?;
    let mut policy = InputCapturePolicy::request_configuration(request)?
        .with_tensor(
            request,
            "parameters",
            param_budget.maximum_file_byte_count(),
        )?
        .with_tensor(
            request,
            "optimizer_state_tensorpack",
            state_budget.maximum_file_byte_count(),
        )?;
    if request
        .inputs()
        .iter()
        .any(|input| input.name() == "gradient_snapshot")
    {
        policy = policy.with_tensor(
            request,
            "gradient_snapshot",
            param_budget.maximum_file_byte_count(),
        )?;
    }
    if configuration.workload_configuration().is_some() {
        policy = with_forward_tensors(policy, request, configuration)?;
    }
    Ok(policy)
}
