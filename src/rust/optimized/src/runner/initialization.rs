//! Shared ordinary initializer with engine-owned executable admission.

use super::publication::{Product, provenance};
use kamerton_configuration::AuthenticatedInitializationInput;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{
    initialization,
    operation_error::{OperationFailure, OperationFailureClass},
};
use kamerton_runner_support::AuthenticatedInputs;

pub(super) fn prepare(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    digest: &str,
) -> Result<Product, OperationFailure> {
    let reference =
        kamerton_host_runner::training_state::reference(request, "initialization_input")?;
    let bytes = kamerton_host_runner::training_state::bytes(inputs, "initialization_input")?;
    let input = AuthenticatedInitializationInput::admit(
        bytes,
        kamerton_host_runner::training_state::extent(reference)?,
        reference.sha256(),
    )
    .map_err(OperationFailure::io)?;
    let product = match initialization::prepare(
        request.configuration(),
        &input,
        request.expected_outputs(),
    ) {
        Ok(product) => product,
        Err(error)
            if error.class() == initialization::InitializationFailureClass::CapabilityRefused =>
        {
            return super::capabilities::initialization_refusal(request, digest, error.message());
        }
        Err(error) => {
            return Err(OperationFailure {
                class: match error.class() {
                    initialization::InitializationFailureClass::Input => OperationFailureClass::Io,
                    initialization::InitializationFailureClass::Authority
                    | initialization::InitializationFailureClass::CapabilityRefused => {
                        OperationFailureClass::Usage
                    }
                    initialization::InitializationFailureClass::NonFinite => {
                        OperationFailureClass::NonFinite
                    }
                    initialization::InitializationFailureClass::Failed => {
                        OperationFailureClass::Failed
                    }
                },
                message: error.message().into(),
            });
        }
    };
    let mut members = vec![
        ("initial_parameters", product.initial_parameters),
        ("initialization_record", product.initialization_record),
    ];
    if let Some(training) = product.training {
        members.extend([
            (
                "initial_optimizer_state_tensorpack",
                training.initial_optimizer_state_tensorpack,
            ),
            (
                "initial_neuron_reset_ledger",
                training.initial_neuron_reset_ledger,
            ),
            ("initial_optimizer_state", training.initial_optimizer_state),
        ]);
    }
    Ok(Product::ordinary(members, provenance()))
}
