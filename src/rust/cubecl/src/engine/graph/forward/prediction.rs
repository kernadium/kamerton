//! Ordinary graph execution without installing engine-owned backward authority.

use super::parameters::{Parameters, PreparedParameters};
use super::*;

pub(in crate::engine) fn predict_prepared(
    engine: &InitializedCubeClEngine,
    prepared: &PreparedParameters,
    workload: WorkloadConfiguration,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<CubeClGraphForwardResult, CubeClGraphForwardError> {
    let mut cache =
        ActivationCacheBuilder::new(engine.parameter_registry.generation_id(), batch_identity)?;
    let status = PassStatus::default();
    let parameters = Parameters::prepared(&engine.parameter_registry, prepared);
    let pass = ForwardPass {
        client: &engine.client,
        status: &status,
        parameters: &parameters,
        model: engine.model_configuration,
        workload,
    };
    let request = ForwardRequest {
        input_shape,
        input_values,
        batch_identity,
    };
    let executed = execute(pass, engine.graph_storage, request, &mut cache);
    // A failed check is reported before any later refusal of the same pass, as it happened first.
    status.finish(&engine.client)?;
    let state = executed?;
    state.validate()?;
    let values = publish_prediction(&engine.client, engine.completion(), state.prediction())?;
    Ok(CubeClGraphForwardResult {
        state: Arc::new(state),
        values,
    })
}
