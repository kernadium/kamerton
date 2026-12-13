//! Existing input projection reverse over the final descending residual gradient.

use super::super::forward_state::{ForwardState, ResidentTensor};
use super::CubeClGraphBackwardError;
use super::operations::ProjectionGradients;
use super::{retained_projection, shapes::dense_shape};
use crate::graph_support::PassStatus;
use cubecl::prelude::Client;
use kamerton_configuration::ModelConfiguration;

pub(super) fn reverse_input(
    client: &Client,
    status: &PassStatus,
    model: ModelConfiguration,
    state: &ForwardState,
    residual_gradient: &ResidentTensor,
) -> Result<ProjectionGradients, CubeClGraphBackwardError> {
    let input_shape = dense_shape(
        state.workload.batch_size(),
        model.input_width(),
        model.model_width(),
    )?;
    retained_projection::execute(
        client,
        status,
        &state.input,
        &state.input_projection_compute_weight,
        residual_gradient,
        &input_shape,
        state.input.storage_data_type(),
    )
}
