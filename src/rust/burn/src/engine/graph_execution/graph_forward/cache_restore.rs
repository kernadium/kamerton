//! Fresh native reverse graph built only from exact cached outputs and explicit parameters.
//!
//! Native transpose/reshape construct views and their original reverse edges. Numerical
//! forward primitives use cached-output constructors; no forward calculation is replayed.

use burn::tensor::{DType, Tensor};
use kamerton_tensorpack::TensorRecord;

use super::super::cached_primitives::{BinaryKind, UnaryKind, restore_binary, restore_unary};
use super::super::projection::{ProjectionContext, restore_projection};
use super::super::swiglu::restore_swiglu;
use super::cache_codec::{ActivationCacheError, CacheRecords, invocation_identities};
use super::graph::GraphDimensions;
use super::retained::{ParameterLeaf, RetainedGraph};
use super::{BurnGraphForwardResult, InitializedBurnEngine, RetainedForwardState, result};

#[path = "cache_restore/normalization.rs"]
mod normalization;

pub(crate) fn restore_activation_cache(
    engine: &mut InitializedBurnEngine,
    records: Vec<TensorRecord>,
) -> Result<(BurnGraphForwardResult, String), ActivationCacheError> {
    let dimensions = GraphDimensions::new(engine).map_err(|_| ActivationCacheError::Binding)?;
    let (records, batch) = CacheRecords::admit(engine, records)?;
    let values = records.prediction_values(engine.model_configuration.output_bias())?;
    let failures = engine.projection_context();
    let mut restore = Restorer {
        engine,
        records,
        dimensions,
        leaves: Vec::new(),
        failures,
    };
    let input = restore
        .matrix(
            "input_tensor",
            dimensions.input_width,
            DType::from(engine.compute_dtype()),
        )?
        .require_grad();
    let mut residual = restore.project(
        input.clone(),
        "input_projection",
        dimensions.model_width,
        dimensions.input_width,
    )?;
    for block in 0..dimensions.block_count {
        residual = restore.block(residual, &format!("blocks.{block:08}"))?;
    }
    let normalized = restore.normalization(
        residual,
        "final_normalization",
        "final_normalization.normalization_scale",
    )?;
    let prediction = restore.project(
        normalized,
        "output_projection",
        dimensions.output_width,
        dimensions.model_width,
    )?;
    let prediction = if engine.model_configuration.output_bias() {
        restore.output_bias(prediction)?
    } else {
        prediction
    };
    restore.records.require_empty()?;
    let graph = RetainedGraph::new(
        input,
        prediction,
        None,
        restore.leaves.into_boxed_slice(),
        restore.failures,
        None,
        None,
    );
    publish_restored(engine, graph, dimensions, batch, values)
}

fn publish_restored(
    engine: &mut InitializedBurnEngine,
    graph: RetainedGraph,
    dimensions: GraphDimensions,
    batch: String,
    values: Vec<f32>,
) -> Result<(BurnGraphForwardResult, String), ActivationCacheError> {
    let publication = result::publication(
        engine.parameter_registry.generation_id().clone(),
        batch.clone(),
        dimensions
            .output_shape()
            .map_err(|_| ActivationCacheError::Inventory)?,
        crate::graph_support::fusion_is_enabled(engine.uses_rocm_runtime()),
    );
    let cache = result::activation_cache(
        publication.clone(),
        invocation_identities(&engine.model_configuration).into_boxed_slice(),
    );
    let state = RetainedForwardState::new(graph, cache);
    state
        .validate(
            &engine.parameter_registry,
            dimensions,
            engine.model_configuration.output_bias(),
        )
        .map_err(|_| ActivationCacheError::Inventory)?;
    // All identity/inventory validation and registrations succeeded. Replace the prior authority
    // only here; any earlier refusal leaves it unchanged. Every invocation gets a fresh receipt.
    engine.forward_state = Some(state);
    Ok((
        BurnGraphForwardResult {
            publication,
            output_values: values,
            storage_data_type: if engine.compute_dtype() == burn::tensor::FloatDType::BF16 {
                kamerton_contracts::v1::ElementDataType::BFloat16
            } else {
                kamerton_contracts::v1::ElementDataType::Binary32
            },
        },
        batch,
    ))
}

struct Restorer<'engine> {
    engine: &'engine InitializedBurnEngine,
    records: CacheRecords,
    dimensions: GraphDimensions,
    leaves: Vec<ParameterLeaf>,
    failures: ProjectionContext,
}

impl Restorer<'_> {
    fn matrix(
        &mut self,
        name: &str,
        width: usize,
        dtype: DType,
    ) -> Result<Tensor<2>, ActivationCacheError> {
        self.records.take(
            name,
            [self.dimensions.batch_size, width],
            dtype,
            &self.engine.device,
        )
    }

    fn vector(
        &mut self,
        name: &str,
        width: usize,
        dtype: DType,
    ) -> Result<Tensor<1>, ActivationCacheError> {
        self.records.take(name, [width], dtype, &self.engine.device)
    }

    fn parameter_vector(
        &mut self,
        name: &str,
        width: usize,
    ) -> Result<Tensor<1>, ActivationCacheError> {
        let tensor = self
            .engine
            .parameter_registry
            .get(name)
            .and_then(|entry| entry.rank_one_tensor())
            .filter(|tensor| tensor.dims() == [width] && tensor.dtype() == DType::F32)
            .ok_or(ActivationCacheError::Inventory)?
            .clone()
            .require_grad();
        self.leaves
            .push(ParameterLeaf::rank_one(name.to_owned(), tensor.clone()));
        Ok(tensor)
    }

    fn project(
        &mut self,
        input: Tensor<2>,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Tensor<2>, ActivationCacheError> {
        let parameter = format!("{name}.weight");
        let weight = self
            .engine
            .parameter_registry
            .get(&parameter)
            .and_then(|entry| entry.rank_two_tensor())
            .filter(|tensor| tensor.dims() == [rows, columns] && tensor.dtype() == DType::F32)
            .ok_or(ActivationCacheError::Inventory)?
            .clone()
            .require_grad();
        self.leaves
            .push(ParameterLeaf::rank_two(parameter, weight.clone()));
        let compute = self.records.take(
            &format!("{name}.compute_weight"),
            [rows, columns],
            DType::from(self.engine.compute_dtype()),
            &self.engine.device,
        )?;
        let compute = restore_unary(weight, compute, UnaryKind::Cast).transpose();
        let output_dtype =
            if name == "output_projection" && self.engine.model_configuration.output_bias() {
                DType::F32
            } else {
                DType::from(self.engine.compute_dtype())
            };
        let output = self.matrix(name, rows, output_dtype)?;
        Ok(restore_projection(
            input,
            compute,
            output,
            self.failures.clone(),
        ))
    }

    fn block(
        &mut self,
        residual: Tensor<2>,
        prefix: &str,
    ) -> Result<Tensor<2>, ActivationCacheError> {
        let width = self.dimensions.model_width;
        let hidden = self.dimensions.intermediate_width;
        let normalized = self.normalization(
            residual.clone(),
            &format!("{prefix}.normalization"),
            &format!("{prefix}.normalization_scale"),
        )?;
        let up = self.project(
            normalized.clone(),
            &format!("{prefix}.up_projection"),
            hidden,
            width,
        )?;
        let gate = self.project(
            normalized,
            &format!("{prefix}.gate_projection"),
            hidden,
            width,
        )?;
        let activation = self.matrix(
            &format!("{prefix}.gated_activation"),
            hidden,
            DType::from(self.engine.compute_dtype()),
        )?;
        let activation = restore_swiglu(up, gate, activation);
        let down = self.project(
            activation,
            &format!("{prefix}.down_projection"),
            width,
            hidden,
        )?;
        let wide_residual =
            self.matrix(&format!("{prefix}.wide_residual_stream"), width, DType::F32)?;
        let wide_residual = restore_unary(residual, wide_residual, UnaryKind::Cast);
        let wide_down =
            self.matrix(&format!("{prefix}.wide_down_projection"), width, DType::F32)?;
        let wide_down = restore_unary(down, wide_down, UnaryKind::Cast);
        let wide_output =
            self.matrix(&format!("{prefix}.wide_residual_output"), width, DType::F32)?;
        let wide_output = restore_binary(wide_residual, wide_down, wide_output, BinaryKind::Add);
        let output = self.matrix(
            &format!("{prefix}.next_residual_stream"),
            width,
            DType::from(self.engine.compute_dtype()),
        )?;
        Ok(restore_unary(wide_output, output, UnaryKind::Cast))
    }

    fn output_bias(&mut self, projection: Tensor<2>) -> Result<Tensor<2>, ActivationCacheError> {
        let width = self.dimensions.output_width;
        let bias = self.parameter_vector("output_projection.bias", width)?;
        let _compute_bias = self.vector(
            "output_projection.compute_bias",
            width,
            DType::from(self.engine.compute_dtype()),
        )?;
        let wide_bias = self.vector("output_projection.compute_bias_wide", width, DType::F32)?;
        let wide_bias = restore_unary(bias, wide_bias, UnaryKind::ParameterRoundIn);
        let wide_projection =
            self.matrix("output_projection.wide_projection", width, DType::F32)?;
        let wide_projection = restore_unary(projection, wide_projection, UnaryKind::Cast);
        let wide_prediction =
            self.matrix("output_projection.wide_prediction", width, DType::F32)?;
        let wide_prediction = restore_binary(
            wide_projection,
            wide_bias.unsqueeze::<2>(),
            wide_prediction,
            BinaryKind::Add,
        );
        let prediction = self.matrix("output", width, DType::from(self.engine.compute_dtype()))?;
        Ok(restore_unary(wide_prediction, prediction, UnaryKind::Cast))
    }
}
