//! Resident complete-graph construction over rust_burn's shared Burn primitives.

use burn::tensor::{Bool, DType, Tensor};
use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::TensorShape;

use crate::BurnGraphError;

use super::super::projection::{ProjectionContext, project_with_dtype};
use super::super::rms_norm_training::build_stored_rms_norm_graph_with_prepared_scale;
use super::super::{BurnParameterLookupError, BurnParameterRegistry, InitializedBurnEngine};
use super::BurnGraphForwardError;
use super::retained::{ParameterLeaf, RetainedGraph};
use crate::engine::cached_primitives::PreparedVector;

#[path = "graph/block.rs"]
mod block;
#[cfg(test)]
#[path = "graph/when_tracking_is_selected_tests.rs"]
mod when_tracking_is_selected_tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::engine) struct GraphDimensions {
    pub(in crate::engine) batch_size: usize,
    pub(in crate::engine) input_width: usize,
    pub(in crate::engine) model_width: usize,
    pub(in crate::engine) intermediate_width: usize,
    pub(in crate::engine) block_count: usize,
    pub(in crate::engine) output_width: usize,
}

impl GraphDimensions {
    pub(in crate::engine) fn new(
        engine: &InitializedBurnEngine,
    ) -> Result<Self, BurnGraphForwardError> {
        let model = engine.model_configuration;
        Ok(Self {
            batch_size: dimension(engine.require_workload()?.batch_size())?,
            input_width: dimension(model.input_width())?,
            model_width: dimension(model.model_width())?,
            intermediate_width: dimension(model.intermediate_width())?,
            block_count: dimension(model.block_count())?,
            output_width: dimension(model.output_width())?,
        })
    }

    pub(in crate::engine) fn input_count(self) -> Result<usize, BurnGraphForwardError> {
        self.batch_size
            .checked_mul(self.input_width)
            .ok_or(BurnGraphForwardError::RetainedStateMismatch)
    }

    pub(super) fn output_count(self) -> Result<usize, BurnGraphForwardError> {
        self.batch_size
            .checked_mul(self.output_width)
            .ok_or(BurnGraphForwardError::RetainedStateMismatch)
    }

    pub(super) fn output_shape(self) -> Result<TensorShape, BurnGraphForwardError> {
        TensorShape::new(&[
            u64::try_from(self.batch_size)
                .map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)?,
            u64::try_from(self.output_width)
                .map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)?,
        ])
        .map_err(|source| BurnGraphForwardError::ResultShape { source })
    }

    pub(super) fn logical_cache_record_count(
        self,
        output_bias: bool,
    ) -> Result<usize, BurnGraphForwardError> {
        self.block_count
            .checked_mul(3)
            .and_then(|count| count.checked_add(1))
            .and_then(|count| count.checked_add(usize::from(output_bias)))
            .ok_or(BurnGraphForwardError::RetainedStateMismatch)
    }
}

#[derive(Debug)]
pub(super) struct GraphCandidate {
    pub(super) retained: RetainedGraph,
    /// Whether the statistics of each row are finite in every normalization of the pass.
    pub(super) finite_rows: Tensor<2, Bool>,
    pub(super) cache_invocations: Box<[String]>,
}

impl GraphCandidate {
    pub(super) fn prediction(&self) -> &Tensor<2> {
        self.retained.prediction()
    }

    pub(in crate::engine) const fn matmul_failures(&self) -> &ProjectionContext {
        self.retained.matmul_failures()
    }

    pub(super) fn validate(
        &self,
        parameters: &BurnParameterRegistry,
        dimensions: GraphDimensions,
        output_bias: bool,
    ) -> Result<(), BurnGraphForwardError> {
        self.retained.validate(parameters, dimensions)?;
        if self.cache_invocations.len() != dimensions.logical_cache_record_count(output_bias)? {
            return Err(BurnGraphForwardError::RetainedStateMismatch);
        }
        Ok(())
    }
}

struct GraphBuilder<'engine> {
    engine: &'engine InitializedBurnEngine,
    parameter_leaves: Vec<ParameterLeaf>,
    cache_invocations: Vec<String>,
    matmul_failures: ProjectionContext,
    retain_autodiff: bool,
    diagnostic_blocks: Option<Vec<super::super::diagnostic_tape::DiagnosticBlockTape>>,
    cache_tape: Option<super::super::activation_cache_tape::CacheTape>,
}

impl<'engine> GraphBuilder<'engine> {
    fn new(
        engine: &'engine InitializedBurnEngine,
        retain_autodiff: bool,
        retain_diagnostics: bool,
        retain_cache: bool,
    ) -> Result<Self, BurnGraphForwardError> {
        let mut parameter_leaves = Vec::new();
        parameter_leaves
            .try_reserve_exact(engine.parameter_registry.len())
            .map_err(|_error| BurnGraphForwardError::AllocationFailed)?;
        let mut cache_invocations = Vec::new();
        cache_invocations
            .try_reserve_exact(
                GraphDimensions::new(engine)?
                    .logical_cache_record_count(engine.model_configuration.output_bias())?,
            )
            .map_err(|_error| BurnGraphForwardError::AllocationFailed)?;
        let diagnostic_blocks = if retain_diagnostics {
            let mut blocks = Vec::new();
            blocks
                .try_reserve_exact(GraphDimensions::new(engine)?.block_count)
                .map_err(|_| BurnGraphForwardError::AllocationFailed)?;
            Some(blocks)
        } else {
            None
        };
        Ok(Self {
            engine,
            parameter_leaves,
            cache_invocations,
            matmul_failures: engine.projection_context(),
            retain_autodiff,
            diagnostic_blocks,
            cache_tape: retain_cache.then(super::super::activation_cache_tape::CacheTape::default),
        })
    }

    fn rank_one(
        &mut self,
        canonical_name: &str,
        expected: [usize; 1],
    ) -> Result<Tensor<1>, BurnGraphForwardError> {
        let tensor = self.validated_parameter(
            canonical_name,
            expected,
            super::super::BurnParameterRegistryEntry::rank_one_tensor,
        )?;
        self.parameter_leaves.push(ParameterLeaf::rank_one(
            copy_text(canonical_name)?,
            tensor.clone(),
        ));
        Ok(tensor)
    }

    fn rank_two(
        &mut self,
        canonical_name: &str,
        expected: [usize; 2],
    ) -> Result<Tensor<2>, BurnGraphForwardError> {
        let tensor = self.validated_parameter(
            canonical_name,
            expected,
            super::super::BurnParameterRegistryEntry::rank_two_tensor,
        )?;
        self.parameter_leaves.push(ParameterLeaf::rank_two(
            copy_text(canonical_name)?,
            tensor.clone(),
        ));
        Ok(tensor)
    }

    fn validated_parameter<const RANK: usize>(
        &self,
        canonical_name: &str,
        expected: [usize; RANK],
        extract: fn(&super::super::BurnParameterRegistryEntry) -> Option<&Tensor<RANK>>,
    ) -> Result<Tensor<RANK>, BurnGraphForwardError> {
        let entry = self
            .engine
            .parameter_registry
            .get(canonical_name)
            .ok_or_else(|| BurnParameterLookupError::Unavailable {
                canonical_name: canonical_name.to_owned(),
            })?;
        let tensor = extract(entry).ok_or_else(|| BurnParameterLookupError::RankMismatch {
            canonical_name: canonical_name.to_owned(),
        })?;
        require_parameter(canonical_name, tensor.dtype(), &expected, tensor.dims())?;
        Ok(tracking(tensor.clone(), self.retain_autodiff))
    }

    fn record(&mut self, invocation_identity: &str) -> Result<(), BurnGraphForwardError> {
        self.cache_invocations.push(copy_text(invocation_identity)?);
        Ok(())
    }

    fn project(
        &mut self,
        input: Tensor<2>,
        weight: Tensor<2>,
        name: &str,
    ) -> Result<Tensor<2>, BurnGraphForwardError> {
        let matrix = if let Some(prepared) = &self.engine.prediction_parameters {
            prepared.matrix(&format!("{name}.weight"))?
        } else {
            crate::engine::cached_primitives::matrix_round_in(weight, self.engine.compute_dtype())
        };
        // The biased affine head has no stored pre-bias matrix output.
        let output_dtype =
            if name == "output_projection" && self.engine.model_configuration.output_bias() {
                DType::F32
            } else {
                DType::from(self.engine.compute_dtype())
            };
        let output = project_with_dtype(
            input,
            matrix.projection_operand,
            self.matmul_failures.clone(),
            output_dtype,
        );
        if let Some(cache) = &mut self.cache_tape {
            cache.matrix(&format!("{name}.compute_weight"), &matrix.stored);
            cache.matrix(name, &output);
        }
        Ok(output)
    }

    fn prepared_vector(&self, name: &str) -> Result<Option<PreparedVector>, BurnGraphForwardError> {
        self.engine
            .prediction_parameters
            .as_ref()
            .map(|prepared| prepared.vector(name))
            .transpose()
    }

    fn prediction(
        &mut self,
        projection: Tensor<2>,
        dimensions: GraphDimensions,
    ) -> Result<Tensor<2>, BurnGraphForwardError> {
        // Biased head: store(FP32 projection + widen(store(master bias))); no extra matrix store.
        let output_bias = self.engine.model_configuration.output_bias();
        let prediction = if output_bias {
            let bias = self.rank_one("output_projection.bias", [dimensions.output_width])?;
            self.record("output_projection")?;
            let wide_projection = projection;
            let PreparedVector {
                stored: compute_bias,
                wide: wide_bias,
            } = self
                .prepared_vector("output_projection.bias")?
                .unwrap_or_else(|| {
                    crate::engine::cached_primitives::parameter_round_in(
                        bias,
                        self.engine.compute_dtype(),
                    )
                });
            let wide_prediction = wide_projection.clone() + wide_bias.clone().unsqueeze::<2>();
            let prediction = wide_prediction.clone().cast(self.engine.compute_dtype());
            if let Some(cache) = &mut self.cache_tape {
                cache.vector("output_projection.compute_bias", &compute_bias);
                cache.vector("output_projection.compute_bias_wide", &wide_bias);
                cache.matrix("output_projection.wide_projection", &wide_projection);
                cache.matrix("output_projection.wide_prediction", &wide_prediction);
            }
            prediction
        } else {
            projection
        };
        if output_bias && let Some(cache) = &mut self.cache_tape {
            cache.matrix("output", &prediction);
        }
        Ok(prediction)
    }

    fn finish(
        self,
        input: Tensor<2>,
        prediction: Tensor<2>,
        finite_rows: Tensor<2, Bool>,
        final_activation: Option<Tensor<2>>,
    ) -> GraphCandidate {
        let diagnostic_tape =
            self.diagnostic_blocks
                .zip(final_activation)
                .map(
                    |(blocks, final_activation)| super::super::diagnostic_tape::DiagnosticTape {
                        blocks: blocks.into_boxed_slice(),
                        final_activation,
                    },
                );
        GraphCandidate {
            retained: RetainedGraph::new(
                input,
                prediction,
                Some(finite_rows.clone()),
                self.parameter_leaves.into_boxed_slice(),
                self.matmul_failures,
                diagnostic_tape,
                self.cache_tape,
            ),
            finite_rows,
            cache_invocations: self.cache_invocations.into_boxed_slice(),
        }
    }
}

pub(super) fn build(
    engine: &InitializedBurnEngine,
    input_values: &[f32],
    dimensions: GraphDimensions,
    retain_autodiff: bool,
    retain_diagnostics: bool,
    retain_cache: bool,
) -> Result<GraphCandidate, BurnGraphForwardError> {
    let model = engine.model_configuration;
    let mut graph = GraphBuilder::new(engine, retain_autodiff, retain_diagnostics, retain_cache)?;
    let input_weight = graph.rank_two(
        "input_projection.weight",
        [dimensions.model_width, dimensions.input_width],
    )?;
    let device = input_weight.device();
    if !device.supports_dtype(engine.compute_dtype()) {
        return Err(
            super::super::rms_norm_training::BurnRmsNormTrainingError::BFloat16Unavailable.into(),
        );
    }
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let input = tracking(
        Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                input_values.to_vec(),
                [dimensions.batch_size, dimensions.input_width],
            ),
            (&device, DType::F32),
        )
        .cast(engine.compute_dtype()),
        retain_autodiff,
    );
    if let Some(cache) = &mut graph.cache_tape {
        cache.matrix("input_tensor", &input);
    }
    let mut residual_stream = graph.project(input.clone(), input_weight, "input_projection")?;
    let rms_epsilon = rms_epsilon(model)?;
    for block_number in 0..dimensions.block_count {
        residual_stream = block::execute_block(
            &mut graph,
            residual_stream,
            block_number,
            dimensions,
            rms_epsilon,
        )?;
    }
    let final_scale = graph.rank_one(
        "final_normalization.normalization_scale",
        [dimensions.model_width],
    )?;
    let final_normalization = build_stored_rms_norm_graph_with_prepared_scale(
        residual_stream,
        final_scale,
        rms_epsilon,
        crate::engine::rms_norm_training::RmsPreparation {
            scale: graph.prepared_vector("final_normalization.normalization_scale")?,
            cache: graph.cache_tape.as_mut(),
            prefix: "final_normalization",
        },
    );
    // The inverse of an infinite root is zero, so a finite row whose squares overflow leaves a
    // normalization as zeros. The block, which has no biases, then adds nothing to that row. It
    // arrives here as it was and overflows again, so this one comparison covers every block.
    let finite_rows = final_normalization.finite_rows();
    graph.record("final_normalization")?;
    let final_activation = retain_diagnostics.then(|| final_normalization.normalized.clone());
    let output_weight = graph.rank_two(
        "output_projection.weight",
        [dimensions.output_width, dimensions.model_width],
    )?;
    let projection = graph.project(
        final_normalization.normalized,
        output_weight,
        "output_projection",
    )?;
    let prediction = graph.prediction(projection, dimensions)?;
    Ok(graph.finish(input, prediction, finite_rows, final_activation))
}

fn require_parameter<const RANK: usize>(
    canonical_name: &str,
    observed_data_type: DType,
    expected: &[usize; RANK],
    actual: [usize; RANK],
) -> Result<(), BurnGraphForwardError> {
    if observed_data_type != DType::F32 {
        return Err(BurnParameterLookupError::DataTypeMismatch {
            canonical_name: canonical_name.to_owned(),
            observed: format!("{observed_data_type:?}"),
        }
        .into());
    }
    if actual != *expected {
        return Err(BurnParameterLookupError::ShapeMismatch {
            canonical_name: canonical_name.to_owned(),
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        }
        .into());
    }
    Ok(())
}

fn copy_text(value: &str) -> Result<String, BurnGraphForwardError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnGraphForwardError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}

fn dimension(value: i32) -> Result<usize, BurnGraphForwardError> {
    usize::try_from(value).map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)
}

fn tracking<const RANK: usize>(tensor: Tensor<RANK>, retain_autodiff: bool) -> Tensor<RANK> {
    if retain_autodiff {
        tensor.require_grad()
    } else {
        tensor.without_autodiff()
    }
}

fn rms_epsilon(model: ModelConfiguration) -> Result<f32, BurnGraphForwardError> {
    let value = model.rms_epsilon() as f32;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(BurnGraphError::InvalidRmsEpsilon {
            value_bits: value.to_bits(),
        }
        .into())
    }
}
