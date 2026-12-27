//! Resident gradient retention and explicit public inspection for rust_burn graph reverse.

use burn::tensor::{Bool, DType, Element, Gradients, Tensor, TensorData, Transaction, bf16};
use kamerton_contracts::v1::{TensorShape, is_valid_execution_identifier};
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::super::graph_forward::graph::GraphDimensions;
use super::super::graph_forward::retained::{RankedTensor, RetainedGraph};
use super::super::projection::ProjectionContext;
use super::super::{BurnParameterRegistry, InitializedBurnEngine};
use super::result::{BurnGradientRegistry, BurnGradientRegistryEntry, BurnGraphBackwardResult};
use super::{BurnGraphBackwardError, loss::LossGraph};

struct ResidentGradient {
    canonical_name: String,
    shape: TensorShape,
    tensor: RankedTensor,
}

pub(crate) struct ResidentBurnGradientRegistry {
    entries: Box<[ResidentGradient]>,
    configuration_sha256: String,
    batch_identity: String,
    source_parameter_generation_id: super::super::BurnParameterGenerationId,
    pub(super) pass_finite: Option<Tensor<1, Bool>>,
}

/// Runtime-specific immutable tensor view borrowed by the rust_burn optimizer adapter.
///
/// The engine owns this read-only registry interface. The consumer adapter implements its
/// optimizer's metadata port; the engine never imports that sibling's implementation or types.
pub(crate) trait BurnResidentGradientSource {
    fn source_configuration_sha256(&self) -> &str;
    fn source_batch_identity(&self) -> &str;
    fn source_generation_sha256(&self) -> &str;
    fn resident_gradient_count(&self) -> u64;
    fn resident_descriptor(
        &self,
        index: u64,
    ) -> Result<(String, TensorShape), BurnGradientSourceError>;
    fn resident_tensor(&self, index: usize) -> Option<&RankedTensor>;
    /// Whether the forward pass of these gradients met only finite values; imported gradients have
    /// no such pass.
    fn resident_pass_finite(&self) -> Option<Tensor<1, Bool>> {
        None
    }
}

pub(crate) enum BurnGradientSourceError {
    IndexOutOfRange,
    AllocationFailed,
}

pub(in crate::engine) struct ResidentBackwardTerminal {
    pub(super) input_gradient: Tensor<2>,
    pub(super) gradient_registry: ResidentBurnGradientRegistry,
    pub(super) matmul_failures: ProjectionContext,
}

macro_rules! impl_burn_resident_gradient_source {
    ($registry:ty) => {
        impl BurnResidentGradientSource for $registry {
            fn resident_pass_finite(&self) -> Option<Tensor<1, Bool>> {
                self.pass_finite.clone()
            }

            fn source_configuration_sha256(&self) -> &str {
                &self.configuration_sha256
            }

            fn source_batch_identity(&self) -> &str {
                &self.batch_identity
            }

            fn source_generation_sha256(&self) -> &str {
                self.source_parameter_generation_id.as_str()
            }

            fn resident_gradient_count(&self) -> u64 {
                self.entries.len() as u64
            }

            fn resident_descriptor(
                &self,
                index: u64,
            ) -> Result<(String, TensorShape), BurnGradientSourceError> {
                let index = usize::try_from(index)
                    .map_err(|_error| BurnGradientSourceError::IndexOutOfRange)?;
                let entry = self
                    .entries
                    .get(index)
                    .ok_or(BurnGradientSourceError::IndexOutOfRange)?;
                Ok((
                    copy_gradient_text(&entry.canonical_name)?,
                    entry.shape.clone(),
                ))
            }

            fn resident_tensor(&self, index: usize) -> Option<&RankedTensor> {
                self.entries.get(index).map(|entry| &entry.tensor)
            }
        }
    };
}

impl_burn_resident_gradient_source!(ResidentBurnGradientRegistry);
impl_burn_resident_gradient_source!(BurnGradientRegistry);

// source-exception: rules=SOURCE_COMPLEXITY; reason=Single cohesive gradient-authority validator checks lineage headers and every descriptor identity together before optimizer consumption; owner=Rust family
fn validate_gradient_authority(
    source: &(impl BurnResidentGradientSource + ?Sized),
    parameters: &BurnParameterRegistry,
    configuration_sha256: &str,
    batch_identity: &str,
) -> Result<(), BurnGraphBackwardError> {
    if !is_lowercase_sha256_hex(source.source_configuration_sha256())
        || !is_lowercase_sha256_hex(source.source_generation_sha256())
        || !is_valid_execution_identifier(source.source_batch_identity())
        || source.source_configuration_sha256() != configuration_sha256
        || source.source_batch_identity() != batch_identity
        || source.source_generation_sha256() != parameters.generation_id().as_str()
        || source.resident_gradient_count() != parameters.len() as u64
    {
        return Err(BurnGraphBackwardError::RetainedStateMismatch);
    }
    for (index, parameter) in parameters.entries().iter().enumerate() {
        let index =
            u64::try_from(index).map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?;
        let descriptor = source
            .resident_descriptor(index)
            .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?;
        if descriptor.0 != parameter.canonical_name() || &descriptor.1 != parameter.shape() {
            return Err(BurnGraphBackwardError::RetainedStateMismatch);
        }
    }
    Ok(())
}

pub(in crate::engine) fn retain(
    engine: &InitializedBurnEngine,
    graph: RetainedGraph,
    gradients: &Gradients,
    dimensions: GraphDimensions,
    batch_identity: &str,
) -> Result<ResidentBackwardTerminal, BurnGraphBackwardError> {
    let matmul_failures = graph.matmul_failures().clone();
    let input_gradient = graph
        .input()
        .grad(gradients)
        .ok_or(BurnGraphBackwardError::MissingInputGradient)?
        .without_autodiff();
    require_tensor(
        "input_gradient",
        input_gradient.dtype(),
        &input_gradient.dims(),
        DType::from(engine.compute_dtype()),
        &[dimensions.batch_size, dimensions.input_width],
    )?;
    let gradient_registry = parameter_gradients(
        &graph,
        gradients,
        &engine.parameter_registry,
        engine.configuration_sha256(),
        batch_identity,
    )?;
    validate_gradient_authority(
        &gradient_registry,
        &engine.parameter_registry,
        engine.configuration_sha256(),
        batch_identity,
    )?;
    Ok(ResidentBackwardTerminal {
        input_gradient,
        gradient_registry,
        matmul_failures,
    })
}

pub(in crate::engine) fn publish_inspection(
    loss_graph: LossGraph,
    terminal: ResidentBackwardTerminal,
    dimensions: GraphDimensions,
) -> Result<BurnGraphBackwardResult, BurnGraphBackwardError> {
    let expected_count = terminal
        .gradient_registry
        .entries
        .len()
        .checked_add(2)
        .ok_or(BurnGraphBackwardError::AllocationFailed)?;
    let mut transaction = Transaction::default()
        .register(loss_graph.loss.clone().without_autodiff())
        .register(terminal.input_gradient.clone());
    for gradient in &terminal.gradient_registry.entries {
        transaction = gradient.tensor.register(transaction);
    }
    let boundary = transaction.try_execute();
    if let Some(detail) = terminal.matmul_failures.detail() {
        return Err(BurnGraphBackwardError::MatmulSetup { detail });
    }
    let boundary = boundary.map_err(|error| BurnGraphBackwardError::BoundaryTransaction {
        detail: format!("{error:?}"),
    })?;
    let actual_count = boundary.len();
    if actual_count != expected_count {
        return Err(BurnGraphBackwardError::BoundaryTensorCountMismatch {
            expected: expected_count,
            actual: actual_count,
        });
    }
    assemble_result(
        dimensions,
        loss_graph.identity,
        terminal.input_gradient,
        terminal.gradient_registry,
        boundary,
    )
}

fn parameter_gradients(
    graph: &RetainedGraph,
    gradients: &Gradients,
    parameters: &BurnParameterRegistry,
    configuration_sha256: &str,
    batch_identity: &str,
) -> Result<ResidentBurnGradientRegistry, BurnGraphBackwardError> {
    if graph.parameter_leaves().len() != parameters.len() {
        return Err(BurnGraphBackwardError::RetainedStateMismatch);
    }
    let mut pending = Vec::new();
    pending
        .try_reserve_exact(parameters.len())
        .map_err(|_error| BurnGraphBackwardError::AllocationFailed)?;
    for (leaf, parameter) in graph.parameter_leaves().iter().zip(parameters.entries()) {
        if leaf.canonical_name() != parameter.canonical_name() {
            return Err(BurnGraphBackwardError::RetainedStateMismatch);
        }
        let tensor = leaf.gradient(gradients).ok_or_else(|| {
            BurnGraphBackwardError::MissingParameterGradient {
                canonical_name: parameter.canonical_name().to_owned(),
            }
        })?;
        let expected = host_dimensions(parameter.shape())?;
        let actual = tensor.dimensions();
        require_tensor(
            parameter.canonical_name(),
            tensor.data_type(),
            &actual,
            DType::F32,
            &expected,
        )?;
        pending.push(ResidentGradient {
            canonical_name: copy_text(parameter.canonical_name())?,
            shape: parameter.shape().clone(),
            tensor: tensor.without_tape(),
        });
    }
    Ok(ResidentBurnGradientRegistry {
        pass_finite: None,
        entries: pending.into_boxed_slice(),
        configuration_sha256: copy_text(configuration_sha256)?,
        batch_identity: copy_text(batch_identity)?,
        source_parameter_generation_id: parameters.generation_id().clone(),
    })
}

fn assemble_result(
    dimensions: GraphDimensions,
    loss_identity: &str,
    input_tensor: Tensor<2>,
    resident: ResidentBurnGradientRegistry,
    boundary: Vec<TensorData>,
) -> Result<BurnGraphBackwardResult, BurnGraphBackwardError> {
    let mut data = boundary.into_iter();
    let loss = read_binary32(next_data(&mut data)?, loss_identity, 1)?[0];
    let input_data = next_data(&mut data)?;
    let expected = dimensions
        .input_count()
        .map_err(|_| BurnGraphBackwardError::RetainedStateMismatch)?;
    let input_values = if input_tensor.dtype() == DType::BF16 {
        read_bfloat16(input_data, "input_gradient", expected)?
            .into_iter()
            .map(bf16::to_f32)
            .collect()
    } else {
        read_binary32(input_data, "input_gradient", expected)?
    };
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(resident.entries.len())
        .map_err(|_error| BurnGraphBackwardError::AllocationFailed)?;
    for gradient in resident.entries {
        let expected = usize::try_from(gradient.shape.element_count())
            .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?;
        let values = read_binary32(next_data(&mut data)?, &gradient.canonical_name, expected)?;
        entries.push(BurnGradientRegistryEntry {
            canonical_name: gradient.canonical_name,
            shape: gradient.shape,
            values: values.into_boxed_slice(),
            tensor: gradient.tensor,
        });
    }
    if data.next().is_some() {
        return Err(BurnGraphBackwardError::RetainedStateMismatch);
    }
    Ok(BurnGraphBackwardResult {
        loss,
        source_forward_publication: None,
        input_shape: TensorShape::new(&[
            u64::try_from(dimensions.batch_size)
                .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?,
            u64::try_from(dimensions.input_width)
                .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?,
        ])
        .map_err(|_source| BurnGraphBackwardError::RetainedStateMismatch)?,
        input_values: input_values.into_boxed_slice(),
        input_tensor,
        gradient_registry: BurnGradientRegistry {
            pass_finite: resident.pass_finite,
            entries: entries.into_boxed_slice(),
            configuration_sha256: resident.configuration_sha256,
            batch_identity: resident.batch_identity,
            source_parameter_generation_id: resident.source_parameter_generation_id,
        },
    })
}

fn copy_gradient_text(value: &str) -> Result<String, BurnGradientSourceError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnGradientSourceError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}

fn next_data(
    data: &mut impl Iterator<Item = TensorData>,
) -> Result<TensorData, BurnGraphBackwardError> {
    data.next()
        .ok_or(BurnGraphBackwardError::RetainedStateMismatch)
}

pub(super) fn read_binary32(
    data: TensorData,
    identity: &str,
    expected: usize,
) -> Result<Vec<f32>, BurnGraphBackwardError> {
    read_finite_values(data, identity, expected, f32::is_finite)
}

fn read_bfloat16(
    data: TensorData,
    identity: &str,
    expected: usize,
) -> Result<Vec<bf16>, BurnGraphBackwardError> {
    read_finite_values(data, identity, expected, bf16::is_finite)
}

fn read_finite_values<T: Element + Copy>(
    data: TensorData,
    identity: &str,
    expected: usize,
    is_finite: impl Fn(T) -> bool,
) -> Result<Vec<T>, BurnGraphBackwardError> {
    let values =
        data.as_slice::<T>()
            .map_err(|error| BurnGraphBackwardError::BoundaryTensorRead {
                identity: identity.to_owned(),
                detail: format!("{error:?}"),
            })?;
    validate_count(identity, expected, values.len())?;
    if let Some(index) = values.iter().position(|&value| !is_finite(value)) {
        return Err(BurnGraphBackwardError::NonFiniteBoundaryValue {
            identity: identity.to_owned(),
            index,
        });
    }
    Ok(values.to_vec())
}

fn validate_count(
    identity: &str,
    expected: usize,
    actual: usize,
) -> Result<(), BurnGraphBackwardError> {
    if actual != expected {
        return Err(BurnGraphBackwardError::BoundaryElementCountMismatch {
            identity: identity.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

fn require_tensor(
    identity: &str,
    observed_data_type: DType,
    actual: &[usize],
    expected_data_type: DType,
    expected: &[usize],
) -> Result<(), BurnGraphBackwardError> {
    if observed_data_type != expected_data_type {
        return Err(BurnGraphBackwardError::GradientDataTypeMismatch {
            identity: identity.to_owned(),
            observed: format!("{observed_data_type:?}"),
            expected: if expected_data_type == DType::BF16 {
                "bf16"
            } else {
                "fp32"
            },
        });
    }
    if actual != expected {
        return Err(BurnGraphBackwardError::GradientShapeMismatch {
            identity: identity.to_owned(),
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

fn host_dimensions(shape: &TensorShape) -> Result<Vec<usize>, BurnGraphBackwardError> {
    shape
        .dimensions()
        .iter()
        .copied()
        .map(|dimension| {
            usize::try_from(dimension)
                .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)
        })
        .collect()
}

fn copy_text(value: &str) -> Result<String, BurnGraphBackwardError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnGraphBackwardError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
