//! The graph's matrix multiplies through CubeCL's own matrix library.
//!
//! `cubek-matmul` uses an explicitly pinned strategy, never Auto. BF16 device operands are read
//! as stored with the library's matrix multiply-accumulate (MMA) strategy and an FP32 accumulator.
//! Strategy selection is not emitted-instruction, numerical or repeatability proof; those require
//! execution evidence for the actual route. The CPU test-only BF16 route uses FP32 copies.
//! The FP32 result is rounded to BF16 once, by the graph's existing store; this module never rounds.
//! FP32 operands use the library's register-tiled unit strategy: RDNA3 matrix units take no FP32
//! inputs. The rocWMMA (Cmma) strategies are not used: on this stack their BF16 operand type does
//! not match rocWMMA's (`src/rust/cubecl/LLVM-BUNDLE.md`).
//!
//! Each multiply's blueprint (tile, partition and stage sizes) is the library's own selection for
//! that problem on this device, fitted to the device's queried per-cube shared memory: while the
//! library's launch check refuses it for asking more than `max_shared_memory_size`, its stage, then
//! its partition, is halved. The selection depends only on the problem and the queried device
//! properties, with no measurement or autotuning involved.
//!
//! The graph stores BF16 values as their exact 16-bit encodings in `u16` buffers. The library reads
//! such a buffer through a BF16-typed view of the same bytes, without a copy or a conversion.

use cubecl::ir::DeviceProperties;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek::matmul::{
    definition::{
        AvailableVectorSizes, MatmulAvailabilityError, MatmulElems, MatmulGlobalElems,
        MatmulProblem, MatmulSetupError, MatmulVectorSizes,
    },
    launch::launch_ref,
    multi_level::{
        self, BatchMatmulRoutine,
        components::{stage::PartitionBuffering, tile::TileMatmulKind},
        definition::BatchMatmulBlueprint,
        routines::batch::{
            simple::{SimpleAlgorithm, SimpleArgs},
            simple_unit::{SimpleUnitAlgorithm, SimpleUnitSelectionArgs},
        },
    },
    routine::BlueprintStrategy,
    strategy::Strategy,
};
use cubek::std::InputBinding;

use crate::CubeClGraphError;

#[cfg(test)]
#[path = "library_matmul/when_library_blueprint_is_fitted_tests.rs"]
mod when_library_blueprint_is_fitted_tests;

#[cfg(all(test, feature = "hip"))]
#[path = "library_matmul/when_hip_matrix_units_are_used_tests.rs"]
mod when_hip_matrix_units_are_used_tests;

/// The name CubeCL gives its CPU test runtime (`Client::name`), which has no matrix units and
/// never serves a public route.
const CPU_TEST_RUNTIME: &str = "cpu";

/// One multiply operand: a stored row-major matrix, or the transposed view of one.
#[derive(Clone, Copy)]
pub(crate) enum MatrixOperand<'tensor> {
    /// The stored matrix as it is.
    Stored(&'tensor TensorHandle),
    /// The stored `[rows, columns]` matrix read as `[columns, rows]`, without a copy.
    Transposed(&'tensor TensorHandle),
}

/// The pinned library strategy one multiply ran with.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PinnedStrategy {
    /// BF16 operands on the matrix units: multi-level `SimpleCyclicMma`.
    MatrixUnits,
    /// Register-tiled multiply without matrix units: multi-level `SimpleUnit`.
    RegisterTiles,
}

impl PinnedStrategy {
    /// The route identity recorded in capability evidence: the selected library strategy, not
    /// emitted-instruction proof.
    pub(crate) const fn route(self) -> &'static str {
        match self {
            Self::MatrixUnits => "cubek_multilevel_simple_cyclic_mma",
            Self::RegisterTiles => "cubek_multilevel_simple_unit_non_matrix",
        }
    }
}

/// How one storage dtype's projections run on a device; capability evidence records it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProjectionRoute {
    /// The library reads the stored operands with this pinned strategy.
    AsStored(PinnedStrategy),
    /// CubeCL's CPU test runtime only: register-tiled multiplies of FP32 copies of BF16 operands.
    /// Its library kernels do not load BF16 correctly (they returned wrong values) and it lists no
    /// matrix units; it never serves a public route.
    Binary32Copies,
    /// BF16 refused: the device lists no BF16-to-FP32 matrix-unit configuration, and a BF16
    /// multiply never runs without matrix units unannounced.
    Refused,
}

/// The projection route for operands stored as `storage` on a device with these queried
/// properties. The graph's multiplies and its capability evidence both use this one decision.
pub(crate) fn projection_route(
    properties: &DeviceProperties,
    runtime_name: &str,
    storage: ElemType,
) -> ProjectionRoute {
    let Ok(operand) = logical_type(storage) else {
        return ProjectionRoute::Refused;
    };
    if operand != half::bf16::elem_type_native() {
        return ProjectionRoute::AsStored(PinnedStrategy::RegisterTiles);
    }
    let matrix_units = properties.features.matmul.mma.iter().any(|config| {
        config.a_type == operand
            && config.b_type == operand
            && config.cd_type == f32::elem_type_native()
    });
    if matrix_units {
        ProjectionRoute::AsStored(PinnedStrategy::MatrixUnits)
    } else if runtime_name == CPU_TEST_RUNTIME {
        ProjectionRoute::Binary32Copies
    } else {
        ProjectionRoute::Refused
    }
}

/// Whether the library reads operands of this storage type as stored on this device: `false`
/// only for BF16 on CubeCL's CPU test runtime, which multiplies FP32 copies instead.
///
/// # Errors
/// Refuses BF16 on any other device without BF16 matrix units ([`ProjectionRoute::Refused`]).
pub(crate) fn reads_stored(client: &Client, storage: ElemType) -> Result<bool, CubeClGraphError> {
    match projection_route(client.properties(), client.name(), storage) {
        ProjectionRoute::AsStored(_) => Ok(true),
        ProjectionRoute::Binary32Copies => Ok(false),
        ProjectionRoute::Refused => Err(no_matrix_units()),
    }
}

/// The pinned strategy for operands that the library reads as stored.
fn pinned_strategy(client: &Client, operand: ElemType) -> Result<PinnedStrategy, CubeClGraphError> {
    match projection_route(client.properties(), client.name(), operand) {
        ProjectionRoute::AsStored(strategy) => Ok(strategy),
        // FP32 copies are multiplied as FP32 operands, so a BF16 operand here has no route.
        ProjectionRoute::Binary32Copies | ProjectionRoute::Refused => Err(no_matrix_units()),
    }
}

fn no_matrix_units() -> CubeClGraphError {
    CubeClGraphError::Runtime {
        operation: "library matrix multiply",
        detail: "the device lists no BF16-to-FP32 matrix-unit configuration".into(),
    }
}

/// Runs `result = left x right` with the pinned strategy, accumulating in FP32.
///
/// `result` must be a fresh FP32 tensor of shape `[left rows, right columns]`; both operands
/// share one storage type. Returns the strategy that ran.
///
/// # Errors
/// Refuses mixed operand types, a non-FP32 result, an unpinned device, a blueprint that cannot fit
/// the device's shared memory, or a library setup failure.
pub(crate) fn multiply(
    client: &Client,
    left: MatrixOperand<'_>,
    right: MatrixOperand<'_>,
    result: &TensorHandle,
) -> Result<PinnedStrategy, CubeClGraphError> {
    let (left, right) = (view(left)?, view(right)?);
    if left.dtype != right.dtype || result.dtype != f32::elem_type_native() {
        return Err(CubeClGraphError::Runtime {
            operation: "library matrix multiply",
            detail: "operands must share one storage type and the result must be FP32".into(),
        });
    }
    let pinned = pinned_strategy(client, left.dtype)?;
    // FP32 output: from_globals keeps an FP32 accumulator and stores it without rounding.
    let mut elements = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: left.dtype,
        rhs: right.dtype,
        out: result.dtype,
    });
    let left = InputBinding::new(left.binding(), elements.lhs_global);
    let right = InputBinding::new(right.binding(), elements.rhs_global);
    let output = result.clone().binding();
    let strategy = fitted_strategy(client, pinned, &left, &right, &output, &elements)
        .map_err(library_error)?;
    launch_ref(&strategy, client, left, right, output, &mut elements).map_err(library_error)?;
    Ok(pinned)
}

/// The pinned strategy with its blueprint fitted to this device's queried shared memory.
///
/// The problem and vector sizes are derived exactly as the library's own launch derives them, so
/// the forced blueprint is the one the launch validates again.
fn fitted_strategy(
    client: &Client,
    pinned: PinnedStrategy,
    left: &InputBinding,
    right: &InputBinding,
    output: &TensorBinding,
    elements: &MatmulElems,
) -> Result<Strategy, MatmulSetupError> {
    let address_type = left
        .required_address_type()
        .max(right.required_address_type())
        .max(output.required_address_type(elements.acc_global.size()));
    let problem = MatmulProblem::from_shapes_and_strides(
        left.shape().clone(),
        right.shape().clone(),
        output.shape.clone(),
        left.data().strides.clone(),
        right.data().strides.clone(),
        output.strides.clone(),
        elements.as_global_elems(),
        address_type,
        left.scheme(),
        right.scheme(),
    )?;
    let vector_sizes = AvailableVectorSizes::from_type_sizes(
        client,
        left.data_elem_size(),
        right.data_elem_size(),
        elements.acc_global.size(),
    )
    .filter_lhs_with_tensor(&problem.lhs_strides, &problem.lhs_shape, problem.lhs_layout)
    .filter_rhs_with_tensor(&problem.rhs_strides, &problem.rhs_shape, problem.rhs_layout)
    .filter_out_with_tensor(&problem.out_strides, &problem.out_shape)
    .pick_max()?;
    Ok(Strategy::MultiLevel(match pinned {
        PinnedStrategy::MatrixUnits => {
            multi_level::Strategy::SimpleCyclicMma(BlueprintStrategy::Forced(fitted_blueprint::<
                SimpleAlgorithm,
            >(
                client,
                &problem,
                vector_sizes,
                SimpleArgs {
                    tile_matmul: TileMatmulKind::Mma,
                    multi_rows: false,
                },
            )?))
        }
        PinnedStrategy::RegisterTiles => {
            multi_level::Strategy::SimpleUnit(BlueprintStrategy::Forced(fitted_blueprint::<
                SimpleUnitAlgorithm,
            >(
                client,
                &problem,
                vector_sizes,
                SimpleUnitSelectionArgs::default(),
            )?))
        }
    }))
}

/// The routine's own blueprint for `problem`, halved until the library's launch check accepts its
/// shared memory against the device's queried per-cube limit.
///
/// # Errors
/// Returns the library's refusal when even a single-partition, single-tile stage does not fit, or
/// any other setup failure unchanged.
fn fitted_blueprint<Routine>(
    client: &Client,
    problem: &MatmulProblem,
    vector_sizes: MatmulVectorSizes,
    selection: Routine::Strategy,
) -> Result<BatchMatmulBlueprint, MatmulSetupError>
where
    Routine: BatchMatmulRoutine<(), Blueprint = BatchMatmulBlueprint>,
{
    let settings = Routine::device_settings(client, vector_sizes);
    let mut blueprint =
        Routine::expand_blueprint(problem, &settings, &BlueprintStrategy::Inferred(selection))?
            .blueprint;
    loop {
        let expanded = Routine::expand_blueprint(
            problem,
            &settings,
            &BlueprintStrategy::Forced(blueprint.clone()),
        )?;
        match Routine::prepare(problem, &settings, expanded) {
            Ok(_) => return Ok(blueprint),
            Err(MatmulSetupError::Unavailable(MatmulAvailabilityError::SharedMemoryTooBig {
                requested,
                available,
            })) => {
                blueprint = halved(&blueprint, problem, Routine::num_stages().stage_buffering())
                    .ok_or(MatmulSetupError::Unavailable(
                        MatmulAvailabilityError::SharedMemoryTooBig {
                            requested,
                            available,
                        },
                    ))?;
            }
            Err(refusal) => return Err(refusal),
        }
    }
}

/// The blueprint with the larger side of its stage halved or, once the stage is one partition,
/// the largest side of its partition; `None` once both are a single tile.
///
/// Tile sizes stay: they follow the vector width and the matrix-unit instruction. Shared-memory
/// swizzling is dropped because the selector sized it for the larger stage; bounds checks and
/// partition buffering are re-derived for the smaller tiling.
fn halved(
    blueprint: &BatchMatmulBlueprint,
    problem: &MatmulProblem,
    stage_buffering: u32,
) -> Option<BatchMatmulBlueprint> {
    let mut tiling = blueprint.tiling_scheme;
    // The upstream fields m/n/k mean output rows/output columns/shared dimension.
    // Preserve its stage-first, then partition tie order while fitting the same problem.
    let stage = &mut tiling.stage_size;
    let partition = &mut tiling.partition_size;
    if stage.m.max(stage.n) > 1 {
        if stage.m >= stage.n {
            stage.m /= 2;
        } else {
            stage.n /= 2;
        }
    } else if partition.m.max(partition.n).max(partition.k) > 1 {
        let largest = partition.m.max(partition.n).max(partition.k);
        if partition.m == largest {
            partition.m /= 2;
        } else if partition.n == largest {
            partition.n /= 2;
        } else {
            partition.k /= 2;
        }
    } else {
        return None;
    }
    let buffering = if tiling.tiles_per_stage_partition_along_n() > 1 {
        blueprint.partition_buffering
    } else {
        PartitionBuffering::Single
    };
    Some(
        BatchMatmulBlueprint::builder(blueprint.tile_matmul, tiling, blueprint.plane_dim, problem)
            .hypercube_blueprint(blueprint.hypercube_blueprint.clone())
            .partition_buffering(buffering)
            .stage_buffering(stage_buffering)
            .loading_precompute_strategy(blueprint.loading_precompute_strategy)
            .reader_mode(blueprint.reader_mode)
            .load_specialization_config(blueprint.load_flows)
            .build(),
    )
}

/// The library's refusal as a graph runtime error.
fn library_error(error: MatmulSetupError) -> CubeClGraphError {
    CubeClGraphError::Runtime {
        operation: "library matrix multiply",
        detail: format!("{error:?}"),
    }
}

/// The library's view of one operand: its logical type, and transposed when asked, over the same
/// bytes.
fn view(operand: MatrixOperand<'_>) -> Result<TensorHandle, CubeClGraphError> {
    let (tensor, transposed) = match operand {
        MatrixOperand::Stored(tensor) => (tensor, false),
        MatrixOperand::Transposed(tensor) => (tensor, true),
    };
    let (shape, strides) = (tensor.shape(), tensor.strides());
    let (shape, strides) = if transposed {
        (vec![shape[1], shape[0]], vec![strides[1], strides[0]])
    } else {
        (shape.to_vec(), strides.to_vec())
    };
    Ok(TensorHandle::new(
        tensor.handle.clone(),
        shape,
        strides,
        logical_type(tensor.dtype)?,
    ))
}

/// The value type a graph tensor holds: FP32 and BF16 as themselves, a `u16` buffer as BF16
/// encodings.
fn logical_type(stored: ElemType) -> Result<ElemType, CubeClGraphError> {
    if stored == f32::elem_type_native() || stored == half::bf16::elem_type_native() {
        Ok(stored)
    } else if stored == u16::elem_type_native() {
        Ok(half::bf16::elem_type_native())
    } else {
        Err(CubeClGraphError::Runtime {
            operation: "library matrix multiply",
            detail: format!("graph storage type {stored} has no matrix-multiply route"),
        })
    }
}
