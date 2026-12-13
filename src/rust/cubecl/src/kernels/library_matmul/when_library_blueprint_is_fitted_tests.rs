//! Blueprint fitting to the queried shared memory, and the one projection-route decision.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use cubecl::ir::features::MmaConfig;
use cubecl::ir::{AddressType, ElemType, FloatKind};
use cubek::matmul::definition::{MatmulGlobalElems, MatmulProblem};
use cubek::matmul::multi_level::{PartitionSize, StageSize, TileSize, definition::TilingScheme};

use super::*;
use crate::CubeClGraphStage;
use crate::graph_support::{empty_tensor, upload_tensor};

#[test]
fn should_halve_the_stage_before_the_partition_when_a_blueprint_is_shrunk()
-> Result<(), Box<dyn Error>> {
    // Given: an outer-product blueprint (one shared index) with an 8 x 8 stage of 2 x 2 x 4
    // partitions, as a register-tiled selection may ask for.
    let float = ElemType::Float(FloatKind::F32);
    let problem = MatmulProblem::from_shapes_and_strides(
        vec![64, 1].into(),
        vec![1, 64].into(),
        vec![64, 64].into(),
        vec![1, 64].into(),
        vec![64, 1].into(),
        vec![64, 1].into(),
        MatmulGlobalElems {
            lhs: float,
            rhs: float,
            out: float,
        },
        AddressType::U32,
        None,
        None,
    )
    .map_err(|error| format!("{error:?}"))?;
    let tiling = TilingScheme::builder()
        .with_tile_size(TileSize::new(4, 4, 1))
        .with_partition_size(PartitionSize::new(2, 2, 4))
        .with_stage_size(StageSize::new(8, 8, 1))
        .build()?;
    let mut blueprint =
        BatchMatmulBlueprint::builder(TileMatmulKind::Register, tiling, 1, &problem).build();

    // When: the blueprint is halved until nothing is left to halve.
    let mut sizes = Vec::new();
    while let Some(smaller) = halved(&blueprint, &problem, 1) {
        let scheme = smaller.tiling_scheme;
        sizes.push((
            (scheme.stage_size.m, scheme.stage_size.n),
            (
                scheme.partition_size.m,
                scheme.partition_size.n,
                scheme.partition_size.k,
            ),
        ));
        assert_eq!(scheme.tile_size, tiling.tile_size);
        blueprint = smaller;
    }

    // Then: the stage's larger side halves first, then the partition's largest side.
    assert_eq!(
        sizes,
        [
            ((4, 8), (2, 2, 4)),
            ((4, 4), (2, 2, 4)),
            ((2, 4), (2, 2, 4)),
            ((2, 2), (2, 2, 4)),
            ((1, 2), (2, 2, 4)),
            ((1, 1), (2, 2, 4)),
            ((1, 1), (2, 2, 2)),
            ((1, 1), (1, 2, 2)),
            ((1, 1), (1, 1, 2)),
            ((1, 1), (1, 1, 1)),
        ]
    );
    Ok(())
}

#[test]
fn should_multiply_a_one_example_weight_gradient_exactly_when_the_blueprint_is_fitted()
-> Result<(), Box<dyn Error>> {
    // Given: a one-example weight gradient, whose single shared index makes the library select
    // its outer-product blueprint (on this CPU runtime, before fitting, larger than its queried
    // per-cube shared memory), with nonzero operands so every product is one exact rounding.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let (output_width, input_width) = (64_usize, 64_usize);
    let result_gradient = (0..output_width)
        .map(|output| 0.5 + output as f32 / 128.0)
        .collect::<Vec<_>>();
    let input = (0..input_width)
        .map(|feature| -1.25 + feature as f32 / 64.0)
        .collect::<Vec<_>>();
    let result_gradient_tensor = upload_tensor(&client, &[1, output_width], &result_gradient)?;
    let input_tensor = upload_tensor(&client, &[1, input_width], &input)?;
    let stage = CubeClGraphStage::DenseWeightGradient;
    let weight_gradient = empty_tensor(&client, stage, &[output_width, input_width])?;

    // When: weight_gradient = result_gradient^T x input runs through the fitted library route.
    let strategy = multiply(
        &client,
        MatrixOperand::Transposed(&result_gradient_tensor),
        MatrixOperand::Stored(&input_tensor),
        &weight_gradient,
    )?;

    // Then: it runs register-tiled, and each element is its one exactly rounded product.
    assert_eq!(strategy, PinnedStrategy::RegisterTiles);
    let bytes = client.read_one(weight_gradient.handle.clone())?;
    let observed = f32::from_bytes(&bytes);
    for (output, gradient) in result_gradient.iter().enumerate() {
        for (feature, value) in input.iter().enumerate() {
            let element = observed[output * input_width + feature];
            assert_eq!(
                element.to_bits(),
                (gradient * value).to_bits(),
                "{output},{feature}"
            );
        }
    }
    Ok(())
}

#[test]
fn should_refuse_bfloat16_without_matrix_units_unless_the_cpu_test_runtime_copies_it() {
    // Given: the CPU runtime's queried properties (no matrix units), and the same properties with
    // one BF16-to-FP32 matrix-unit configuration added.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let plain = client.properties().clone();
    let mut with_matrix_units = plain.clone();
    let (bfloat16_type, binary32_type) = (
        ElemType::Float(FloatKind::BF16),
        ElemType::Float(FloatKind::F32),
    );
    with_matrix_units.features.matmul.mma.insert(MmaConfig {
        a_type: bfloat16_type,
        b_type: bfloat16_type,
        cd_type: binary32_type,
        m: 16,
        n: 16,
        k: 16,
    });

    // When: the one route decision runs for each storage type, runtime and property set.
    let decide = |properties: &DeviceProperties, runtime: &str, storage: ElemType| {
        projection_route(properties, runtime, storage)
    };
    let stored_bf16 = u16::elem_type_native();

    // Then: BF16 needs matrix units (the CPU test runtime alone copies it to FP32); FP32 never does.
    assert_eq!(
        decide(&plain, "hip", bfloat16_type),
        ProjectionRoute::Refused
    );
    assert_eq!(decide(&plain, "hip", stored_bf16), ProjectionRoute::Refused);
    assert_eq!(
        decide(&plain, CPU_TEST_RUNTIME, stored_bf16),
        ProjectionRoute::Binary32Copies
    );
    assert_eq!(
        decide(&with_matrix_units, "hip", stored_bf16),
        ProjectionRoute::AsStored(PinnedStrategy::MatrixUnits)
    );
    assert_eq!(
        decide(&plain, "hip", binary32_type),
        ProjectionRoute::AsStored(PinnedStrategy::RegisterTiles)
    );
    assert_eq!(
        decide(&plain, "hip", ElemType::Float(FloatKind::F16)),
        ProjectionRoute::Refused
    );
}
