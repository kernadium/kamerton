//! Focused host and CPU-runtime tests for dense-forward orchestration.
use kamerton_contracts::v1::{DenseForwardHostInputs, DenseProjectionShape};

use super::*;

#[test]
fn should_cover_every_result_when_launch_geometry_is_derived() {
    // Given: a result extent spanning two partially occupied workgroups.
    let shape = DenseProjectionShape::new(5, 3, 17);

    // When: CubeCL launch geometry is derived without touching a device.
    let observed = shape
        .as_ref()
        .map_err(ToString::to_string)
        .and_then(|shape| {
            DenseDispatchGeometry::for_shape(shape, 64).map_err(|error| error.to_string())
        });

    // Then: two fixed-width workgroups cover all eighty-five fresh results.
    assert_eq!(
        observed.map(|geometry| (
            geometry.queried_capacity(),
            geometry.cube_count_x(),
            geometry.cube_dimension_x(),
        )),
        Ok((64, 2, 64))
    );
}

#[test]
fn should_refuse_extent_when_launch_grid_cannot_represent_it() {
    // Given: a valid one-wide result requiring one more than u32::MAX workgroups.
    let result_elements = u64::from(u32::MAX) * 64 + 1;
    let shape = DenseProjectionShape::new(result_elements, 1, 1);

    // When: the one-dimensional launch geometry is derived.
    let observed = shape
        .as_ref()
        .map_err(|error| error.to_string())
        .and_then(|shape| {
            DenseDispatchGeometry::for_shape(shape, 64).map_err(|error| error.to_string())
        });

    // Then: grid overflow is refused before any allocation or device access.
    assert_eq!(
        observed,
        Err(CubeClExecutionError::DispatchGridOutOfRange {
            element_count: result_elements,
        }
        .to_string())
    );
}

#[test]
fn should_apply_output_oriented_weight_and_bias_when_cpu_runtime_executes_kernels() {
    // Given: a two-row input and three output-oriented weight rows with nonzero bias.
    let shape = DenseProjectionShape::new(2, 2, 3);
    let input = [1.0_f32, 2.0, -1.0, 3.0];
    let weight = [2.0_f32, 0.5, -1.0, 4.0, 3.0, -2.0];
    let bias = [0.25_f32, -0.5, 1.0];

    // When: both actual CubeCL kernels execute through the CPU test runtime.
    let observed = run(shape, &input, &weight, &bias);

    // Then: ascending dot products and row-broadcast bias produce exact expected values.
    assert_eq!(observed, Ok(vec![3.25, 6.5, 0.0, -0.25, 12.5, -8.0]));
}

#[test]
fn should_round_projection_before_bias_instead_of_fusing_across_operation_boundary() {
    // Given: a product that rounds exactly to the negation of the supplied bias.
    let multiplicand = f32::from_bits(0x3f80_0001);
    let bias = -f32::from_bits(0x3f80_0002);
    let shape = DenseProjectionShape::new(1, 1, 1);

    // When: projection storage and bias addition are dispatched separately.
    let observed = run(shape, &[multiplicand], &[multiplicand], &[bias]);

    // Then: two stores produce +0, while one fused multiply-add would retain a low-order residue.
    assert_eq!(observed.as_ref().map(|values| values[0].to_bits()), Ok(0));
    assert_ne!(multiplicand.mul_add(multiplicand, bias).to_bits(), 0);
}

#[test]
fn should_observe_post_optimizer_fma_without_crossing_the_projection_store() {
    // Given: a priori dyadic operands whose separate multiply/add gives zero, but FMA gives -2^-46.
    let greater = f32::from_bits(0x3f80_0001);
    let lesser = f32::from_bits(0x3f7f_fffe);
    let expected = greater.mul_add(lesser, -1.0);
    assert_eq!(expected.to_bits(), 0xa880_0000);
    assert_eq!(((greater * lesser) - 1.0).to_bits(), 0);
    let shape = DenseProjectionShape::new(1, 2, 1);
    // When: the actual CPU route executes twice after pinned InstCombine/lowering.
    let first = run(shape, &[-1.0, greater], &[1.0, lesser], &[0.0]);
    let second = run(
        DenseProjectionShape::new(1, 2, 1),
        &[-1.0, greater],
        &[1.0, lesser],
        &[0.0],
    );
    // Then: same-route words repeat exactly and independently match the fused dyadic result.
    assert_eq!(first, second);
    assert_eq!(first.map(|values| values[0].to_bits()), Ok(0xa880_0000));
}

#[test]
fn should_preserve_finite_subnormal_words_when_cpu_projection_executes_twice() {
    // Given: exact binary32 inputs/weights whose products remain finite subnormal words.
    let minimum = f32::from_bits(1);
    let maximum = f32::from_bits(0x007f_ffff);
    let expected = [1, 0x007f_ffff, 0x8000_0001, 0x807f_ffff];
    // When: the actual compiled CPU projection and bias-store route executes twice.
    let execute = || {
        run(
            DenseProjectionShape::new(4, 1, 1),
            &[minimum, maximum, -minimum, -maximum],
            &[1.0],
            &[0.0],
        )
        .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let first = execute();
    let second = execute();
    // Then: no flush-to-zero occurs at either declared store for these exact witnesses.
    assert_eq!(first, Ok(expected.to_vec()));
    assert_eq!(second, first);
}

#[test]
fn should_reject_nonfinite_host_input_before_dispatch() {
    // Given: a shape-correct request containing a nonfinite weight.
    let shape = DenseProjectionShape::new(1, 1, 1);

    // When: host ingress validation runs before selecting a CubeCL client.
    let observed = run(shape, &[1.0], &[f32::NAN], &[0.0]);

    // Then: the exact host tensor role and element are rejected.
    assert_eq!(
        observed,
        Err("dense weight host input element 0 is nonfinite".to_owned())
    );
}

#[test]
fn should_quarantine_nonfinite_projection_before_bias_dispatch() {
    // Given: finite inputs whose multiplication overflows binary32 projection storage.
    let shape = DenseProjectionShape::new(1, 1, 1);

    // When: the projection launch is synchronized and checked.
    let observed = run(shape, &[f32::MAX], &[2.0], &[-f32::MAX]);

    // Then: nonfinite intermediate state is rejected instead of being hidden by later bias.
    assert_eq!(
        observed,
        Err("dense projection element 0 is nonfinite".to_owned())
    );
}

#[test]
fn should_reject_nonfinite_result_and_allow_a_clean_followup_request() {
    // Given: finite projection and bias values whose addition overflows binary32.
    let shape = DenseProjectionShape::new(1, 1, 1);

    // When: the bias-add result is checked and a subsequent independent request is executed.
    let observed = run(shape.clone(), &[1.0], &[f32::MAX], &[f32::MAX]);
    let recovery = run(shape, &[2.0], &[3.0], &[4.0]);

    // Then: the bad result is quarantined and no state contaminates the next request.
    assert_eq!(
        observed,
        Err("dense result element 0 is nonfinite".to_owned())
    );
    assert_eq!(recovery, Ok(vec![10.0]));
}

#[test]
fn should_preserve_stored_bits_when_two_valid_resolved_capacities_execute()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the selected CPU runtime.
    // When: the same kernels execute at two valid capacities.
    compare_capacities(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice))?;
    // Then: the shared exercise asserts every stored bit and records both resolved geometries.
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_stored_bits_when_two_hip_resolved_capacities_execute()
-> Result<(), Box<dyn std::error::Error>> {
    use cubecl::hip::AmdDevice;
    // Given: the actual selected HIP runtime.
    // When: the same ordered kernels execute at two valid queried capacities there.
    compare_capacities(&cubecl::Device::Hip(AmdDevice::default()))?;
    // Then: the shared exercise asserts all stored bits including the final partial workgroup.
    Ok(())
}

fn compare_capacities(device: &cubecl::Device) -> Result<(), Box<dyn std::error::Error>> {
    // Given: the actual selected client's positive limits and identical tail-bearing inputs.
    let client = device.client();
    let shape = DenseProjectionShape::new(5, 3, 17)?;
    let actual = DenseDispatchGeometry::for_client(&client, &shape)?;
    let wide_capacity = actual.queried_capacity().min(7);
    assert!(
        wide_capacity > 1,
        "control requires two actual valid capacities"
    );
    let input = (0..15)
        .map(|index| (index as f32 - 7.0) / 8.0)
        .collect::<Vec<_>>();
    let weight = (0..51)
        .map(|index| (index as f32 - 25.0) * 0.3)
        .collect::<Vec<_>>();
    let bias = (0..17)
        .map(|index| (index as f32 - 8.0) * 0.01)
        .collect::<Vec<_>>();

    // When: the same ordered kernels run with two capacities inside the real queried limit.
    let mut observations = Vec::new();
    for capacity in [1, wide_capacity] {
        let geometry = DenseDispatchGeometry::for_shape(&shape, capacity)?;
        println!(
            "queried_capacity={} resolved_width={} cube_count={}",
            actual.queried_capacity(),
            geometry.cube_dimension_x(),
            geometry.cube_count_x()
        );
        let observed = run_with_geometry(&client, &shape, geometry, &input, &weight, &bias)?;
        observations.push(observed.into_iter().map(f32::to_bits).collect::<Vec<_>>());
    }

    // Then: every stored binary32 result is identical, including the last partial workgroup.
    assert_eq!(observations[0], observations[1]);
    assert_eq!(observations[0].len(), 85);
    Ok(())
}

fn run_with_geometry(
    client: &Client,
    shape: &DenseProjectionShape,
    geometry: DenseDispatchGeometry,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>, CubeClExecutionError> {
    let input = upload_tensor(client, DenseTensorRole::Input, shape.input(), input)?;
    let weight = upload_tensor(client, DenseTensorRole::Weight, shape.weight(), weight)?;
    let bias = upload_tensor(client, DenseTensorRole::Bias, shape.bias(), bias)?;
    let projection = empty_tensor(client, DenseTensorRole::Result, shape.result())?;
    kernel::launch_projection(client, shape, geometry, input, weight, projection.clone())?;
    let result = empty_tensor(client, DenseTensorRole::Result, shape.result())?;
    kernel::launch_bias_add(client, shape, geometry, projection, bias, result.clone())?;
    read_tensor(
        client,
        result,
        shape.result(),
        "geometry-control result readback",
    )
}

fn run(
    shape: Result<DenseProjectionShape, kamerton_contracts::v1::DenseProjectionError>,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>, String> {
    shape.map_err(|error| error.to_string()).and_then(|shape| {
        DenseForwardHostInputs::new(&shape, input, weight, bias)
            .map_err(|error| error.to_string())
            .and_then(|inputs| {
                execute_dense_forward_unattested(
                    &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
                    inputs,
                )
                .map_err(|error| error.to_string())
            })
    })
}
