//! Resident status checks report the exact first failing index at every chunk and every summary
//! boundary; these tests run on the host test runtime.

use cubecl::cpu::CpuDevice;

use super::*;
use crate::graph_support::{read_checked, upload_tensor};

/// More than 256 x 256 elements, so the search keeps the smallest entry over three launches.
const ELEMENT_COUNT: usize = 70_000;
/// The bfloat16 encodings of 1.0, positive infinity and a quiet NaN.
const BFLOAT16_ONE: u16 = 0x3F80;
const BFLOAT16_INFINITY: u16 = 0x7F80;
const BFLOAT16_NAN: u16 = 0x7FC0;

fn host_client() -> Client {
    cubecl::Device::Cpu(CpuDevice).client()
}

fn bfloat16_bits_tensor(client: &Client, bits: &[u16]) -> TensorHandle {
    TensorHandle::new_contiguous(
        vec![bits.len()],
        client.create_from_slice(u16::as_bytes(bits)),
        u16::elem_type_native(),
    )
}

/// `ELEMENT_COUNT` passing values with `first_failure` at `first` and, where the tensor has room,
/// `later_failure` 300 elements further on.
fn with_failures<Value: Copy>(
    passing: Value,
    first_failure: Value,
    later_failure: Value,
    first: usize,
) -> Vec<Value> {
    let mut values = vec![passing; ELEMENT_COUNT];
    values[first] = first_failure;
    if let Some(later) = values.get_mut(first + 300) {
        *later = later_failure;
    }
    values
}

#[rstest::rstest]
#[case::first_element(0)]
#[case::last_of_the_first_chunk(255)]
#[case::first_of_the_second_chunk(256)]
#[case::inside_the_second_chunk(257)]
#[case::last_of_the_first_summary(65_535)]
#[case::first_of_the_second_summary(65_536)]
#[case::last_element(ELEMENT_COUNT - 1)]
fn should_report_the_exact_first_failure_when_failures_sit_at_chunk_boundaries(
    #[case] first: usize,
) -> Result<(), CubeClGraphError> {
    // Given: one tensor per kind of check, failing at `first` and again later.
    let client = host_client();
    let stage = CubeClGraphStage::GatedActivation;
    let shape = [ELEMENT_COUNT];
    let not_a_number = upload_tensor(
        &client,
        &shape,
        &with_failures(1.0, f32::NAN, f32::INFINITY, first),
    )?;
    let infinite = upload_tensor(
        &client,
        &shape,
        &with_failures(1.0, f32::NEG_INFINITY, f32::NAN, first),
    )?;
    let bfloat16 = bfloat16_bits_tensor(
        &client,
        &with_failures(BFLOAT16_ONE, BFLOAT16_INFINITY, BFLOAT16_NAN, first),
    );
    let denominator = upload_tensor(&client, &shape, &with_failures(1.0, 0.0, -2.0, first))?;

    // When: each device-side status check runs.
    let finite = [
        validate_finite_resident(&client, &not_a_number, stage),
        validate_finite_resident(&client, &infinite, stage),
        validate_finite_resident(&client, &bfloat16, stage),
    ];
    let positive =
        validate_positive_resident(&client, &denominator, CubeClGraphStage::SoftmaxDenominator);

    // Then: every check reports exactly the first failing index, never the later one.
    for status in finite {
        assert_eq!(
            status,
            Err(CubeClGraphError::NonFiniteMaterialized {
                stage,
                index: first,
            })
        );
    }
    assert_eq!(
        positive,
        Err(CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index: first })
    );
    Ok(())
}

#[test]
fn should_accept_every_check_when_no_element_fails() -> Result<(), CubeClGraphError> {
    // Given: tensors whose every element passes, so every chunk records the not-found marker.
    let client = host_client();
    let stage = CubeClGraphStage::Prediction;
    let binary32 = upload_tensor(&client, &[ELEMENT_COUNT], &vec![1.0; ELEMENT_COUNT])?;
    let bfloat16 = bfloat16_bits_tensor(&client, &vec![BFLOAT16_ONE; ELEMENT_COUNT]);

    // When: each kind of status check runs.
    let finite = validate_finite_resident(&client, &binary32, stage);
    let bits = validate_finite_resident(&client, &bfloat16, stage);
    let positive =
        validate_positive_resident(&client, &binary32, CubeClGraphStage::SoftmaxDenominator);

    // Then: every check accepts.
    assert_eq!((finite, bits, positive), (Ok(()), Ok(()), Ok(())));
    Ok(())
}

#[test]
fn should_return_first_nonfinite_index_when_resident_tensor_has_multiple_failures()
-> Result<(), CubeClGraphError> {
    // Given: a resident tensor with an infinity before a NaN.
    let client = host_client();
    let tensor = upload_tensor(&client, &[5], &[1.0, f32::INFINITY, 3.0, f32::NAN, 5.0])?;

    // When: the device-side finite status runs.
    let result = validate_finite_resident(&client, &tensor, CubeClGraphStage::GatedActivation);

    // Then: the first nonfinite index is reported.
    assert_eq!(
        result,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::GatedActivation,
            index: 1,
        })
    );
    Ok(())
}

#[test]
fn should_accept_finite_tensor_when_resident_values_are_all_finite() -> Result<(), CubeClGraphError>
{
    // Given: a resident tensor whose values are all finite.
    let client = host_client();
    let expected = [1.0, -2.0, 3.0];
    let tensor = upload_tensor(&client, &[3], &expected)?;

    // When: the device-side finite status runs.
    let status = validate_finite_resident(&client, &tensor, CubeClGraphStage::Prediction);

    // Then: it accepts, and a checked readback returns the exact values.
    assert_eq!(status, Ok(()));
    assert_eq!(
        read_checked(
            &client,
            tensor,
            CubeClGraphStage::Prediction,
            expected.len()
        )?,
        expected
    );
    Ok(())
}

#[test]
fn should_return_first_nonpositive_index_when_denominator_is_not_positive()
-> Result<(), CubeClGraphError> {
    // Given: a denominator tensor whose second row is zero.
    let client = host_client();
    let tensor = upload_tensor(&client, &[4], &[1.0, 0.0, -2.0, 4.0])?;

    // When: the device-side positive status runs.
    let status = validate_positive_resident(&client, &tensor, CubeClGraphStage::SoftmaxDenominator);

    // Then: the first nonpositive row is reported.
    assert_eq!(
        status,
        Err(CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index: 1 })
    );
    Ok(())
}

#[test]
fn should_report_the_first_failure_in_launch_order_when_several_launched_checks_fail()
-> Result<(), CubeClGraphError> {
    // Given: three launched checks: a passing one, then two failing ones, the later of which
    // fails at a smaller index.
    let client = host_client();
    let status = PassStatus::default();
    let passing = upload_tensor(&client, &[3], &[1.0, 2.0, 3.0])?;
    let earlier = upload_tensor(&client, &[4], &[1.0, 2.0, 3.0, f32::NAN])?;
    let later = upload_tensor(&client, &[2], &[0.0, 1.0])?;
    take_status_reads();
    status.check_finite(&client, &passing, CubeClGraphStage::Prediction)?;
    status.check_finite(&client, &earlier, CubeClGraphStage::SiluGate)?;
    status.check_positive(&client, &later, CubeClGraphStage::SoftmaxDenominator)?;

    // When: the pass finishes.
    let finished = status.finish(&client);

    // Then: one read reports the earlier launched failure, as reading each check would.
    assert_eq!(
        finished,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::SiluGate,
            index: 3,
        })
    );
    assert_eq!(take_status_reads(), 1);
    Ok(())
}

#[test]
fn should_read_the_device_once_when_every_launched_check_passes() -> Result<(), CubeClGraphError> {
    // Given: several launched checks over passing tensors, one of them large.
    let client = host_client();
    let status = PassStatus::default();
    let large = upload_tensor(&client, &[ELEMENT_COUNT], &vec![1.0; ELEMENT_COUNT])?;
    let small = upload_tensor(&client, &[2], &[1.0, 2.0])?;
    take_status_reads();
    status.check_finite(&client, &large, CubeClGraphStage::GatedActivation)?;
    status.check_finite(&client, &small, CubeClGraphStage::Prediction)?;
    status.check_positive(&client, &small, CubeClGraphStage::SoftmaxDenominator)?;

    // When: the pass finishes.
    let finished = status.finish(&client);

    // Then: it accepts after one read.
    assert_eq!(finished, Ok(()));
    assert_eq!(take_status_reads(), 1);
    Ok(())
}

#[test]
fn should_not_wait_for_the_device_when_no_check_was_launched() -> Result<(), CubeClGraphError> {
    // Given: a pass that launched no check.
    let client = host_client();
    let status = PassStatus::default();
    take_status_reads();

    // When: the pass finishes.
    let finished = status.finish(&client);

    // Then: it accepts without reading anything.
    assert_eq!(finished, Ok(()));
    assert_eq!(take_status_reads(), 0);
    Ok(())
}

#[rstest::rstest]
#[case::single_element(1, 0)]
#[case::sub_cube_tail(255, 254)]
#[case::exact_cube_width(256, 255)]
#[case::just_over_cube_width(257, 256)]
#[case::sub_tile_tail(2_047, 2_046)]
#[case::exact_tile_span(2_048, 2_047)]
#[case::just_over_tile_span(2_049, 2_048)]
#[case::two_tile_tail(4_097, 2_048)]
#[case::two_tile_end(4_097, 4_096)]
fn should_report_exact_first_failure_when_coalesced_tiles_and_tails_fail(
    #[case] length: usize,
    #[case] first: usize,
) -> Result<(), CubeClGraphError> {
    // Given: tensors with non-aligned tail lengths and a failure at `first` (plus a later failure).
    let client = host_client();
    let stage = CubeClGraphStage::GatedActivation;
    let mut f32_values = vec![1.0_f32; length];
    f32_values[first] = f32::NAN;
    if first + 1 < length {
        f32_values[length - 1] = f32::NEG_INFINITY;
    }
    let mut bf16_values = vec![BFLOAT16_ONE; length];
    bf16_values[first] = BFLOAT16_NAN;
    if first + 1 < length {
        bf16_values[length - 1] = BFLOAT16_INFINITY;
    }
    let mut pos_values = vec![1.0_f32; length];
    pos_values[first] = -0.0_f32;
    if first + 1 < length {
        pos_values[length - 1] = -3.0_f32;
    }
    let f32_tensor = upload_tensor(&client, &[length], &f32_values)?;
    let bf16_tensor = bfloat16_bits_tensor(&client, &bf16_values);
    let pos_tensor = upload_tensor(&client, &[length], &pos_values)?;

    // When: each coalesced check runs.
    let f32_res = validate_finite_resident(&client, &f32_tensor, stage);
    let bf16_res = validate_finite_resident(&client, &bf16_tensor, stage);
    let pos_res =
        validate_positive_resident(&client, &pos_tensor, CubeClGraphStage::SoftmaxDenominator);

    // Then: every check reports the exact smallest failing index.
    assert_eq!(
        f32_res,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage,
            index: first
        })
    );
    assert_eq!(
        bf16_res,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage,
            index: first
        })
    );
    assert_eq!(
        pos_res,
        Err(CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index: first })
    );
    Ok(())
}

#[rstest::rstest]
#[case::wrapped_cube_zero(0)]
#[case::wrapped_tile_boundary(2_047)]
#[case::wrapped_second_tile(2_048)]
#[case::wrapped_deep_tile(65_536)]
#[case::wrapped_final_tail(ELEMENT_COUNT - 1)]
fn should_report_exact_first_failure_when_grid_stride_wraps_across_multiple_tiles(
    #[case] first: usize,
) -> Result<(), CubeClGraphError> {
    // Given: a 70,000-element tensor checked with a 2-cube grid cap (forcing 18+ tile wraps/cube).
    let client = host_client();
    let stage = CubeClGraphStage::GatedActivation;
    let tensor = upload_tensor(
        &client,
        &[ELEMENT_COUNT],
        &with_failures(1.0, f32::INFINITY, f32::NAN, first),
    )?;
    let bf16_tensor = bfloat16_bits_tensor(
        &client,
        &with_failures(BFLOAT16_ONE, BFLOAT16_INFINITY, BFLOAT16_NAN, first),
    );

    // When: grid-stride-capped coalesced status checks execute.
    let f32_res = validate_finite_resident_capped(&client, &tensor, stage, 2);
    let bf16_res = validate_finite_resident_capped(&client, &bf16_tensor, stage, 2);

    // Then: exact smallest failing index is preserved across grid-stride wrapping.
    let expected = Err(CubeClGraphError::NonFiniteMaterialized {
        stage,
        index: first,
    });
    assert_eq!(f32_res, expected);
    assert_eq!(bf16_res, expected);
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_report_exact_first_failure_when_hip_coalesced_scans_hit_tails_and_grid_wraps()
-> Result<(), CubeClGraphError> {
    // Given: live HIP device client with coalesced 256-lane cubes checking tails, tile edges,
    // and grid-stride wraps for binary32, BF16 bits, and positive-denominator scans.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    let stage = CubeClGraphStage::GatedActivation;
    let geometry = StatusLaunchGeometry::resolve(&client, stage, 70_000, None)?;
    assert_eq!(geometry.cube_width, 256);

    // When: coalesced and grid-stride-capped checks execute across boundary cases.
    let mut observed_f32 = Vec::new();
    let mut observed_bf16 = Vec::new();
    let mut observed_pos = Vec::new();
    let cases = [
        (1, 0),
        (255, 254),
        (257, 256),
        (2_047, 2_046),
        (2_049, 2_048),
        (70_000, 2_047),
        (70_000, 2_048),
        (70_000, 65_536),
        (70_000, 69_999),
    ];
    for (length, first) in cases {
        let mut f32_values = vec![1.0_f32; length];
        f32_values[first] = f32::NAN;
        if first + 1 < length {
            f32_values[length - 1] = f32::INFINITY;
        }
        let f32_tensor = upload_tensor(&client, &[length], &f32_values)?;
        observed_f32.push(validate_finite_resident(&client, &f32_tensor, stage));
        let mut bf16_values = vec![BFLOAT16_ONE; length];
        bf16_values[first] = BFLOAT16_INFINITY;
        let bf16_tensor = bfloat16_bits_tensor(&client, &bf16_values);
        observed_bf16.push(validate_finite_resident_capped(
            &client,
            &bf16_tensor,
            stage,
            2,
        ));
        let mut pos_values = vec![1.0_f32; length];
        pos_values[first] = -0.0_f32;
        let pos_tensor = upload_tensor(&client, &[length], &pos_values)?;
        observed_pos.push(validate_positive_resident(
            &client,
            &pos_tensor,
            CubeClGraphStage::SoftmaxDenominator,
        ));
    }
    let clean = upload_tensor(&client, &[70_000], &vec![1.0_f32; 70_000])?;
    let clean_full = validate_finite_resident(&client, &clean, stage);
    let clean_capped = validate_finite_resident_capped(&client, &clean, stage, 2);

    // Then: every HIP check reports the exact smallest failing index or accepts clean data.
    for ((_, first), ((f32_res, bf16_res), pos_res)) in cases.into_iter().zip(
        observed_f32
            .into_iter()
            .zip(observed_bf16)
            .zip(observed_pos),
    ) {
        let expected = Err(CubeClGraphError::NonFiniteMaterialized {
            stage,
            index: first,
        });
        assert_eq!(f32_res, expected);
        assert_eq!(bf16_res, expected);
        assert_eq!(
            pos_res,
            Err(CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index: first })
        );
    }
    assert_eq!(clean_full, Ok(()));
    assert_eq!(clean_capped, Ok(()));
    Ok(())
}
