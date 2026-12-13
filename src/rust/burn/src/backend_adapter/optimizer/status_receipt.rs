//! Strict host authentication for bounded optimizer completion receipts.

use burn::tensor::TensorData;
#[cfg(test)]
use burn::tensor::{BoolStore, DType};

use crate::optimizer::OptimizerStepError;

fn authenticate_completion_boundary(
    boundary: Vec<TensorData>,
    status_count: usize,
    expected_count: u64,
) -> Result<(), OptimizerStepError> {
    let expected_tensor_count = status_count
        .checked_add(1)
        .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    if boundary.len() != expected_tensor_count {
        return Err(OptimizerStepError::InvalidDeviceReceipt("tensor count"));
    }

    let mut data = boundary.into_iter();
    let mut every_status_is_true = true;
    for _ in 0..status_count {
        let status = data
            .next()
            .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))?;
        every_status_is_true &= read_device_status(&status)?;
    }
    let count = data
        .next()
        .ok_or(OptimizerStepError::InvalidDeviceReceipt("update_count"))?;
    if count.as_slice::<u64>().ok() != Some(&[expected_count][..]) || data.next().is_some() {
        return Err(OptimizerStepError::InvalidDeviceReceipt("update_count"));
    }
    if !every_status_is_true {
        return Err(OptimizerStepError::InvalidNumericDomain(
            "resident input or candidate",
        ));
    }
    Ok(())
}

/// Reset keeps its existing unchanged-count and private-candidate transaction guards.
/// Propagate already-detected finite flags without reclassifying malformed receipts.
pub(super) fn authenticate_reset_completion_boundary(
    boundary: Vec<TensorData>,
    status_count: usize,
    expected_count: u64,
) -> Result<(), OptimizerStepError> {
    let expected_tensor_count = status_count
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    if boundary.len() != expected_tensor_count {
        return Err(OptimizerStepError::InvalidDeviceReceipt("tensor count"));
    }
    let mut data = boundary.into_iter();
    let mut valid_boundary = Vec::with_capacity(status_count + 1);
    let mut finite = true;
    for _ in 0..status_count {
        valid_boundary.push(
            data.next()
                .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))?,
        );
        finite &= read_device_status(
            &data
                .next()
                .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))?,
        )?;
    }
    valid_boundary.push(
        data.next()
            .ok_or(OptimizerStepError::InvalidDeviceReceipt("update_count"))?,
    );
    match authenticate_completion_boundary(valid_boundary, status_count, expected_count) {
        Err(OptimizerStepError::InvalidDeviceReceipt("update_count")) if !finite => {
            Err(OptimizerStepError::NonFiniteStepReceipt("update_count"))
        }
        Ok(()) | Err(OptimizerStepError::InvalidNumericDomain(_)) if !finite => {
            Err(OptimizerStepError::NonFiniteStepValue)
        }
        result => result,
    }
}

/// Step receipts distinguish nonfinite values from finite-domain and encoding refusals.
/// The device keep gate preserves the old count on failure; it must be exactly one less,
/// never an arbitrary count justified by a false flag. Reset's existing count contract is unchanged.
pub(crate) fn authenticate_step_completion_boundary(
    boundary: Vec<TensorData>,
    status_count: usize,
    expected_count: u64,
) -> Result<(), OptimizerStepError> {
    let expected_tensor_count = status_count
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    if boundary.len() != expected_tensor_count || status_count == 0 {
        return Err(OptimizerStepError::InvalidDeviceReceipt("tensor count"));
    }
    let mut data = boundary.into_iter();
    let mut valid = true;
    let mut finite = true;
    for _ in 0..status_count {
        valid &= read_device_status(
            &data
                .next()
                .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))?,
        )?;
        finite &= read_device_status(
            &data
                .next()
                .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))?,
        )?;
    }
    let count = data
        .next()
        .ok_or(OptimizerStepError::InvalidDeviceReceipt("update_count"))?;
    let count_result = authenticate_step_count(&count, valid, expected_count);
    if let Err(error) = count_result {
        return if finite {
            Err(error)
        } else {
            Err(OptimizerStepError::NonFiniteStepReceipt("update_count"))
        };
    }
    if data.next().is_some() {
        return Err(OptimizerStepError::InvalidDeviceReceipt("tensor count"));
    }
    if !finite {
        return Err(OptimizerStepError::NonFiniteStepValue);
    }
    if !valid {
        return Err(OptimizerStepError::InvalidNumericDomain(
            "resident input or candidate",
        ));
    }
    Ok(())
}

fn authenticate_step_count(
    count: &TensorData,
    valid: bool,
    expected_count: u64,
) -> Result<(), OptimizerStepError> {
    let required_count = if valid {
        Some(expected_count)
    } else {
        expected_count.checked_sub(1)
    };
    if count.shape().as_slice() != [1]
        || count
            .as_slice::<u64>()
            .ok()
            .and_then(|values| match values {
                [value] => Some(*value),
                _ => None,
            })
            != required_count
    {
        return Err(OptimizerStepError::InvalidDeviceReceipt("update_count"));
    }
    Ok(())
}

pub(crate) fn read_device_status(status: &TensorData) -> Result<bool, OptimizerStepError> {
    crate::engine::boolean_status::read_boolean_status(status)
        .ok_or(OptimizerStepError::InvalidDeviceReceipt("status"))
}

#[cfg(test)]
mod when_device_receipts_are_decoded {
    use super::*;

    #[rstest::rstest]
    #[case::success(true, true, 7, Ok(()))]
    #[case::nonfinite(false, false, 7, Err(OptimizerStepError::NonFiniteStepValue))]
    #[case::finite_domain(
        false,
        true,
        7,
        Err(OptimizerStepError::InvalidNumericDomain("resident input or candidate"))
    )]
    #[case::invalid_count(
        false,
        false,
        6,
        Err(OptimizerStepError::NonFiniteStepReceipt("update_count"))
    )]
    #[case::invalid_finite_count(
        false,
        true,
        6,
        Err(OptimizerStepError::InvalidDeviceReceipt("update_count"))
    )]
    fn should_preserve_count_and_distinguish_nonfinite_when_reset_completes(
        #[case] valid: bool,
        #[case] finite: bool,
        #[case] count: u64,
        #[case] expected: Result<(), OptimizerStepError>,
    ) {
        // Given: existing reset's unchanged count and its separately retained finite cause.
        let boundary = vec![
            TensorData::new(vec![valid], [1]),
            TensorData::new(vec![finite], [1]),
            TensorData::new(vec![count], [1]),
        ];
        // When: authenticate at the same scalar reset completion boundary.
        let result = authenticate_reset_completion_boundary(boundary, 1, 7);
        // Then: NaN/Inf use the specific cause; domain and malformed count keep their guards.
        assert_eq!(result, expected);
    }

    #[rstest::rstest]
    #[case::success(true, true, 8, Ok(()))]
    #[case::nonfinite(false, false, 7, Err(OptimizerStepError::NonFiniteStepValue))]
    #[case::finite_domain(
        false,
        true,
        7,
        Err(OptimizerStepError::InvalidNumericDomain("resident input or candidate"))
    )]
    #[case::invalid_kept_count(
        false,
        false,
        6,
        Err(OptimizerStepError::NonFiniteStepReceipt("update_count"))
    )]
    #[case::invalid_updated_count(
        true,
        true,
        7,
        Err(OptimizerStepError::InvalidDeviceReceipt("update_count"))
    )]
    fn should_authenticate_exact_updated_or_kept_count_when_step_completes(
        #[case] valid: bool,
        #[case] finite: bool,
        #[case] count: u64,
        #[case] expected: Result<(), OptimizerStepError>,
    ) {
        // Given: the one scalar status pair and count from the device-data update/keep gate.
        let boundary = vec![
            TensorData::new(vec![valid], [1]),
            TensorData::new(vec![finite], [1]),
            TensorData::new(vec![count], [1]),
        ];
        // When: the existing bounded completion boundary authenticates these actual representations.
        let result = authenticate_step_completion_boundary(boundary, 1, 8);
        // Then: nonfinite, finite-domain, and malformed-count failures are never conflated.
        assert_eq!(result, expected);
    }

    #[test]
    fn should_refuse_malformed_status_when_nonfinite_cause_is_not_authenticated() {
        // Given: an invalid boolean encoding at the mandatory nonfinite flag position.
        let boundary = vec![
            TensorData::new(vec![false], [1]),
            TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::U8)),
            TensorData::new(vec![7_u64], [1]),
        ];
        // When: authenticate the completion boundary with a kept count.
        let result = authenticate_step_completion_boundary(boundary, 1, 8);
        // Then: malformed data cannot turn into an exit3 numeric observation.
        assert_eq!(
            result,
            Err(OptimizerStepError::InvalidDeviceReceipt("status"))
        );
    }

    #[rstest::rstest]
    #[case::non_boolean(TensorData::new(vec![1_u8], [1]))]
    #[case::wrong_shape(TensorData::new(vec![true], [1, 1]))]
    #[case::invalid_encoding(TensorData::from_bytes_vec(
        vec![2], [1], DType::Bool(BoolStore::U8)
    ))]
    fn should_refuse_malformed_valid_flag_when_reset_nonfinite_flag_is_false(
        #[case] malformed_valid: TensorData,
    ) {
        // Given: malformed validity data, a false finite flag, and the unchanged reset count.
        let boundary = vec![
            malformed_valid,
            TensorData::new(vec![false], [1]),
            TensorData::new(vec![7_u64], [1]),
        ];
        // When: the existing reset completion boundary authenticates both flags.
        let result = authenticate_reset_completion_boundary(boundary, 1, 7);
        // Then: an unauthenticated valid flag remains a receipt refusal, never detected NaN/Inf.
        assert_eq!(
            result,
            Err(OptimizerStepError::InvalidDeviceReceipt("status"))
        );
    }

    #[test]
    fn should_decode_status_when_boolean_storage_is_canonical() {
        // Given: each supported boolean storage representation at canonical extent.
        let native = TensorData::new(vec![true], [1]);
        let unsigned8 = TensorData::from_bytes_vec(vec![0], [1], DType::Bool(BoolStore::U8));
        let unsigned32 = TensorData::from_bytes_vec(
            1_u32.to_ne_bytes().to_vec(),
            [1],
            DType::Bool(BoolStore::U32),
        );
        // When: decode all three actual storage representations.
        let observed = [
            read_device_status(&native),
            read_device_status(&unsigned8),
            read_device_status(&unsigned32),
        ];
        // Then: each canonical boolean is decoded exactly.
        assert_eq!(observed, [Ok(true), Ok(false), Ok(true)]);
    }

    #[test]
    fn should_refuse_status_when_receipt_is_malformed() {
        // Given: independently malformed dtype, extent and boolean value representations.
        let wrong_dtype = TensorData::new(vec![1_u8], [1]);
        let wrong_extent = TensorData::from_bytes_vec(vec![1], [1, 1], DType::Bool(BoolStore::U8));
        let invalid_unsigned8 =
            TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::U8));
        let invalid_unsigned32 = TensorData::from_bytes_vec(
            2_u32.to_ne_bytes().to_vec(),
            [1],
            DType::Bool(BoolStore::U32),
        );
        let invalid_native =
            TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::Native));

        for malformed in [
            wrong_dtype,
            wrong_extent,
            invalid_unsigned8,
            invalid_unsigned32,
            invalid_native,
        ] {
            // When: decode the malformed device receipt.
            let observed = read_device_status(&malformed);
            // Then: invalid encoding never becomes a numeric false observation.
            assert_eq!(
                observed,
                Err(OptimizerStepError::InvalidDeviceReceipt("status"))
            );
        }
    }

    #[test]
    fn should_distinguish_numeric_false_from_malformed_when_completion_is_authenticated() {
        // Given: one valid numeric-false status and one malformed status at the same update count.
        let false_status = TensorData::from_bytes_vec(vec![0], [1], DType::Bool(BoolStore::U8));
        let malformed_status = TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::U8));
        // When: authenticate both completion boundaries.
        let numeric = authenticate_completion_boundary(
            vec![false_status, TensorData::new(vec![1_u64], [1])],
            1,
            1,
        );
        let malformed = authenticate_completion_boundary(
            vec![malformed_status, TensorData::new(vec![1_u64], [1])],
            1,
            1,
        );
        // Then: a valid false status and an invalid receipt retain distinct failure classes.
        assert_eq!(
            numeric,
            Err(OptimizerStepError::InvalidNumericDomain(
                "resident input or candidate"
            ))
        );
        assert_eq!(
            malformed,
            Err(OptimizerStepError::InvalidDeviceReceipt("status"))
        );
    }
}
