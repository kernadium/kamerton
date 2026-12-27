//! Strict Boolean readback shared by engine and device-adapter completion boundaries.

use burn::tensor::{BoolStore, DType, TensorData};

/// Reads one truth value, or refuses another shape, another type and any word but zero and one.
pub(crate) fn read_boolean_status(status: &TensorData) -> Option<bool> {
    if status.shape().as_slice() != [1] {
        return None;
    }
    read_boolean_values(status)?.first().copied()
}

/// Reads all truth values in row-major order, or refuses another type and any word but zero and
/// one.
pub(crate) fn read_boolean_values(values: &TensorData) -> Option<Vec<bool>> {
    match values.dtype() {
        DType::Bool(BoolStore::Native) => values.as_slice::<bool>().ok().map(<[bool]>::to_vec),
        DType::Bool(BoolStore::U8) => {
            let words = values.as_slice::<u8>().ok()?;
            words
                .iter()
                .map(|word| truth_value(u32::from(*word)))
                .collect()
        }
        DType::Bool(BoolStore::U32) => {
            let words = values.as_slice::<u32>().ok()?;
            words.iter().map(|word| truth_value(*word)).collect()
        }
        _ => None,
    }
}

const fn truth_value(word: u32) -> Option<bool> {
    match word {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}
