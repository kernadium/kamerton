//! Strict scalar Boolean readback shared by engine and device-adapter completion boundaries.

use burn::tensor::{BoolStore, DType, TensorData};

pub(crate) fn read_boolean_status(status: &TensorData) -> Option<bool> {
    if status.shape().as_slice() != [1] {
        return None;
    }
    match status.dtype() {
        DType::Bool(BoolStore::Native) => match status.as_slice::<bool>() {
            Ok([value]) => Some(*value),
            _ => None,
        },
        DType::Bool(BoolStore::U8) => decode_u8_status(status),
        DType::Bool(BoolStore::U32) => decode_u32_status(status),
        _ => None,
    }
}

fn decode_u8_status(status: &TensorData) -> Option<bool> {
    match status.as_slice::<u8>() {
        Ok([0]) => Some(false),
        Ok([1]) => Some(true),
        _ => None,
    }
}

fn decode_u32_status(status: &TensorData) -> Option<bool> {
    match status.as_slice::<u32>() {
        Ok([0]) => Some(false),
        Ok([1]) => Some(true),
        _ => None,
    }
}
