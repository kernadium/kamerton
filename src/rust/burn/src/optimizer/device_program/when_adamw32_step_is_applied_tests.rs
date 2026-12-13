//! Cross-engine known answer for the fixed resident AdamW32 device formula.

use burn::tensor::{DType, Tensor, TensorData, Transaction};

use super::{AdamProgramInput, OptimizerStepScalars, apply_adamw};
use crate::backend_adapter::read_device_status;

pub(crate) fn assert_adamw32_known_answer_on(
    device: &burn::tensor::Device,
    scalars: OptimizerStepScalars,
) -> Result<(), Box<dyn std::error::Error>> {
    let parameter = Tensor::from_data(TensorData::new(vec![1.0_f32], [1]), (device, DType::F32));
    let gradient = Tensor::from_data(TensorData::new(vec![0.5_f32], [1]), (device, DType::F32));
    let zero = Tensor::<1>::zeros([1], (device, DType::F32));
    let transition = apply_adamw(
        AdamProgramInput {
            active: None,
            parameter,
            gradient,
            current_first: zero.clone(),
            current_second: zero,
            next_first_products: Tensor::full([1], scalars.beta_one(), (device, DType::F32)),
            next_second_products: Tensor::full([1], scalars.beta_two(), (device, DType::F32)),
        },
        scalars,
        true,
    );
    let mut boundary = Transaction::default()
        .register(transition.parameter)
        .register(transition.first_moment)
        .register(transition.second_moment)
        .register(transition.status)
        .try_execute()?
        .into_iter();
    assert_eq!(first_binary32_bits(&mut boundary)?, &[0x3f7d_2f1b]);
    assert_eq!(first_binary32_bits(&mut boundary)?, &[0x3d4c_ccd0]);
    assert_eq!(first_binary32_bits(&mut boundary)?, &[0x3983_1200]);
    assert!(read_device_status(
        &boundary.next().ok_or("missing status")?
    )?);
    assert!(boundary.next().is_none());
    Ok(())
}

fn first_binary32_bits(
    boundary: &mut impl Iterator<Item = TensorData>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    Ok(boundary
        .next()
        .ok_or("missing binary32 value")?
        .as_slice::<f32>()?
        .iter()
        .map(|value| value.to_bits())
        .collect())
}
