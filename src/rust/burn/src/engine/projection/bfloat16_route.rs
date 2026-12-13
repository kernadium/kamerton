//! Explicit internal HIP BF16 route selection.
//!
//! Auto's rocWMMA type mismatch and manual WMMA's exact cancellation failure are retained.
//! Production selects public manual MMA; exact-value wiring witnesses explicitly select SimpleUnit.
//! The matrix route must pass its own unchanged TOL/acceptance; the saved plain route is not evidence
//! for it. No Auto, vendor patch, runtime fallback or global test override.

use burn::backend::cubecl::dtype_to_storage_type;
use burn::tensor::DType;
use burn_cubecl::{
    CubeDevice,
    kernel::matmul::{MatmulStrategy, matmul as library_matmul},
    tensor::CubeTensor,
};
use cubek::{
    matmul::{
        definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError},
        multi_level, strategy,
    },
    std::InputBinding,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Bfloat16Route {
    #[default]
    Matrix,
    #[cfg(test)]
    ExactWiring,
}

/// The actual source-selected provider route, not emitted native-instruction proof.
pub(crate) fn selected_route(
    hip_device: bool,
    left: DType,
    right: DType,
    route: Bfloat16Route,
) -> &'static str {
    if uses_explicit_bf16_route(hip_device, left, right) {
        match route {
            Bfloat16Route::Matrix => "cubek_multilevel_simple_cyclic_mma",
            #[cfg(test)]
            Bfloat16Route::ExactWiring => "cubek_multilevel_simple_unit_non_matrix",
        }
    } else {
        "burn_cubecl_library_default"
    }
}

fn uses_explicit_bf16_route(hip_device: bool, left: DType, right: DType) -> bool {
    hip_device && left == DType::BF16 && right == DType::BF16
}

/// Uses the explicitly selected public route only for HIP BF16 operands, regardless of output dtype.
pub(super) fn matmul(
    left: CubeTensor,
    right: CubeTensor,
    output: CubeTensor,
    route: Bfloat16Route,
) -> Result<CubeTensor, MatmulSetupError> {
    let hip_device = matches!(&left.device, CubeDevice::Hip(_));
    if !uses_explicit_bf16_route(hip_device, left.dtype, right.dtype) {
        let output_dtype = output.dtype;
        return library_matmul(
            left,
            right,
            Some(output),
            MatmulStrategy::default(),
            output_dtype,
        );
    }
    // This is the same strided binding and type derivation as Burn's nonquantized launcher.
    // BF16 inputs remain BF16; FP32 register/stage accumulation precedes the declared output store.
    let mut elements = elements_for(left.dtype, right.dtype, output.dtype);
    let left = InputBinding::new(left.binding(), elements.lhs_global);
    let right = InputBinding::new(right.binding(), elements.rhs_global);
    let selected = match route {
        Bfloat16Route::Matrix => multi_level::Strategy::SimpleCyclicMma(Default::default()),
        #[cfg(test)]
        Bfloat16Route::ExactWiring => multi_level::Strategy::SimpleUnit(Default::default()),
    };
    let strategy = strategy::Strategy::MultiLevel(selected);
    cubek::matmul::launch::launch_ref(
        &strategy,
        &output.client,
        left,
        right,
        output.clone().binding(),
        &mut elements,
    )?;
    Ok(output)
}

fn elements_for(left: DType, right: DType, output: DType) -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(left),
        rhs: dtype_to_storage_type(right),
        out: dtype_to_storage_type(output),
    })
}

#[cfg(test)]
mod when_simple_unit_is_selected_tests;
