//! Shared output-typed projection over Burn's selected Flex or ROCm backend.

use std::sync::{Arc, OnceLock};

use burn::backend::autodiff::{
    Autodiff,
    checkpoint::strategy::CheckpointStrategy,
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, binary},
};
use burn::backend::ops::FloatTensorOps;
use burn::backend::{
    Backend, Dispatch, Flex, TensorMetadata, backend_extension, tensor::FloatTensor,
};
use burn::tensor::{DType, FloatDType, Tensor};
#[cfg(feature = "rocm")]
use burn_cubecl::{
    CubeBackend,
    kernel::matmul::{MatmulStrategy, init_matmul_output},
    ops::numeric::zeros_client,
};

#[cfg(feature = "rocm")]
pub(crate) mod bfloat16_route;

pub(crate) const CPU_PROJECTION_ROUTE: &str = "burn_flex_fp32_gemm_then_selected_output_store";

/// Describes the actual compiled Burn selector, not a resolved CubeK kernel or emitted ISA.
pub(crate) fn requested_projection_route(backend: &str) -> &'static str {
    if backend == "burn_flex" {
        return CPU_PROJECTION_ROUTE;
    }
    #[cfg(feature = "rocm")]
    if matches!(MatmulStrategy::default(), MatmulStrategy::Cube) {
        return "burn_cubecl_default_cube_cubek_auto";
    }
    "burn_cubecl_default_selector_not_admitted"
}

/// Source-selected BF16 route only; not emitted ISA or numerical qualification.
pub(crate) fn resolved_bfloat16_projection_route(backend: &str) -> &'static str {
    #[cfg(feature = "rocm")]
    if backend == "burn_rocm" {
        return bfloat16_route::selected_route(
            true,
            DType::BF16,
            DType::BF16,
            bfloat16_route::Bfloat16Route::default(),
        );
    }
    let _backend = backend;
    "not_observable_from_public_library_result"
}

#[derive(Clone, Debug, Default)]
pub(super) struct ProjectionContext {
    first_detail: Arc<OnceLock<String>>,
    completed: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(feature = "rocm")]
    route: bfloat16_route::Bfloat16Route,
}

impl ProjectionContext {
    pub(super) fn completed(&self) -> u64 {
        self.completed.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn complete(&self) {
        self.completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn next_call(&self) -> Self {
        Self {
            first_detail: Arc::new(OnceLock::new()),
            ..self.clone()
        }
    }
    #[cfg(feature = "rocm")]
    pub(super) fn for_route(route: bfloat16_route::Bfloat16Route) -> Self {
        Self {
            route,
            ..Self::default()
        }
    }

    #[cfg(all(test, feature = "rocm"))]
    pub(super) fn exact_wiring() -> Self {
        Self::for_route(bfloat16_route::Bfloat16Route::ExactWiring)
    }

    #[cfg(any(feature = "rocm", test))]
    fn record(&self, detail: String) {
        let _already_recorded = self.first_detail.set(detail);
    }

    pub(super) fn detail(&self) -> Option<String> {
        self.first_detail.get().cloned()
    }
}

#[cfg_attr(all(test, feature = "rocm"), backend_extension(Cube, Flex))]
#[cfg_attr(all(test, not(feature = "rocm")), backend_extension(Flex))]
trait OutputTypedMatmulBackend: Backend {
    fn output_typed_matmul(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        output_data_type: DType,
        failures: ProjectionContext,
    ) -> FloatTensor<Self>;
}

#[cfg(feature = "rocm")]
impl OutputTypedMatmulBackend for CubeBackend {
    fn output_typed_matmul(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        output_data_type: DType,
        failures: ProjectionContext,
    ) -> FloatTensor<Self> {
        let output = init_matmul_output(&left, &right, output_data_type);
        let result =
            if left.qparams.is_some() || right.qparams.is_some() {
                Err("projection received a quantized operand".to_owned())
            } else {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    bfloat16_route::matmul(left, right, output.clone(), failures.route)
                }))
                .map_err(|panic| {
                    let detail = panic.downcast_ref::<String>().cloned().or_else(|| {
                        panic
                            .downcast_ref::<&str>()
                            .map(|detail| (*detail).to_owned())
                    });
                    // Pinned CubeK Auto converts these two setup errors to string panics.
                    // Do not relabel arbitrary implementation/launch panics as unsupported paths.
                    match detail {
                    Some(detail) if detail.starts_with(
                        "Unable to launch matmul because the config is invalid:"
                    ) || detail.starts_with(
                        "Unable to launch matmul because could not find supported vector size:"
                    ) => detail,
                    _ => std::panic::resume_unwind(panic),
                }
                })
                .and_then(|result| result.map_err(|error| format!("{error:?}")))
            };
        if let Err(detail) = result {
            failures.record(format!(
                "Burn output-typed projection setup refused: {detail}"
            ));
            return zeros_client(
                output.client.clone(),
                output.device.clone(),
                output.shape(),
                output.dtype,
            );
        }
        failures.complete();
        output
    }
}

impl OutputTypedMatmulBackend for Flex {
    fn output_typed_matmul(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        output_data_type: DType,
        failures: ProjectionContext,
    ) -> FloatTensor<Self> {
        // Exact widening of already-stored operands preserves the model's compute boundary.
        // Flex's own GEMM accumulates in FP32; only the declared output store rounds.
        let left = Self::float_cast(left, FloatDType::F32);
        #[cfg(all(test, feature = "cpu"))]
        super::cached_primitives::preparation_observation::flex_weight(right.dtype());
        let right = Self::float_cast(right, FloatDType::F32);
        let output = Self::float_matmul(left, right);
        let dtype = if output_data_type == DType::BF16 {
            FloatDType::BF16
        } else {
            FloatDType::F32
        };
        let output = Self::float_cast(output, dtype);
        failures.complete();
        output
    }
}

#[cfg(feature = "fusion")]
mod fusion {
    use core::marker::PhantomData;

    use burn::backend::ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};
    use burn::tensor::Shape;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };

    use burn::backend::{TensorMetadata, tensor::FloatTensor};
    use burn::tensor::DType;

    use super::{OutputTypedMatmulBackend, ProjectionContext};

    #[derive(Debug)]
    struct OutputTypedMatmulOperation<Backend> {
        description: CustomOpIr,
        failures: ProjectionContext,
        backend: PhantomData<Backend>,
    }

    impl<Backend> OutputTypedMatmulOperation<Backend> {
        const fn new(description: CustomOpIr, failures: ProjectionContext) -> Self {
            Self {
                description,
                failures,
                backend: PhantomData,
            }
        }
    }

    impl<Backend> Operation<Backend::FusionRuntime> for OutputTypedMatmulOperation<Backend>
    where
        Backend: FusionBackend + OutputTypedMatmulBackend,
    {
        fn execute(
            &self,
            handles: &mut HandleContainer<<Backend::FusionRuntime as FusionRuntime>::FusionHandle>,
        ) -> Result<(), burn_fusion::ExecutionError> {
            let ([left, right], [output]) = self.description.as_fixed();
            let left = handles.get_float_tensor::<Backend>(left);
            let right = handles.get_float_tensor::<Backend>(right);
            let result =
                Backend::output_typed_matmul(left, right, output.dtype, self.failures.clone());
            handles.register_float_tensor::<Backend>(&output.id, result);
            Ok(())
        }
    }

    impl<Backend> OutputTypedMatmulBackend for Fusion<Backend>
    where
        Backend: FusionBackend + OutputTypedMatmulBackend,
    {
        fn output_typed_matmul(
            left: FloatTensor<Self>,
            right: FloatTensor<Self>,
            output_data_type: DType,
            failures: ProjectionContext,
        ) -> FloatTensor<Self> {
            let rows = left.shape()[0];
            let columns = right.shape()[1];
            let client = left.client.clone();
            let output = TensorIr::uninit(
                client.create_empty_handle(),
                Shape::new([rows, columns]),
                output_data_type,
            );
            let description = CustomOpIr::new(
                "kamerton_output_typed_matmul",
                &[left.into_ir(), right.into_ir()],
                &[output],
            );
            client
                .register(
                    StreamId::current(),
                    OperationIr::Custom(description.clone()),
                    OutputTypedMatmulOperation::<Backend>::new(description, failures),
                )
                .output()
        }
    }
}

#[cfg_attr(feature = "rocm", backend_extension(Cube, Flex, Autodiff))]
#[cfg_attr(not(feature = "rocm"), backend_extension(Flex, Autodiff))]
trait StoredProjectionBackend: Backend {
    fn stored_projection(
        normalized: FloatTensor<Self>,
        transposed_weight: FloatTensor<Self>,
        failures: ProjectionContext,
        output_dtype: DType,
    ) -> FloatTensor<Self>;
    fn cached_projection(
        normalized: FloatTensor<Self>,
        transposed_weight: FloatTensor<Self>,
        output: FloatTensor<Self>,
        failures: ProjectionContext,
    ) -> FloatTensor<Self>;
}

macro_rules! impl_direct_stored_projection {
    ([$($generics:tt)*] $backend:ty $(where $($bound:tt)+)?) => {
        impl<$($generics)*> StoredProjectionBackend for $backend $(where $($bound)+)? {
            fn stored_projection(
                normalized: FloatTensor<Self>,
                transposed_weight: FloatTensor<Self>,
                failures: ProjectionContext,
                output_dtype: DType,
            ) -> FloatTensor<Self> {
                Self::output_typed_matmul(normalized, transposed_weight, output_dtype, failures)
            }

            fn cached_projection(
                _normalized: FloatTensor<Self>,
                _transposed_weight: FloatTensor<Self>,
                output: FloatTensor<Self>,
                _failures: ProjectionContext,
            ) -> FloatTensor<Self> {
                output
            }
        }
    };
}

#[cfg(feature = "rocm")]
impl_direct_stored_projection!([] CubeBackend);

impl_direct_stored_projection!([] Flex);

#[cfg(feature = "fusion")]
impl_direct_stored_projection!(
    [Backend] burn_fusion::Fusion<Backend>
    where
        Backend: burn_fusion::FusionBackend + OutputTypedMatmulBackend
);

mod adjoint;

impl<Base, Strategy> StoredProjectionBackend for Autodiff<Base, Strategy>
where
    Base: Backend + OutputTypedMatmulBackend,
    Strategy: CheckpointStrategy,
{
    fn stored_projection(
        normalized: FloatTensor<Self>,
        transposed_weight: FloatTensor<Self>,
        failures: ProjectionContext,
        output_dtype: DType,
    ) -> FloatTensor<Self> {
        adjoint::bind::<Base, Strategy>(normalized, transposed_weight, failures, output_dtype, None)
    }

    fn cached_projection(
        normalized: FloatTensor<Self>,
        transposed_weight: FloatTensor<Self>,
        output: FloatTensor<Self>,
        failures: ProjectionContext,
    ) -> FloatTensor<Self> {
        let output_dtype = output.dtype();
        adjoint::bind::<Base, Strategy>(
            normalized,
            transposed_weight,
            failures,
            output_dtype,
            Some(output.into_primitive()),
        )
    }
}

pub(super) fn project_stored(
    normalized: Tensor<2>,
    transposed_weight: Tensor<2>,
    failures: ProjectionContext,
) -> Tensor<2> {
    let output_dtype = normalized.dtype();
    project_with_dtype(normalized, transposed_weight, failures, output_dtype)
}

pub(super) fn project_with_dtype(
    normalized: Tensor<2>,
    transposed_weight: Tensor<2>,
    failures: ProjectionContext,
    output_dtype: DType,
) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as StoredProjectionBackend>::stored_projection(
        normalized.into_dispatch(),
        transposed_weight.into_dispatch(),
        failures,
        output_dtype,
    ))
}

pub(super) fn restore_projection(
    normalized: Tensor<2>,
    transposed_weight: Tensor<2>,
    output: Tensor<2>,
    failures: ProjectionContext,
) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as StoredProjectionBackend>::cached_projection(
        normalized.into_dispatch(),
        transposed_weight.into_dispatch(),
        output.into_dispatch(),
        failures,
    ))
}

#[cfg(test)]
pub(super) fn output_typed_matmul_for_provider_diagnostic(
    left: Tensor<2>,
    right: Tensor<2>,
    output_data_type: DType,
) -> (Tensor<2>, ProjectionContext) {
    // This helper is explicitly an exact-value provider wiring diagnostic.
    #[cfg(feature = "rocm")]
    let failures = ProjectionContext::exact_wiring();
    #[cfg(not(feature = "rocm"))]
    let failures = ProjectionContext::default();
    let output =
        Tensor::from_dispatch(<Dispatch as OutputTypedMatmulBackend>::output_typed_matmul(
            left.into_dispatch(),
            right.into_dispatch(),
            output_data_type,
            failures.clone(),
        ));
    (output, failures)
}

#[cfg(test)]
mod when_output_typed_projection_is_selected_tests;
