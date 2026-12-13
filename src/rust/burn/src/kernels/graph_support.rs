//! Explicit Burn CPU and GPU devices; neither route is an implicit fallback.

#[cfg(any(feature = "cpu", feature = "rocm", test))]
use burn::tensor::Device;

#[cfg(any(feature = "cpu", test))]
pub(crate) fn cpu_autodiff_device() -> Device {
    Device::flex().autodiff()
}

#[cfg(feature = "rocm")]
pub(crate) fn rocm_autodiff_device(device_index: usize) -> Device {
    Device::rocm(device_index).autodiff()
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) fn fusion_is_enabled(uses_rocm_runtime: bool) -> bool {
    cfg!(feature = "fusion") && uses_rocm_runtime
}

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
mod when_fusion_route_is_selected_tests {
    use super::fusion_is_enabled;
    use rstest::rstest;

    #[cfg(feature = "fusion")]
    const EXPECTED_ROCM_FUSION: bool = true;
    #[cfg(not(feature = "fusion"))]
    const EXPECTED_ROCM_FUSION: bool = false;

    #[rstest]
    #[case::host_flex(false, false)]
    #[case::selected_rocm(true, EXPECTED_ROCM_FUSION)]
    fn should_select_only_compiled_fusion_for_the_resolved_runtime_route(
        #[case] uses_rocm_runtime: bool,
        #[case] expected: bool,
    ) {
        // Given: a caller-resolved route flag and an independent compile-cut truth table.
        // When: kernel support selects fusion without consulting an engine or device.
        let selected = fusion_is_enabled(uses_rocm_runtime);
        // Then: Flex remains eager and ROCm uses fusion only in the fusion-enabled cut.
        assert_eq!(selected, expected);
    }
}
