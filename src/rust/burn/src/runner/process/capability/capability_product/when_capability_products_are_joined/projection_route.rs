//! Literal route assertions for the existing synthetic capability product control.

use super::*;

pub(super) fn assert_requested_projection_route(
    document: &ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    // Literal requested matrix selection, never inferred executed-ISA evidence.
    let runtime = field(document, "runtime_observation").ok_or("runtime absent")?;
    let projection = field(&runtime, "projection_route").ok_or("projection route absent")?;
    assert_eq!(
        field(&projection, "resolved"),
        Some(ProtocolJsonValue::String(
            "cubek_multilevel_simple_cyclic_mma".into()
        ))
    );
    assert_eq!(
        field(&projection, "native_matrix_route_use"),
        Some(ProtocolJsonValue::Null)
    );
    assert_eq!(
        field(&projection, "fp32_input_strategy"),
        Some(ProtocolJsonValue::String(
            "unchanged_library_default_resolved_kernel_not_observable".into()
        ))
    );
    assert_eq!(
        field(&projection, "default_route_retest_policy"),
        Some(ProtocolJsonValue::String(
            "each_CubeCL_compiler_or_ROCm_upgrade_return_only_after_default_passes_full_tests"
                .into()
        ))
    );
    Ok(())
}
