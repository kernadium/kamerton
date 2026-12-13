//! Behavior tests for engine-owned capability decisions.

use kamerton_contracts::v1::{CapabilityAnswer, ElementDataType};
use rstest::rstest;

use super::query_capabilities;
use crate::kernels::EducationalExecutionProfile;

#[rstest]
#[case::binary32_diagnostic(EducationalExecutionProfile::Binary32Diagnostic)]
#[case::bfloat16_conformance(EducationalExecutionProfile::BFloat16Conformance)]
fn should_report_only_proved_routes_when_known_profile_is_queried(
    #[case] profile: EducationalExecutionProfile,
) {
    // Given: one closed execution profile accepted by the educational kernels.

    // When: the engine evaluates its own capability surface.
    let observed = query_capabilities(profile);

    // Then: storage support is exact and no absent acceleration or topology route is claimed.
    let rows = observed.data_type_capabilities();
    assert_eq!(rows.len(), 2);
    for (row, expected_type) in rows
        .iter()
        .zip([ElementDataType::BFloat16, ElementDataType::Binary32])
    {
        assert_eq!(
            (
                row.data_type(),
                row.type_present(),
                row.library_accelerated(),
                row.native_matrix_core_on_this_device(),
            ),
            (
                expected_type,
                true,
                CapabilityAnswer::NotClaimed,
                CapabilityAnswer::NotClaimed,
            )
        );
    }
    assert!(!observed.runtime_topology_exposed());
    assert!(!observed.vector_instruction_route_present());
    assert!(!observed.software_managed_shared_memory_route_present());
    assert!(observed.strict_scalar_semantics_supported());
    assert!(observed.strict_scalar_provider_identity().is_some());
}
