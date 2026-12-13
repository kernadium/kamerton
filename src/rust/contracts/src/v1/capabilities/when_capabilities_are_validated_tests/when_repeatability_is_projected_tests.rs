//! Discovery declares repeatability without fabricating assessed evidence.

use super::{ROUTE, capabilities_to_json, registry, result};
use crate::v1::{
    CapabilitiesResult, ProtocolJsonValue, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus, educational_fp32_execution,
};
use std::error::Error;

#[test]
fn should_publish_repeatability_when_resident_observations_are_absent() -> Result<(), Box<dyn Error>>
{
    // Given: complete device metadata and an admitted route whose residency has not been started.
    let registry = registry()?;
    let base = result(&registry, ROUTE, None)?;
    let route = educational_fp32_execution();
    let residency = TrainingStateResidencyInventory::new(
        std::slice::from_ref(&route),
        vec![TrainingStateResidencyRow::new(
            route.clone(),
            TrainingStateResidencyStatus::NotStarted,
        )],
    )?;
    let expected = residency.default_repeatability_to_protocol_json();
    let result = CapabilitiesResult::new(
        base.dtype_denominator_id(),
        base.selftest_fixture_roster_sha256(),
        base.device_rows().to_vec(),
        base.predicate_rows().to_vec(),
        residency,
        &registry,
    )?;
    // When: the actual shared discovery serializer projects the validated result.
    let ProtocolJsonValue::Object(fields) = capabilities_to_json(&result) else {
        return Err("capabilities object".into());
    };
    // Then: declaration is mandatory despite unassessed residency, and no experiment is invented.
    assert_eq!(
        fields
            .iter()
            .find(|(name, _)| name.as_ref() == "repeatability")
            .map(|(_, value)| value),
        Some(&expected)
    );
    assert!(
        fields
            .iter()
            .all(|(name, _)| name.as_ref() != "resident_forward_sequence")
    );
    assert!(result.resident_forward_sequence().is_none());
    Ok(())
}
