//! Admission of ordinary verbs on executed capability facts.

use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::capability_admission::{CapabilityRequirement, admit, decide};
use super::capability_registry::registry;

const HOST: CubeClRuntimeRoute = CubeClRuntimeRoute::CpuDiagnostic;

#[test]
fn should_admit_every_offered_storage_when_the_host_device_is_queried() {
    // Given: the host device and rust_cubecl's two offered activation dtypes.
    let requirements = [
        CapabilityRequirement::StrictScalar,
        CapabilityRequirement::Storage("bf16"),
        CapabilityRequirement::Storage("fp32"),
    ];

    // When: each requirement is admitted on executed facts.
    let admitted = requirements.map(|requirement| admit(HOST, requirement).is_ok());

    // Then: the host device satisfies all of them.
    assert_eq!(admitted, [true, true, true]);
}

#[test]
fn should_refuse_under_the_dtype_presence_predicate_when_its_witness_failed()
-> Result<(), Box<dyn Error>> {
    // Given: executed facts in which only binary32 storage is present.
    let presence = [false, true].map(kamerton_contracts::v1::CapabilityAnswer::Proven);

    // When: a bf16 verb and an fp32 verb are decided.
    let bfloat16 = decide(HOST, true, presence, CapabilityRequirement::Storage("bf16"));
    let binary32 = decide(HOST, true, presence, CapabilityRequirement::Storage("fp32"));

    // Then: bf16 refuses under its own registered predicate and reason; fp32 is admitted.
    let refusal = bfloat16
        .err()
        .ok_or("bf16 was admitted")?
        .denial
        .ok_or("false lacked capability denial")?
        .refusal(&registry()?)?;
    assert_eq!(
        refusal.capability_predicate_id(),
        "rust_cubecl.cubecl_cpu.project_owned_cubecl.bf16.type_present"
    );
    assert_eq!(refusal.reason_code(), "dtype_not_present");
    assert!(binary32.is_ok());
    Ok(())
}

#[test]
fn should_refuse_under_the_strict_scalar_predicate_when_the_battery_failed()
-> Result<(), Box<dyn Error>> {
    // Given: executed facts in which the host strict scalar battery did not pass.
    let presence = [true, true].map(kamerton_contracts::v1::CapabilityAnswer::Proven);

    // When: init's requirement is decided.
    let decided = decide(HOST, false, presence, CapabilityRequirement::StrictScalar);

    // Then: it refuses under the registered strict scalar predicate and reason.
    let refusal = decided
        .err()
        .ok_or("init was admitted")?
        .denial
        .ok_or("strict false lacked capability denial")?
        .refusal(&registry()?)?;
    assert_eq!(
        refusal.capability_predicate_id(),
        "rust_cubecl.cubecl_cpu.project_owned_cubecl.execution_environment_strict_scalar_semantics"
    );
    assert_eq!(
        refusal.reason_code(),
        "strict_scalar_semantics_not_supported"
    );
    Ok(())
}
