//! Capability admission: the registered predicates that govern one ordinary verb, evaluated on
//! the requested device before it executes, exactly as `capabilities` reports them.
//!
//! Every verb needs an observed target. `init` also needs the host strict scalar semantics its
//! normal sampler relies on; `forward` and `backward` need rust_cubecl's storage path for the requested
//! activation dtype. A false predicate refuses with exit 5 under its own registration.

use crate::engine::CubeClRuntimeRoute;

use super::capability_application::observe;
use super::capability_refusal::CapabilityDenial;
use super::capability_registry::{DATA_TYPES, STRICT_SCALAR};
use super::operation_failure::OperationFailure;
use super::runtime_adapter::run_on_route;
use super::verb_publication::StateVerb;
use kamerton_configuration::AdmittedConfiguration;

/// What one verb needs from the requested device beyond an observed target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CapabilityRequirement<'a> {
    /// Host strict scalar semantics.
    StrictScalar,
    /// rust_cubecl's executed storage path for one activation dtype identifier.
    Storage(&'a str),
}

/// Observes the requested device once and decides the requirement on its executed facts.
pub(super) fn admit(
    route: CubeClRuntimeRoute,
    requirement: CapabilityRequirement<'_>,
) -> Result<(), OperationFailure> {
    let snapshot = observe(route).map_err(OperationFailure::refused)?;
    let presence = DATA_TYPES
        .map(|dtype| super::capability_result::dtype_answer(&snapshot, dtype, "type_present"));
    decide(
        route,
        snapshot.strict_scalar_semantics_supported(),
        presence,
        requirement,
    )
}

/// Decides one requirement from executed facts: strict scalar support and presence per dtype
/// in denominator order.
pub(super) fn decide(
    route: CubeClRuntimeRoute,
    strict_scalar_supported: bool,
    presence: [kamerton_contracts::v1::CapabilityAnswer; 2],
    requirement: CapabilityRequirement<'_>,
) -> Result<(), OperationFailure> {
    match requirement {
        CapabilityRequirement::StrictScalar if strict_scalar_supported => Ok(()),
        CapabilityRequirement::StrictScalar => {
            Err(OperationFailure::refused(CapabilityDenial::new(
                route,
                None,
                STRICT_SCALAR,
                "the host strict scalar witness battery did not pass in this process",
            )))
        }
        CapabilityRequirement::Storage(dtype) => {
            let answer = DATA_TYPES
                .iter()
                .zip(presence)
                .find_map(|(candidate, answer)| (*candidate == dtype).then_some(answer));
            match answer {
                Some(kamerton_contracts::v1::CapabilityAnswer::Proven(true)) => Ok(()),
                Some(kamerton_contracts::v1::CapabilityAnswer::Proven(false)) => {
                    Err(OperationFailure::refused(CapabilityDenial::new(
                        route,
                        Some(dtype),
                        "type_present",
                        format!(
                            "rust_cubecl's {dtype} storage witness did not pass on the requested device"
                        ),
                    )))
                }
                _ => Err(OperationFailure::failed(format!(
                    "rust_cubecl's {dtype} storage witness did not complete on the requested device"
                ))),
            }
        }
    }
}

/// The device part of one state-consuming verb: the work it does on the resolved device.
pub(super) trait StateRun {
    /// What the run hands to publication.
    type Product;

    /// Runs the verb on `device`, recording in `verb` the source state configuration it admits.
    fn run(
        &self,
        device: &cubecl::Device,
        configuration: AdmittedConfiguration,
        verb: &mut StateVerb<'_>,
    ) -> Result<Self::Product, OperationFailure>;
}

/// Runs one admitted state verb on its resolved runtime route: the test-only CPU reference and a
/// build without the offered accelerator refuse, and a compiled route runs with panics contained.
pub(super) fn run_state_verb<Inputs: StateRun>(
    runtime_route: CubeClRuntimeRoute,
    configuration: AdmittedConfiguration,
    inputs: &Inputs,
    verb: &mut StateVerb<'_>,
) -> Result<Inputs::Product, OperationFailure> {
    run_on_route(runtime_route, "the operation", |device| {
        inputs.run(device, configuration, verb)
    })
}
