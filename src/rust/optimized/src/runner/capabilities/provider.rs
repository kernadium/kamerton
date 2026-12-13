//! Exact provider registrations and the executed portable-dispatch runtime observation.

use kamerton_contracts::v1::{
    CapabilityContractError, CapabilityPredicateRegistration,
    CapabilityPredicateRegistrationValues, CapabilityRegistry,
};
use kamerton_determinism::StrictScalarAssessment;

pub(super) const ROUTE: &str = "rust_optimized.cpu_native.project_owned_portable";
pub(super) const VECTOR: &str = "vector_instruction_route_present";
pub(super) const STRICT: &str = kamerton_host_runner::strict_scalar_assessment::KIND;
pub(super) const PORTABLE_QUERY: &str = "rust_optimized.runtime_query.pulp_arch_dispatch";
/// Evidence pointer of the lane count the portable route's executed dispatch selected.
pub(super) const PORTABLE_LANES_POINTER: &str = "/portable_runtime_query/selected_f32_lanes";

#[derive(Clone, Copy)]
pub(super) struct Provider {
    /// f32 lanes returned by executing the portable route's pulp dispatch; one means scalar.
    pub(super) portable_lanes: usize,
}

impl Provider {
    pub(super) const MISSING_PROOF: &str = "The selected Rust optimized route has no bound emitted-code or executed-counter proof establishing library acceleration or native matrix-unit use/non-use for this dtype.";

    /// Answers one registered question; only the BF16/FP32 library and matrix-unit questions
    /// may stay unclaimed, every provider question is an evidenced true or false.
    pub(super) fn answer(
        self,
        registration: &CapabilityPredicateRegistration,
        assessment: &StrictScalarAssessment,
    ) -> kamerton_contracts::v1::CapabilityAnswer {
        if registration.dtype().is_some()
            && matches!(
                registration.predicate_kind(),
                "library_accelerated" | "native_matrix_core_on_this_device"
            )
        {
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed
        } else {
            self.value(registration, assessment).into()
        }
    }
    pub(super) fn observe() -> Self {
        Self {
            // The same selection the portable engine composes with: pulp's runtime architecture
            // query, then its executed dispatch reporting the selected f32 lane count.
            portable_lanes: crate::backend_adapter::PortableOutputLanes::new().physical_lanes(),
        }
    }

    /// Whether the executed runtime query selected vector (more than one lane) code.
    pub(super) fn vector_route_present(self) -> bool {
        self.portable_lanes > 1
    }

    pub(super) fn registry(self) -> Result<CapabilityRegistry, CapabilityContractError> {
        let mut rows = Vec::new();
        for (dtype, kind, reason) in [
            (None, STRICT, "strict_scalar_semantics_not_supported"),
            (
                None,
                "software_managed_shared_memory_route_present",
                "software_managed_shared_memory_route_not_supported",
            ),
            (None, VECTOR, "vector_instruction_route_not_supported"),
        ] {
            rows.push(self.registration(dtype, kind, reason)?);
        }
        for dtype in ["bf16", "fp32"] {
            for (kind, reason) in [
                ("type_present", "dtype_not_present"),
                ("library_accelerated", "library_acceleration_not_supported"),
                (
                    "native_matrix_core_on_this_device",
                    "native_matrix_core_not_supported_on_this_device",
                ),
            ] {
                rows.push(self.registration(Some(dtype), kind, reason)?);
            }
        }
        CapabilityRegistry::new(rows)
    }

    fn registration(
        self,
        dtype: Option<&str>,
        kind: &str,
        reason: &str,
    ) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
        CapabilityPredicateRegistration::new(CapabilityPredicateRegistrationValues {
            provider_route_id: ROUTE.into(),
            dtype: dtype.map(Into::into),
            predicate_kind: kind.into(),
            predicate_id: self.predicate_id(dtype, kind).into(),
            evaluation_classification: if Self::is_runtime_query(kind) {
                "runtime_query"
            } else {
                "compile_target"
            }
            .into(),
            unsupported_reason_code: reason.into(),
        })
    }

    /// Strict-scalar and vector-route answers come from executed runtime queries.
    pub(super) fn is_runtime_query(kind: &str) -> bool {
        kind == STRICT || kind == VECTOR
    }

    pub(super) fn value(
        self,
        registration: &CapabilityPredicateRegistration,
        assessment: &StrictScalarAssessment,
    ) -> bool {
        match registration.predicate_kind() {
            STRICT => assessment.supported(),
            VECTOR => self.vector_route_present(),
            "type_present" => registration
                .dtype()
                .is_some_and(|dtype| dtype == "bf16" || dtype == "fp32"),
            _ => false,
        }
    }

    pub(super) fn predicate_id(self, dtype: Option<&str>, kind: &str) -> String {
        dtype.map_or_else(
            || format!("{ROUTE}.{kind}"),
            |dtype| format!("{ROUTE}.{dtype}.{kind}"),
        )
    }
}
