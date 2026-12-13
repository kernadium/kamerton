//! Engine-owned capability decisions without runner or protocol representations.

use kamerton_contracts::v1::ElementDataType;

use crate::kernels::EducationalExecutionProfile;
use crate::random_number_generation::{StrictNormalMath, StrictScalarAssessment};

/// One educational-engine data-type capability decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EducationalDataTypeCapability {
    data_type: ElementDataType,
    type_present: bool,
    library_accelerated: kamerton_contracts::v1::CapabilityAnswer,
    native_matrix_core_on_this_device: kamerton_contracts::v1::CapabilityAnswer,
}

impl EducationalDataTypeCapability {
    /// Returns the semantic data-type identity.
    #[must_use]
    pub const fn data_type(self) -> ElementDataType {
        self.data_type
    }

    /// Returns whether this Rust implementation has a concrete storage type.
    #[must_use]
    pub const fn type_present(self) -> bool {
        self.type_present
    }

    /// Returns the acceleration answer, unclaimed without bound route proof.
    #[must_use]
    pub const fn library_accelerated(self) -> kamerton_contracts::v1::CapabilityAnswer {
        self.library_accelerated
    }

    /// Returns native matrix-unit use/non-use, unclaimed without bound instruction proof.
    #[must_use]
    pub const fn native_matrix_core_on_this_device(
        self,
    ) -> kamerton_contracts::v1::CapabilityAnswer {
        self.native_matrix_core_on_this_device
    }
}

/// Immutable capability values produced by the Rust educational engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EducationalCapabilitySnapshot {
    strict_scalar_assessment:
        Result<StrictScalarAssessment, crate::random_number_generation::RandomInputError>,
    strict_scalar_semantics_supported: bool,
    strict_scalar_provider_identity: Option<&'static str>,
    data_type_capabilities: [EducationalDataTypeCapability; 2],
}

impl EducationalCapabilitySnapshot {
    #[cfg(test)]
    pub(crate) fn with_failed_assessment_control(
        mut self,
        assessment: StrictScalarAssessment,
    ) -> Self {
        self.strict_scalar_semantics_supported = assessment.supported();
        self.strict_scalar_provider_identity =
            assessment.supported().then_some(StrictNormalMath::IDENTITY);
        self.strict_scalar_assessment = Ok(assessment);
        self
    }

    /// Returns every actual ordered scalar witness, or the actual assessment refusal.
    pub(crate) fn strict_scalar_assessment(
        &self,
    ) -> Result<&StrictScalarAssessment, crate::random_number_generation::RandomInputError> {
        self.strict_scalar_assessment
            .as_ref()
            .map_err(|error| *error)
    }

    /// Returns whether the frozen strict scalar witness battery passed on this runtime.
    #[must_use]
    pub const fn strict_scalar_semantics_supported(&self) -> bool {
        self.strict_scalar_semantics_supported
    }

    /// Returns the admitted strict scalar provider identity only when its battery passed.
    #[must_use]
    pub const fn strict_scalar_provider_identity(&self) -> Option<&'static str> {
        self.strict_scalar_provider_identity
    }

    /// Returns the complete fixed-order bf16 and fp32 capability denominator.
    #[must_use]
    pub const fn data_type_capabilities(&self) -> &[EducationalDataTypeCapability; 2] {
        &self.data_type_capabilities
    }

    /// Returns whether this engine exposes runtime topology facts.
    #[must_use]
    pub const fn runtime_topology_exposed(&self) -> bool {
        false
    }

    /// Returns whether this engine implements a vector-instruction route.
    #[must_use]
    pub const fn vector_instruction_route_present(&self) -> bool {
        false
    }

    /// Returns whether this engine implements a software-managed shared-memory route.
    #[must_use]
    pub const fn software_managed_shared_memory_route_present(&self) -> bool {
        false
    }
}

pub(super) fn query_educational_capabilities(
    profile: EducationalExecutionProfile,
) -> EducationalCapabilitySnapshot {
    require_known_profile(profile);
    let strict_scalar_assessment = StrictNormalMath::assess();
    let strict_scalar_semantics_supported = strict_scalar_assessment
        .as_ref()
        .is_ok_and(StrictScalarAssessment::supported);
    EducationalCapabilitySnapshot {
        strict_scalar_assessment,
        strict_scalar_semantics_supported,
        strict_scalar_provider_identity: strict_scalar_semantics_supported
            .then_some(StrictNormalMath::IDENTITY),
        data_type_capabilities: [
            capability(ElementDataType::BFloat16, true),
            capability(ElementDataType::Binary32, true),
        ],
    }
}

const fn capability(
    data_type: ElementDataType,
    type_present: bool,
) -> EducationalDataTypeCapability {
    EducationalDataTypeCapability {
        data_type,
        type_present,
        library_accelerated: kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
        native_matrix_core_on_this_device: kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
    }
}

const fn require_known_profile(profile: EducationalExecutionProfile) {
    match profile {
        EducationalExecutionProfile::Binary32Diagnostic
        | EducationalExecutionProfile::BFloat16Conformance => {}
    }
}
