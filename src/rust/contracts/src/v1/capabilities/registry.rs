//! Immutable caller-supplied capability-predicate registrations.

use super::scalar_validation::{CapabilityContractError, require_dtype, require_identity};

/// Candidate values for one provider-route capability predicate registration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityPredicateRegistrationValues {
    /// Exact `engine.backend.provider` route governed by this predicate.
    pub provider_route_id: Box<str>,
    /// Denominator dtype for a dtype predicate, or none for a provider-wide predicate.
    pub dtype: Option<Box<str>>,
    /// Registered predicate kind.
    pub predicate_kind: Box<str>,
    /// Route-qualified stable predicate identity.
    pub predicate_id: Box<str>,
    /// Evidence provenance class used to evaluate the predicate.
    pub evaluation_classification: Box<str>,
    /// Stable refusal reason when the predicate evaluates false.
    pub unsupported_reason_code: Box<str>,
}

/// One validated capability predicate registration supplied by the composing engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityPredicateRegistration {
    values: CapabilityPredicateRegistrationValues,
}

impl CapabilityPredicateRegistration {
    /// Validates and owns one projection-neutral predicate registration.
    pub fn new(
        values: CapabilityPredicateRegistrationValues,
    ) -> Result<Self, CapabilityContractError> {
        require_identity(&values.provider_route_id)?;
        if let Some(dtype) = &values.dtype {
            require_dtype(dtype)?;
        }
        require_identity(&values.predicate_kind)?;
        require_identity(&values.predicate_id)?;
        require_identity(&values.unsupported_reason_code)?;
        if !matches!(
            values.evaluation_classification.as_ref(),
            "runtime_query" | "compile_target" | "measured_for_named_target"
        ) {
            return Err(CapabilityContractError::new(
                "invalid_evaluation_classification",
                "predicate evaluation classification is outside the closed provenance classes",
            ));
        }
        let expected = compose_predicate_id(
            &values.provider_route_id,
            values.dtype.as_deref(),
            &values.predicate_kind,
        );
        if values.predicate_id.as_ref() != expected {
            return Err(CapabilityContractError::new(
                "predicate_id_mismatch",
                "predicate identity does not bind its provider route, dtype, and kind",
            ));
        }
        Ok(Self { values })
    }

    /// Returns the exact provider route.
    #[must_use]
    pub fn provider_route_id(&self) -> &str {
        &self.values.provider_route_id
    }

    /// Returns the optional denominator dtype.
    #[must_use]
    pub fn dtype(&self) -> Option<&str> {
        self.values.dtype.as_deref()
    }

    /// Returns the registered predicate kind.
    #[must_use]
    pub fn predicate_kind(&self) -> &str {
        &self.values.predicate_kind
    }

    /// Returns whether this registration is one of the successor's three dtype questions.
    #[must_use]
    pub fn is_dtype_answer(&self) -> bool {
        matches!(self.dtype(), Some("bf16" | "fp32"))
            && matches!(
                self.predicate_kind(),
                "type_present" | "library_accelerated" | "native_matrix_core_on_this_device"
            )
    }

    /// Returns the route-qualified predicate identity.
    #[must_use]
    pub fn predicate_id(&self) -> &str {
        &self.values.predicate_id
    }

    /// Returns the required evidence provenance class.
    #[must_use]
    pub fn evaluation_classification(&self) -> &str {
        &self.values.evaluation_classification
    }

    /// Returns the registration-owned false reason.
    #[must_use]
    pub fn unsupported_reason_code(&self) -> &str {
        &self.values.unsupported_reason_code
    }
}

/// Immutable registry used by contracts to authenticate engine-owned predicate choices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityRegistry {
    registrations: Box<[CapabilityPredicateRegistration]>,
}

impl CapabilityRegistry {
    /// Owns a nonempty, unique registry in canonical predicate-id order.
    pub fn new(
        mut registrations: Vec<CapabilityPredicateRegistration>,
    ) -> Result<Self, CapabilityContractError> {
        if registrations.is_empty() {
            return Err(CapabilityContractError::new(
                "empty_capability_registry",
                "capability predicate registry must be nonempty",
            ));
        }
        registrations.sort_by(|left, right| left.predicate_id().cmp(right.predicate_id()));
        if registrations
            .windows(2)
            .any(|pair| pair[0].predicate_id() == pair[1].predicate_id())
        {
            return Err(CapabilityContractError::new(
                "duplicate_predicate_registration",
                "capability predicate registration identity is duplicated",
            ));
        }
        Ok(Self {
            registrations: registrations.into_boxed_slice(),
        })
    }

    /// Returns all registrations in canonical predicate-id order.
    #[must_use]
    pub fn registrations(&self) -> &[CapabilityPredicateRegistration] {
        &self.registrations
    }

    /// Resolves one exact registered predicate identity.
    pub fn require(
        &self,
        predicate_id: &str,
    ) -> Result<&CapabilityPredicateRegistration, CapabilityContractError> {
        self.registrations
            .binary_search_by(|registration| registration.predicate_id().cmp(predicate_id))
            .map(|index| &self.registrations[index])
            .map_err(|_| {
                CapabilityContractError::new(
                    "unregistered_capability_predicate",
                    "capability predicate identity is not registered",
                )
            })
    }

    pub(crate) fn require_tuple(
        &self,
        provider_route_id: &str,
        dtype: Option<&str>,
        predicate_kind: &str,
    ) -> Result<&CapabilityPredicateRegistration, CapabilityContractError> {
        self.require(&compose_predicate_id(
            provider_route_id,
            dtype,
            predicate_kind,
        ))
    }
}

/// Forms the frozen route-qualified predicate identity.
#[must_use]
pub(super) fn compose_predicate_id(
    provider_route_id: &str,
    dtype: Option<&str>,
    predicate_kind: &str,
) -> String {
    match dtype {
        Some(dtype) => format!("{provider_route_id}.{dtype}.{predicate_kind}"),
        None => format!("{provider_route_id}.{predicate_kind}"),
    }
}
