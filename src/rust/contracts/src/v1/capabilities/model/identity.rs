//! Device and predicate-reference identities.

use crate::v1::capabilities::registry::CapabilityRegistry;
use crate::v1::capabilities::scalar_validation::{CapabilityContractError, require_identity};

/// Closed projection-native target identity.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TargetIdentity {
    scheme: Box<str>,
    value: Box<str>,
}

impl TargetIdentity {
    /// Owns one nonempty projection-native scheme and exact observed value.
    pub fn new(
        scheme: impl Into<Box<str>>,
        value: impl Into<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        let scheme = scheme.into();
        let value = value.into();
        require_identity(&scheme)?;
        require_identity(&value)?;
        Ok(Self { scheme, value })
    }

    /// Returns the closed projection-native scheme.
    #[must_use]
    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    /// Returns the exact observed target token.
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// Exact device route identity shared by capability rows and evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityDeviceKey {
    engine_id: Box<str>,
    backend_id: Box<str>,
    provider_id: Box<str>,
    device_id: Box<str>,
    target_identity: TargetIdentity,
}

impl CapabilityDeviceKey {
    /// Owns one complete registered device key.
    pub fn new(
        engine_id: impl Into<Box<str>>,
        backend_id: impl Into<Box<str>>,
        provider_id: impl Into<Box<str>>,
        device_id: impl Into<Box<str>>,
        target_identity: TargetIdentity,
    ) -> Result<Self, CapabilityContractError> {
        let engine_id = engine_id.into();
        let backend_id = backend_id.into();
        let provider_id = provider_id.into();
        let device_id = device_id.into();
        for value in [&engine_id, &backend_id, &provider_id, &device_id] {
            require_identity(value)?;
        }
        Ok(Self {
            engine_id,
            backend_id,
            provider_id,
            device_id,
            target_identity,
        })
    }

    /// Returns the registered engine identity.
    #[must_use]
    pub fn engine_id(&self) -> &str {
        &self.engine_id
    }

    /// Returns the registered backend identity.
    #[must_use]
    pub fn backend_id(&self) -> &str {
        &self.backend_id
    }

    /// Returns the registered provider identity.
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    /// Returns the resolved device identity.
    #[must_use]
    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    /// Returns the closed target identity.
    #[must_use]
    pub const fn target_identity(&self) -> &TargetIdentity {
        &self.target_identity
    }

    pub(crate) fn provider_route_id(&self) -> String {
        format!(
            "{}.{}.{}",
            self.engine_id, self.backend_id, self.provider_id
        )
    }
}

/// Closed reference to one registered predicate evaluation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityPredicateReference {
    predicate_id: Box<str>,
    predicate_value: bool,
}

impl CapabilityPredicateReference {
    /// Authenticates and owns one predicate reference.
    pub fn new(
        predicate_id: impl Into<Box<str>>,
        predicate_value: bool,
        registry: &CapabilityRegistry,
    ) -> Result<Self, CapabilityContractError> {
        let predicate_id = predicate_id.into();
        require_identity(&predicate_id)?;
        let _ = registry.require(&predicate_id)?;
        Ok(Self {
            predicate_id,
            predicate_value,
        })
    }

    /// Returns the registered predicate identity.
    #[must_use]
    pub fn predicate_id(&self) -> &str {
        &self.predicate_id
    }

    /// Returns the exact evaluated value.
    #[must_use]
    pub const fn predicate_value(&self) -> bool {
        self.predicate_value
    }
}
