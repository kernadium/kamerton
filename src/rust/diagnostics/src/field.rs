//! Closed diagnostic field, subject, evidence, and result values.

use kamerton_cryptography::is_lowercase_sha256_hex;

use super::DiagnosticError;

/// Granularity at which one raw diagnostic field is evaluated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticLevel {
    /// One gated intermediate member in one residual block.
    PerNeuron,
    /// One consecutive parameter-storage block.
    PerWeightBlock,
    /// One residual block, or the final normalization and output layer.
    PerLayer,
}

/// Authenticated source class required by one diagnostic formula.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticProvenanceClass {
    /// Evidence comes only from an engine snapshot.
    EngineSnapshot,
    /// Evidence comes only from an optimizer snapshot.
    OptimizerSnapshot,
    /// Evidence combines engine and optimizer snapshots.
    EngineAndOptimizerSnapshots,
}

/// Closed numeric representation of one diagnostic component.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticNumericKind {
    /// One finite binary64 number.
    FiniteNumber,
    /// One unsigned integer count.
    UnsignedCount,
}

impl DiagnosticNumericKind {
    pub(crate) const fn identifier(self) -> &'static str {
        match self {
            Self::FiniteNumber => "FiniteNumber",
            Self::UnsignedCount => "UnsignedCount",
        }
    }
}

/// One ordered typed component in a raw diagnostic field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticComponentDefinition {
    identity: &'static str,
    numeric_kind: DiagnosticNumericKind,
}

impl DiagnosticComponentDefinition {
    pub(crate) const fn new(identity: &'static str, numeric_kind: DiagnosticNumericKind) -> Self {
        Self {
            identity,
            numeric_kind,
        }
    }

    /// Returns the stable component identity.
    #[must_use]
    pub const fn identity(&self) -> &'static str {
        self.identity
    }

    /// Returns the closed component numeric kind.
    #[must_use]
    pub const fn numeric_kind(&self) -> DiagnosticNumericKind {
        self.numeric_kind
    }
}

/// One immutable entry in the closed raw-field registry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticFieldDefinition {
    field_id: &'static str,
    level: DiagnosticLevel,
    formula_id: &'static str,
    provenance_class: DiagnosticProvenanceClass,
    components: &'static [DiagnosticComponentDefinition],
}

impl DiagnosticFieldDefinition {
    pub(crate) const fn new(
        field_id: &'static str,
        level: DiagnosticLevel,
        formula_id: &'static str,
        provenance_class: DiagnosticProvenanceClass,
        components: &'static [DiagnosticComponentDefinition],
    ) -> Self {
        Self {
            field_id,
            level,
            formula_id,
            provenance_class,
            components,
        }
    }

    /// Returns the stable raw-field identity.
    #[must_use]
    pub const fn field_id(&self) -> &'static str {
        self.field_id
    }

    /// Returns the subject granularity.
    #[must_use]
    pub const fn level(&self) -> DiagnosticLevel {
        self.level
    }

    /// Returns the frozen formula identity.
    #[must_use]
    pub const fn formula_id(&self) -> &'static str {
        self.formula_id
    }

    /// Returns the authenticated source class.
    #[must_use]
    pub const fn provenance_class(&self) -> DiagnosticProvenanceClass {
        self.provenance_class
    }

    /// Returns the ordered typed result components.
    #[must_use]
    pub const fn components(&self) -> &'static [DiagnosticComponentDefinition] {
        self.components
    }
}

/// One configuration-derived diagnostic subject coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiagnosticSubjectId {
    level: DiagnosticLevel,
    primary_ordinal: u64,
    member_ordinal: Option<u64>,
    canonical_identity: String,
}

impl DiagnosticSubjectId {
    pub(crate) fn new(
        level: DiagnosticLevel,
        primary_ordinal: u64,
        member_ordinal: Option<u64>,
    ) -> Result<Self, DiagnosticError> {
        let prefix = match (level, member_ordinal) {
            (DiagnosticLevel::PerNeuron, Some(_)) => "per_neuron",
            (DiagnosticLevel::PerWeightBlock, Some(_)) => "per_weight_block",
            (DiagnosticLevel::PerLayer, None) => "per_layer",
            _ => return Err(DiagnosticError::InternalContract("subject coordinate")),
        };
        let canonical_identity = match member_ordinal {
            Some(member) => format!("{prefix}:{primary_ordinal}:{member}"),
            None => format!("{prefix}:{primary_ordinal}"),
        };
        Ok(Self {
            level,
            primary_ordinal,
            member_ordinal,
            canonical_identity,
        })
    }

    /// Returns the exact identity used by diagnostic hashes.
    #[must_use]
    pub fn canonical_identity(&self) -> &str {
        &self.canonical_identity
    }

    /// Returns the subject granularity.
    #[must_use]
    pub const fn level(&self) -> DiagnosticLevel {
        self.level
    }

    /// Returns the block, parameter, or layer ordinal.
    #[must_use]
    pub const fn primary_ordinal(&self) -> u64 {
        self.primary_ordinal
    }

    /// Returns the neuron or weight-block ordinal when the level owns one.
    #[must_use]
    pub const fn member_ordinal(&self) -> Option<u64> {
        self.member_ordinal
    }
}

/// One typed raw component value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DiagnosticRawValue {
    /// One finite binary64 result.
    FiniteNumber(f64),
    /// One unsigned count result.
    UnsignedCount(u64),
}

impl DiagnosticRawValue {
    pub(crate) fn finite(value: f64) -> Result<Self, DiagnosticError> {
        value
            .is_finite()
            .then_some(Self::FiniteNumber(value))
            .ok_or(DiagnosticError::InternalContract(
                "non-finite formula result",
            ))
    }

    pub(crate) const fn unsigned(value: u64) -> Self {
        Self::UnsignedCount(value)
    }

    /// Returns the closed numeric kind.
    #[must_use]
    pub const fn numeric_kind(self) -> DiagnosticNumericKind {
        match self {
            Self::FiniteNumber(_) => DiagnosticNumericKind::FiniteNumber,
            Self::UnsignedCount(_) => DiagnosticNumericKind::UnsignedCount,
        }
    }
}

/// Immutable ordered raw values authenticated against one field definition.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticRawNumbers {
    values: Box<[DiagnosticRawValue]>,
}

impl DiagnosticRawNumbers {
    pub(crate) fn new(
        field: &DiagnosticFieldDefinition,
        values: &[DiagnosticRawValue],
    ) -> Result<Self, DiagnosticError> {
        if values.len() != field.components().len()
            || values
                .iter()
                .zip(field.components())
                .any(|(value, component)| value.numeric_kind() != component.numeric_kind())
        {
            return Err(DiagnosticError::InternalContract("formula result schema"));
        }
        let mut captured = Vec::new();
        captured
            .try_reserve_exact(values.len())
            .map_err(|_| DiagnosticError::AllocationFailed)?;
        captured.extend_from_slice(values);
        Ok(Self {
            values: captured.into_boxed_slice(),
        })
    }

    /// Returns the immutable ordered component values.
    #[must_use]
    pub fn values(&self) -> &[DiagnosticRawValue] {
        &self.values
    }
}

/// Whether one required diagnostic cell was observed or lacked evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticEvidenceDisposition {
    /// The required authenticated sources produced typed raw values.
    Observed,
    /// A structured reason records why required evidence was absent.
    NoEvidence,
}

impl DiagnosticEvidenceDisposition {
    pub(crate) const fn identifier(self) -> &'static str {
        match self {
            Self::Observed => "Observed",
            Self::NoEvidence => "NoEvidence",
        }
    }
}

/// Authenticated provenance attached only to observed values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiagnosticProvenance {
    provenance_class: DiagnosticProvenanceClass,
    identity_sha256: String,
}

impl DiagnosticProvenance {
    pub(crate) fn new(
        provenance_class: DiagnosticProvenanceClass,
        identity_sha256: &str,
    ) -> Result<Self, DiagnosticError> {
        if !is_lowercase_sha256_hex(identity_sha256) {
            return Err(DiagnosticError::InvalidIdentity("diagnostic provenance"));
        }
        Ok(Self {
            provenance_class,
            identity_sha256: identity_sha256.to_owned(),
        })
    }

    /// Returns the source class.
    #[must_use]
    pub const fn provenance_class(&self) -> DiagnosticProvenanceClass {
        self.provenance_class
    }

    /// Returns the source snapshot identity.
    #[must_use]
    pub fn identity_sha256(&self) -> &str {
        &self.identity_sha256
    }
}

/// Closed identities for required diagnostic cells whose source is unavailable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticUnavailableReasonCode {
    /// Activation values were not retained.
    ActivationSourceUnavailable,
    /// Gradient values were not retained.
    GradientSourceUnavailable,
    /// Per-sample losses were not retained.
    LossSourceUnavailable,
    /// Gate preactivations were not retained.
    GateSourceUnavailable,
    /// Parameter values were not retained.
    ParameterSourceUnavailable,
    /// A hypothetical optimizer update could not be formed.
    UpdateSourceUnavailable,
    /// Decoded optimizer moments were not retained.
    OptimizerMomentSourceUnavailable,
    /// Q8 storage or its authenticated codebook was unavailable.
    QuantizationSourceUnavailable,
}

/// Structured no-evidence result; omission and null are not variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticUnavailableReason {
    value: DiagnosticUnavailableReasonCode,
    reason_code: &'static str,
    message: &'static str,
}

impl DiagnosticUnavailableReason {
    pub(crate) const fn from(value: DiagnosticUnavailableReasonCode) -> Self {
        let (reason_code, message) = match value {
            DiagnosticUnavailableReasonCode::ActivationSourceUnavailable => (
                "activation_source_unavailable",
                "The authenticated activation snapshot does not contain this required value.",
            ),
            DiagnosticUnavailableReasonCode::GradientSourceUnavailable => (
                "gradient_source_unavailable",
                "The authenticated gradient snapshot does not contain this required value.",
            ),
            DiagnosticUnavailableReasonCode::LossSourceUnavailable => (
                "loss_source_unavailable",
                "The authenticated per-sample loss snapshot does not contain this required value.",
            ),
            DiagnosticUnavailableReasonCode::GateSourceUnavailable => (
                "gate_source_unavailable",
                "The authenticated gate snapshot does not contain this required value.",
            ),
            DiagnosticUnavailableReasonCode::ParameterSourceUnavailable => (
                "parameter_source_unavailable",
                "The authenticated parameter snapshot does not contain this required value.",
            ),
            DiagnosticUnavailableReasonCode::UpdateSourceUnavailable => (
                "update_source_unavailable",
                "The authenticated gradient or optimizer snapshot cannot form this hypothetical update.",
            ),
            DiagnosticUnavailableReasonCode::OptimizerMomentSourceUnavailable => (
                "optimizer_moment_source_unavailable",
                "The authenticated optimizer snapshot does not contain this required moment.",
            ),
            DiagnosticUnavailableReasonCode::QuantizationSourceUnavailable => (
                "quantization_source_unavailable",
                "This parameter is not q8-backed or its authenticated q8 codebook is unavailable.",
            ),
        };
        Self {
            value,
            reason_code,
            message,
        }
    }

    /// Returns the closed reason value.
    #[must_use]
    pub const fn value(&self) -> DiagnosticUnavailableReasonCode {
        self.value
    }

    /// Returns the stable reason code.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        self.reason_code
    }

    /// Returns the stable explanatory message.
    #[must_use]
    pub const fn message(&self) -> &'static str {
        self.message
    }
}
