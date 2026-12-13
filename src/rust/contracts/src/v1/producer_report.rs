//! Closed successful producer-report decoding; content authority remains with each consumer.

use super::{
    ArtifactContentIdentity, ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID,
    ExecutionConfiguration, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::parse_json;
use super::request_schema::{ClosedObject, parse_array, parse_artifact_reference, parse_execution};

const PROVENANCE_FIELDS: [&str; 5] = [
    "selftest",
    "snapshots",
    "source_state_configuration_sha256",
    "train_steps",
    "update_evidence",
];

/// The four `(consumed_input_role, producer_next_output_role)` training-state pairs.
pub const CONSUMED_STATE_ROLES: [(&str, &str); 4] = [
    ("parameters", "next_parameters"),
    ("optimizer_state", "next_optimizer_state"),
    (
        "optimizer_state_tensorpack",
        "next_optimizer_state_tensorpack",
    ),
    ("neuron_reset_ledger", "next_neuron_reset_ledger"),
];

/// Why consumed training-state artifacts fail to bind a producer report's next-state outputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConsumedStateMismatch {
    /// One of the four mandatory consumed training-state input roles is absent.
    MissingConsumedRole,
    /// A consumed input role differs in content identity from the producer's matching next output.
    ContentMismatch,
}

/// Why a supplied producer report cannot bind the consumer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SuccessfulProducerReportDecodeError {
    /// The bytes are not the closed canonical successful EngineReport (authentication, exit 4).
    Malformed(&'static str),
    /// A well-formed report does not bind this request's artifacts (identity mismatch, exit 2).
    Unbound(&'static str),
}

/// One closed successful producer report, decoded only after caller-owned byte authentication.
#[derive(Debug)]
pub struct SuccessfulProducerReport {
    verb: Box<str>,
    requested_execution: ExecutionConfiguration,
    resolved_execution: ExecutionConfiguration,
    inputs: Box<[ArtifactReference]>,
    outputs: Box<[ArtifactReference]>,
    provenance: Vec<(Box<str>, ProtocolJsonValue)>,
}

impl SuccessfulProducerReport {
    /// Decodes authenticated report bytes as the current closed successful EngineReport.
    ///
    /// # Errors
    /// Refuses malformed representation or a well-formed report that was not successful.
    pub fn decode(bytes: &[u8]) -> Result<Self, SuccessfulProducerReportDecodeError> {
        let malformed = SuccessfulProducerReportDecodeError::Malformed;
        let value = parse_json(bytes).map_err(|_| malformed("report is not JSON"))?;
        if canonicalize_protocol_json(&value).map_err(|_| malformed("report is not canonical"))?
            != bytes
        {
            return Err(malformed("report bytes are not canonical protocol JSON"));
        }
        let mut object = ClosedObject::new(value, "report must be a JSON object")
            .map_err(|_| malformed("report must be a JSON object"))?;
        let taken = take_fields(&mut object).map_err(|()| malformed("report field is invalid"))?;
        object
            .finish()
            .map_err(|_| malformed("report carries an unknown field"))?;
        taken.require_success()?;
        if !distinct_roles(&taken.inputs) || !distinct_roles(&taken.outputs) {
            return Err(malformed("report binds one artifact role twice"));
        }
        Ok(Self {
            verb: taken.verb,
            requested_execution: taken.requested_execution,
            resolved_execution: taken.resolved_execution,
            inputs: taken.inputs,
            outputs: taken.outputs,
            provenance: closed_provenance(taken.provenance)?,
        })
    }

    /// Returns the producer verb.
    #[must_use]
    pub fn verb(&self) -> &str {
        &self.verb
    }

    /// Returns the producer's requested execution identity.
    #[must_use]
    pub const fn requested_execution(&self) -> &ExecutionConfiguration {
        &self.requested_execution
    }

    /// Returns the producer's resolved execution identity.
    #[must_use]
    pub const fn resolved_execution(&self) -> &ExecutionConfiguration {
        &self.resolved_execution
    }

    /// Returns all declared producer inputs in wire order.
    #[must_use]
    pub fn inputs(&self) -> &[ArtifactReference] {
        &self.inputs
    }

    /// Returns the producer input bound to `role`, when declared.
    #[must_use]
    pub fn input(&self, role: &str) -> Option<&ArtifactReference> {
        self.inputs.iter().find(|input| input.name() == role)
    }

    /// Returns the producer output bound to `role`, when published.
    #[must_use]
    pub fn output(&self, role: &str) -> Option<&ArtifactReference> {
        self.outputs.iter().find(|output| output.name() == role)
    }

    /// Returns one closed provenance member.
    #[must_use]
    pub fn provenance(&self, member: &str) -> Option<&ProtocolJsonValue> {
        self.provenance
            .iter()
            .find(|(name, _)| name.as_ref() == member)
            .map(|(_, value)| value)
    }

    /// Verifies that all four consumed training-state inputs carry the exact content identity
    /// of this producer report's matching `next_*` outputs.
    ///
    /// # Errors
    /// Returns [`ConsumedStateMismatch`] if any consumed state role is missing or differs in content.
    pub fn require_consumed_next_state(
        &self,
        consumed: &[ArtifactReference],
    ) -> Result<(), ConsumedStateMismatch> {
        for (input, output) in CONSUMED_STATE_ROLES {
            let current = consumed
                .iter()
                .find(|candidate| candidate.name() == input)
                .ok_or(ConsumedStateMismatch::MissingConsumedRole)?;
            if !self.output(output).is_some_and(|published| {
                ArtifactContentIdentity::of(published)
                    .same_content(&ArtifactContentIdentity::of(current))
            }) {
                return Err(ConsumedStateMismatch::ContentMismatch);
            }
        }
        Ok(())
    }
}

/// The report fields in their decoded form, before the success rule is applied.
struct ReportFields {
    verb: Box<str>,
    status: Box<str>,
    exit_code: ProtocolJsonValue,
    requested_execution: ExecutionConfiguration,
    resolved_execution: ExecutionConfiguration,
    inputs: Box<[ArtifactReference]>,
    outputs: Box<[ArtifactReference]>,
    nulls: [ProtocolJsonValue; 3],
    provenance: ProtocolJsonValue,
    request_sha256: Box<str>,
}

impl ReportFields {
    fn require_success(&self) -> Result<(), SuccessfulProducerReportDecodeError> {
        if !is_lowercase_sha256_hex(&self.request_sha256)
            || !matches!(&self.exit_code, ProtocolJsonValue::Number(code) if code.parse::<i32>().is_ok())
        {
            return Err(SuccessfulProducerReportDecodeError::Malformed(
                "producer request digest or exit code is malformed",
            ));
        }
        let null = ProtocolJsonValue::Null;
        if self.status.as_ref() != "success"
            || self.exit_code != ProtocolJsonValue::Number("0".into())
            || self.nulls.iter().any(|value| value != &null)
        {
            return Err(SuccessfulProducerReportDecodeError::Unbound(
                "producer report is not one closed successful report",
            ));
        }
        Ok(())
    }
}

fn take_fields(object: &mut ClosedObject) -> Result<ReportFields, ()> {
    let contract = object.string("contract_id").map_err(drop)?;
    if contract.as_ref() != ENGINE_PROTOCOL_CONTRACT_ID {
        return Err(());
    }
    let _request_id = object.string("request_id").map_err(drop)?;
    Ok(ReportFields {
        request_sha256: object.string("request_sha256").map_err(drop)?,
        verb: object.string("verb").map_err(drop)?,
        status: object.string("status").map_err(drop)?,
        exit_code: object.take("exit_code").map_err(drop)?,
        requested_execution: parse_execution(object.take("requested_execution").map_err(drop)?)
            .map_err(drop)?,
        resolved_execution: parse_execution(object.take("resolved_execution").map_err(drop)?)
            .map_err(drop)?,
        inputs: parse_array(
            object.take("inputs").map_err(drop)?,
            parse_artifact_reference,
        )
        .map_err(drop)?,
        outputs: parse_array(
            object.take("outputs").map_err(drop)?,
            parse_artifact_reference,
        )
        .map_err(drop)?,
        nulls: [
            object.take("refusal").map_err(drop)?,
            object.take("error").map_err(drop)?,
            object.take("capabilities").map_err(drop)?,
        ],
        provenance: object.take("provenance").map_err(drop)?,
    })
}

/// Returns whether every artifact role appears once, so each role binds exactly one artifact.
fn distinct_roles(artifacts: &[ArtifactReference]) -> bool {
    artifacts.iter().enumerate().all(|(index, artifact)| {
        artifacts[..index]
            .iter()
            .all(|earlier| earlier.name() != artifact.name())
    })
}

fn closed_provenance(
    value: ProtocolJsonValue,
) -> Result<Vec<(Box<str>, ProtocolJsonValue)>, SuccessfulProducerReportDecodeError> {
    let ProtocolJsonValue::Object(members) = value else {
        return Err(SuccessfulProducerReportDecodeError::Malformed(
            "provenance must be an object",
        ));
    };
    let mut names = members
        .iter()
        .map(|(name, _)| name.as_ref())
        .collect::<Vec<_>>();
    names.sort_unstable();
    if names != PROVENANCE_FIELDS {
        return Err(SuccessfulProducerReportDecodeError::Malformed(
            "provenance does not carry exactly the closed members",
        ));
    }
    let member = |name: &str| {
        members
            .iter()
            .find(|(key, _)| key.as_ref() == name)
            .map(|(_, value)| value)
    };
    if member("selftest") != Some(&ProtocolJsonValue::Null)
        || !matches!(member("snapshots"), Some(ProtocolJsonValue::Array(_)))
        || !matches!(member("train_steps"), Some(ProtocolJsonValue::Array(_)))
        || !matches!(
            member("source_state_configuration_sha256"),
            Some(ProtocolJsonValue::Null) | Some(ProtocolJsonValue::String(_))
        )
    {
        return Err(SuccessfulProducerReportDecodeError::Malformed(
            "producer provenance member has wrong type",
        ));
    }
    if let Some(ProtocolJsonValue::String(digest)) = member("source_state_configuration_sha256")
        && !is_lowercase_sha256_hex(digest)
    {
        return Err(SuccessfulProducerReportDecodeError::Malformed(
            "producer source configuration is not a digest",
        ));
    }
    Ok(members.into_vec())
}

/// Returns one lowercase SHA-256 string member, or a malformed-report refusal.
///
/// # Errors
/// Refuses an absent, non-string, or non-SHA-256 member.
pub fn require_producer_sha256_member(
    value: &ProtocolJsonValue,
    name: &str,
) -> Result<Box<str>, SuccessfulProducerReportDecodeError> {
    value
        .sha256_member(name)
        .map(Into::into)
        .ok_or(SuccessfulProducerReportDecodeError::Malformed(
            "producer identity is not a lowercase SHA-256",
        ))
}

#[cfg(test)]
pub(super) mod when_producer_report_is_validated_tests;
