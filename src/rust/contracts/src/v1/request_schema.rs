//! Closed structural projections shared by Rust protocol consumers.

use super::{
    ArtifactReference, EngineRequest, EngineRequestValues, ExecutionConfiguration,
    ExecutionConfigurationValues, OutputDeclaration, ProtocolJsonValue,
};

use super::RequestParseError;

/// Projects a closed request envelope without engine-specific semantic admission.
///
/// # Errors
/// Returns a schema refusal for missing, extra or wrongly typed members.
pub fn parse_request_envelope(
    value: ProtocolJsonValue,
) -> Result<EngineRequest, RequestParseError> {
    let mut object = ClosedObject::new(value, "request must be a JSON object")?;
    let values = EngineRequestValues {
        contract_id: object.string("contract_id")?,
        request_id: object.string("request_id")?,
        verb: object.string("verb")?,
        output_directory: object.string("output_directory")?,
        requested_execution: parse_execution(object.take("requested_execution")?)?,
        allow_substitution: object.boolean("allow_substitution")?,
        configuration: object.take("configuration")?,
        inputs: parse_array(object.take("inputs")?, parse_artifact_reference)?,
        expected_outputs: parse_array(object.take("expected_outputs")?, parse_output_declaration)?,
    };
    object.finish()?;
    Ok(EngineRequest::new(values))
}

/// Projects the closed eleven-string execution identity.
///
/// # Errors
/// Returns a schema refusal for missing, extra or wrongly typed members.
pub fn parse_execution(
    value: ProtocolJsonValue,
) -> Result<ExecutionConfiguration, RequestParseError> {
    let mut object = ClosedObject::new(value, "requested_execution must be a JSON object")?;
    let values = ExecutionConfigurationValues {
        engine_id: object.string("engine_id")?,
        backend_id: object.string("backend_id")?,
        provider_id: object.string("provider_id")?,
        configuration_id: object.string("configuration_id")?,
        target_id: object.string("target_id")?,
        device_id: object.string("device_id")?,
        master_dtype: object.string("master_dtype")?,
        compute_dtype: object.string("compute_dtype")?,
        accumulation_dtype: object.string("accumulation_dtype")?,
        storage_dtype: object.string("storage_dtype")?,
        materialization_permission: object.string("materialization_permission")?,
    };
    object.finish()?;
    Ok(ExecutionConfiguration::new(values))
}

/// Projects a closed six-string artifact reference without content authentication.
///
/// # Errors
/// Returns a schema refusal for missing, extra or wrongly typed members.
pub fn parse_artifact_reference(
    value: ProtocolJsonValue,
) -> Result<ArtifactReference, RequestParseError> {
    let mut object = ClosedObject::new(value, "input artifact must be a JSON object")?;
    let result = ArtifactReference::new(
        object.string("name")?,
        object.string("contract_id")?,
        object.string("media_type")?,
        object.string("path")?,
        object.string("byte_count")?,
        object.string("sha256")?,
    );
    object.finish()?;
    Ok(result)
}

fn parse_output_declaration(
    value: ProtocolJsonValue,
) -> Result<OutputDeclaration, RequestParseError> {
    let mut object = ClosedObject::new(value, "expected output must be a JSON object")?;
    let result = OutputDeclaration::new(
        object.string("name")?,
        object.string("contract_id")?,
        object.string("media_type")?,
        object.string("path")?,
    );
    object.finish()?;
    Ok(result)
}

/// Projects every array item using the supplied closed DTO reader.
///
/// # Errors
/// Refuses non-arrays or propagates the first item refusal.
pub fn parse_array<TValue>(
    value: ProtocolJsonValue,
    parse_item: fn(ProtocolJsonValue) -> Result<TValue, RequestParseError>,
) -> Result<Box<[TValue]>, RequestParseError> {
    let ProtocolJsonValue::Array(items) = value else {
        return Err(RequestParseError::Schema(
            "request collection field must be a JSON array",
        ));
    };
    items
        .into_vec()
        .into_iter()
        .map(parse_item)
        .collect::<Result<Vec<_>, _>>()
        .map(Into::into)
}

/// Consuming closed-object reader that refuses unconsumed members.
pub struct ClosedObject {
    members: Vec<(Box<str>, ProtocolJsonValue)>,
}

impl ClosedObject {
    /// Opens one object, using the caller's message for a non-object value.
    ///
    /// # Errors
    /// Returns a schema refusal when the value is not an object.
    pub fn new(value: ProtocolJsonValue, message: &'static str) -> Result<Self, RequestParseError> {
        let ProtocolJsonValue::Object(members) = value else {
            return Err(RequestParseError::Schema(message));
        };
        Ok(Self {
            members: members.into_vec(),
        })
    }

    /// Removes one required member by exact name.
    ///
    /// # Errors
    /// Returns a schema refusal if the member is absent.
    pub fn take(&mut self, name: &str) -> Result<ProtocolJsonValue, RequestParseError> {
        let index = self
            .members
            .iter()
            .position(|(candidate, _)| candidate.as_ref() == name)
            .ok_or(RequestParseError::Schema(
                "request is missing a required field",
            ))?;
        Ok(self.members.remove(index).1)
    }

    /// Removes one required string member.
    ///
    /// # Errors
    /// Refuses a missing member or a non-string value.
    pub fn string(&mut self, name: &str) -> Result<Box<str>, RequestParseError> {
        let ProtocolJsonValue::String(value) = self.take(name)? else {
            return Err(RequestParseError::Schema(
                "request string field has the wrong JSON type",
            ));
        };
        Ok(value)
    }

    fn boolean(&mut self, name: &str) -> Result<bool, RequestParseError> {
        let ProtocolJsonValue::Boolean(value) = self.take(name)? else {
            return Err(RequestParseError::Schema(
                "request boolean field has the wrong JSON type",
            ));
        };
        Ok(value)
    }

    /// Verifies that all members were consumed.
    ///
    /// # Errors
    /// Returns a schema refusal for any unknown member.
    pub fn finish(self) -> Result<(), RequestParseError> {
        if self.members.is_empty() {
            Ok(())
        } else {
            Err(RequestParseError::Schema(
                "request contains an unknown field",
            ))
        }
    }
}
