//! Focused authenticated-report fixture edits through the existing strict JSON parser.

use kamerton_contracts::v1::ProtocolJsonValue as Json;
use kamerton_cryptography::sha256_hex;
use std::error::Error;

pub(crate) fn field<'a>(value: &'a mut Json, key: &str) -> Result<&'a mut Json, Box<dyn Error>> {
    let Json::Object(members) = value else {
        return Err("expected object".into());
    };
    members
        .iter_mut()
        .find(|(name, _)| name.as_ref() == key)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing {key}").into())
}

pub(crate) fn initial_element(value: &mut Json) -> Result<&mut Json, Box<dyn Error>> {
    let Json::Array(values) = value else {
        return Err("expected array".into());
    };
    values.first_mut().ok_or_else(|| "empty array".into())
}

pub(crate) fn artifact<'a>(
    report: &'a mut Json,
    direction: &str,
    name: &str,
) -> Result<&'a mut Json, Box<dyn Error>> {
    let Json::Array(values) = field(report, direction)? else {
        return Err("expected references".into());
    };
    for value in values {
        if field(value, "name")? == &string(name) {
            return Ok(value);
        }
    }
    Err(format!("missing artifact {name}").into())
}

pub(crate) fn string(value: &str) -> Json {
    Json::String(value.into())
}

pub(crate) fn bind(reference: &mut Json, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    *field(reference, "sha256")? = string(&sha256_hex(bytes));
    *field(reference, "byte_count")? = string(&bytes.len().to_string());
    Ok(())
}
