//! Strict UTF-8 and RFC 8785 syntax used before closed-schema validation.

use kamerton_contracts::v1::{
    JsonNumberSyntaxError, MAXIMUM_SAFE_JSON_INTEGER, is_json_integer_lexeme,
    scan_json_number_lexeme,
};

use super::ConfigurationError;
use super::serialization::format_canonical_number;

const MAXIMUM_JSON_DEPTH: usize = 128;

pub(super) fn validate_document_contract(
    bytes: &[u8],
    expected_contract_id: &str,
) -> Result<(), ConfigurationError> {
    let mut cursor = CanonicalCursor::new(bytes)?;
    let contract_id = cursor.root_contract_id()?;
    if !cursor.finished() {
        return Err(ConfigurationError::Syntax(
            "configuration has trailing bytes",
        ));
    }
    if contract_id.as_deref() != Some(expected_contract_id) {
        return Err(ConfigurationError::Semantic(
            "configuration contract_id is unsupported",
        ));
    }
    Ok(())
}

pub(super) struct CanonicalCursor<'bytes> {
    bytes: &'bytes [u8],
    utf8: &'bytes str,
    offset: usize,
}

impl<'bytes> CanonicalCursor<'bytes> {
    pub(super) fn new(bytes: &'bytes [u8]) -> Result<Self, ConfigurationError> {
        let utf8 = std::str::from_utf8(bytes)
            .map_err(|_| ConfigurationError::Syntax("configuration must be strict UTF-8 JSON"))?;
        Ok(Self {
            bytes,
            utf8,
            offset: 0,
        })
    }

    pub(super) fn expect(&mut self, expected: &[u8]) -> Result<(), ConfigurationError> {
        if !self.remaining().starts_with(expected) {
            return Err(ConfigurationError::Syntax(
                "configuration fields or syntax are not canonical",
            ));
        }
        self.offset += expected.len();
        Ok(())
    }

    pub(super) fn starts_with(&self, value: &[u8]) -> bool {
        self.remaining().starts_with(value)
    }

    pub(super) const fn finished(&self) -> bool {
        self.offset == self.bytes.len()
    }

    pub(super) fn string_value(&mut self) -> Result<String, ConfigurationError> {
        self.expect(b"\"")?;
        let mut value = String::new();
        loop {
            let Some(byte) = self.bytes.get(self.offset).copied() else {
                return Err(ConfigurationError::Syntax(
                    "configuration contains an unterminated string",
                ));
            };
            match byte {
                b'"' => {
                    self.offset += 1;
                    return Ok(value);
                }
                b'\\' => self.consume_escape(&mut value)?,
                0x00..=0x1f => {
                    return Err(ConfigurationError::Syntax(
                        "configuration string contains an unescaped control character",
                    ));
                }
                0x20..=0x7f => {
                    value.push(char::from(byte));
                    self.offset += 1;
                }
                _ => self.consume_utf8_character(&mut value)?,
            }
        }
    }

    pub(super) fn boolean_value(&mut self) -> Result<bool, ConfigurationError> {
        if self.starts_with(b"true") {
            self.expect(b"true")?;
            Ok(true)
        } else if self.starts_with(b"false") {
            self.expect(b"false")?;
            Ok(false)
        } else {
            Err(ConfigurationError::Syntax(
                "configuration boolean has invalid syntax",
            ))
        }
    }

    pub(super) fn integer_value(&mut self) -> Result<i64, ConfigurationError> {
        let lexeme = self.number_lexeme()?;
        if !is_json_integer_lexeme(lexeme) {
            return Err(ConfigurationError::Syntax(
                "configuration dimension must be an exact integer",
            ));
        }
        let value = lexeme.parse::<i64>().map_err(|_| dimension_range_error())?;
        if value.to_string() != lexeme {
            return Err(ConfigurationError::Syntax(
                "configuration integer is not canonical",
            ));
        }
        Ok(value)
    }

    pub(super) fn finite_number(&mut self) -> Result<f64, ConfigurationError> {
        let lexeme = self.number_lexeme()?;
        if is_json_integer_lexeme(lexeme) {
            let integer = lexeme.parse::<i64>().map_err(|_| safe_integer_error())?;
            if !(-MAXIMUM_SAFE_JSON_INTEGER..=MAXIMUM_SAFE_JSON_INTEGER).contains(&integer) {
                return Err(safe_integer_error());
            }
        }
        let value = lexeme.parse::<f64>().map_err(|_| number_error())?;
        if !value.is_finite() {
            return Err(number_error());
        }
        if format_canonical_number(value)? != lexeme {
            return Err(ConfigurationError::Syntax(
                "configuration number is not RFC 8785 canonical",
            ));
        }
        Ok(value)
    }
}

impl<'bytes> CanonicalCursor<'bytes> {
    fn root_contract_id(&mut self) -> Result<Option<String>, ConfigurationError> {
        self.expect(b"{")?;
        if self.starts_with(b"}") {
            self.expect(b"}")?;
            return Ok(None);
        }
        let mut previous_name = None;
        let mut contract_id = None;
        loop {
            let name = self.ordered_name(&mut previous_name)?;
            self.expect(b":")?;
            if name == "contract_id" && self.starts_with(b"\"") {
                contract_id = Some(self.string_value()?);
            } else {
                self.value(1)?;
            }
            if self.starts_with(b"}") {
                self.expect(b"}")?;
                return Ok(contract_id);
            }
            self.expect(b",")?;
        }
    }

    fn value(&mut self, depth: usize) -> Result<(), ConfigurationError> {
        if depth > MAXIMUM_JSON_DEPTH {
            return Err(ConfigurationError::Syntax(
                "configuration JSON nesting is too deep",
            ));
        }
        match self.bytes.get(self.offset).copied() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string_value().map(drop),
            Some(b't') => self.expect(b"true"),
            Some(b'f') => self.expect(b"false"),
            Some(b'n') => self.expect(b"null"),
            Some(b'-' | b'0'..=b'9') => self.finite_number().map(drop),
            _ => Err(ConfigurationError::Syntax(
                "configuration contains invalid JSON syntax",
            )),
        }
    }

    fn object(&mut self, depth: usize) -> Result<(), ConfigurationError> {
        self.expect(b"{")?;
        if self.starts_with(b"}") {
            return self.expect(b"}");
        }
        let mut previous_name = None;
        loop {
            self.ordered_name(&mut previous_name)?;
            self.expect(b":")?;
            self.value(depth + 1)?;
            if self.starts_with(b"}") {
                return self.expect(b"}");
            }
            self.expect(b",")?;
        }
    }

    fn array(&mut self, depth: usize) -> Result<(), ConfigurationError> {
        self.expect(b"[")?;
        if self.starts_with(b"]") {
            return self.expect(b"]");
        }
        loop {
            self.value(depth + 1)?;
            if self.starts_with(b"]") {
                return self.expect(b"]");
            }
            self.expect(b",")?;
        }
    }

    fn ordered_name(
        &mut self,
        previous_name: &mut Option<Vec<u16>>,
    ) -> Result<String, ConfigurationError> {
        let name = self.string_value()?;
        let code_units: Vec<u16> = name.encode_utf16().collect();
        if previous_name
            .as_ref()
            .is_some_and(|previous| previous >= &code_units)
        {
            return Err(ConfigurationError::Syntax(
                "configuration object fields are duplicated or not canonically ordered",
            ));
        }
        *previous_name = Some(code_units);
        Ok(name)
    }

    fn consume_escape(&mut self, value: &mut String) -> Result<(), ConfigurationError> {
        self.offset += 1;
        let Some(escaped) = self.bytes.get(self.offset).copied() else {
            return Err(ConfigurationError::Syntax(
                "configuration string has a truncated escape",
            ));
        };
        self.offset += 1;
        let character = match escaped {
            b'"' => '"',
            b'\\' => '\\',
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.consume_unicode_control_escape(value),
            _ => return Err(noncanonical_string_escape()),
        };
        value.push(character);
        Ok(())
    }

    fn consume_unicode_control_escape(
        &mut self,
        value: &mut String,
    ) -> Result<(), ConfigurationError> {
        let digits = self
            .bytes
            .get(self.offset..self.offset + 4)
            .ok_or_else(noncanonical_string_escape)?;
        if digits[0] != b'0' || digits[1] != b'0' {
            return Err(noncanonical_string_escape());
        }
        let high = lowercase_hex_value(digits[2]).ok_or_else(noncanonical_string_escape)?;
        let low = lowercase_hex_value(digits[3]).ok_or_else(noncanonical_string_escape)?;
        let code = u32::from(high) * 16 + u32::from(low);
        if code > 0x1f || matches!(code, 0x08 | 0x09 | 0x0a | 0x0c | 0x0d) {
            return Err(noncanonical_string_escape());
        }
        self.offset += 4;
        value.push(char::from_u32(code).ok_or_else(noncanonical_string_escape)?);
        Ok(())
    }

    fn consume_utf8_character(&mut self, value: &mut String) -> Result<(), ConfigurationError> {
        let character = self
            .utf8
            .get(self.offset..)
            .and_then(|remaining| remaining.chars().next())
            .ok_or(ConfigurationError::Syntax(
                "configuration contains an unterminated string",
            ))?;
        value.push(character);
        self.offset += character.len_utf8();
        Ok(())
    }

    fn number_lexeme(&mut self) -> Result<&'bytes str, ConfigurationError> {
        let start = self.offset;
        let length = scan_json_number_lexeme(self.remaining()).map_err(|error| match error {
            JsonNumberSyntaxError::InvalidInteger => number_syntax_error(),
            JsonNumberSyntaxError::LeadingZero => {
                ConfigurationError::Syntax("configuration number has a leading zero")
            }
            JsonNumberSyntaxError::EmptyFraction => {
                ConfigurationError::Syntax("configuration number has an empty fraction")
            }
            JsonNumberSyntaxError::EmptyExponent => {
                ConfigurationError::Syntax("configuration number has an empty exponent")
            }
        })?;
        self.offset += length;
        self.utf8
            .get(start..self.offset)
            .ok_or(ConfigurationError::Syntax(
                "configuration number is not ASCII",
            ))
    }

    fn remaining(&self) -> &'bytes [u8] {
        &self.bytes[self.offset..]
    }
}

const fn lowercase_hex_value(value: u8) -> Option<u8> {
    match value {
        b'0'..=b'9' => Some(value - b'0'),
        b'a'..=b'f' => Some(value - b'a' + 10),
        _ => None,
    }
}

const fn noncanonical_string_escape() -> ConfigurationError {
    ConfigurationError::Syntax("configuration string escape is not RFC 8785 canonical")
}

const fn number_syntax_error() -> ConfigurationError {
    ConfigurationError::Syntax("configuration number has invalid integer syntax")
}

const fn dimension_range_error() -> ConfigurationError {
    ConfigurationError::Semantic("configuration dimension is outside signed 32-bit range")
}

const fn safe_integer_error() -> ConfigurationError {
    ConfigurationError::Semantic("configuration integer number exceeds the JSON safe range")
}

const fn number_error() -> ConfigurationError {
    ConfigurationError::Semantic("configuration number must be exact finite binary64")
}
