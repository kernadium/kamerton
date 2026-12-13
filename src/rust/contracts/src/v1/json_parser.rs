//! Bounded strict finite JSON parser shared by Rust protocol consumers.

use std::collections::HashSet;

use super::ProtocolJsonValue;

use super::RequestParseError;

const MAXIMUM_JSON_DEPTH: usize = 64;

/// Parses strict finite JSON, rejecting duplicate keys, invalid UTF-8 and excessive depth.
///
/// # Errors
/// Returns a format refusal when the bytes are outside the admitted JSON domain.
pub fn parse_json(bytes: &[u8]) -> Result<ProtocolJsonValue, RequestParseError> {
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return Err(RequestParseError::Format(
            "UTF-8 byte-order marks are forbidden",
        ));
    }
    let utf8 = std::str::from_utf8(bytes)
        .map_err(|_| RequestParseError::Format("request must be strict UTF-8 JSON"))?;
    let mut parser = JsonParser {
        bytes,
        utf8,
        offset: 0,
    };
    parser.skip_whitespace();
    let value = parser.value(0)?;
    parser.skip_whitespace();
    if parser.offset != bytes.len() {
        return Err(RequestParseError::Format(
            "request contains trailing non-whitespace bytes",
        ));
    }
    Ok(value)
}

struct JsonParser<'bytes> {
    bytes: &'bytes [u8],
    utf8: &'bytes str,
    offset: usize,
}

impl JsonParser<'_> {
    fn value(&mut self, depth: usize) -> Result<ProtocolJsonValue, RequestParseError> {
        self.skip_whitespace();
        match self.current() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self
                .string()
                .map(|value| ProtocolJsonValue::String(value.into())),
            Some(b't') => self.keyword(b"true", ProtocolJsonValue::Boolean(true)),
            Some(b'f') => self.keyword(b"false", ProtocolJsonValue::Boolean(false)),
            Some(b'n') => self.keyword(b"null", ProtocolJsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(RequestParseError::Format(
                "request contains invalid JSON syntax",
            )),
        }
    }

    fn object(&mut self, depth: usize) -> Result<ProtocolJsonValue, RequestParseError> {
        self.enter_container(depth, b'{')?;
        let mut names = HashSet::new();
        let mut members = Vec::new();
        self.skip_whitespace();
        if self.take(b'}') {
            return Ok(ProtocolJsonValue::Object(members.into()));
        }
        loop {
            self.skip_whitespace();
            let name = self.string()?;
            if !names.insert(name.clone()) {
                return Err(RequestParseError::Format(
                    "request contains a duplicate JSON object member",
                ));
            }
            self.skip_whitespace();
            self.require(b':')?;
            let value = self.value(depth + 1)?;
            members.push((name.into(), value));
            self.skip_whitespace();
            if self.take(b'}') {
                return Ok(ProtocolJsonValue::Object(members.into()));
            }
            self.require(b',')?;
        }
    }

    fn array(&mut self, depth: usize) -> Result<ProtocolJsonValue, RequestParseError> {
        self.enter_container(depth, b'[')?;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.take(b']') {
            return Ok(ProtocolJsonValue::Array(values.into()));
        }
        loop {
            values.push(self.value(depth + 1)?);
            self.skip_whitespace();
            if self.take(b']') {
                return Ok(ProtocolJsonValue::Array(values.into()));
            }
            self.require(b',')?;
        }
    }

    fn enter_container(&mut self, depth: usize, opening: u8) -> Result<(), RequestParseError> {
        if depth >= MAXIMUM_JSON_DEPTH {
            return Err(RequestParseError::Format(
                "request JSON nesting exceeds the implementation bound",
            ));
        }
        self.require(opening)
    }

    fn string(&mut self) -> Result<String, RequestParseError> {
        self.require(b'"')?;
        let mut value = String::new();
        loop {
            match self.current() {
                Some(b'"') => {
                    self.offset += 1;
                    return Ok(value);
                }
                Some(b'\\') => self.escape(&mut value)?,
                Some(0x00..=0x1f) => return Err(invalid_string()),
                Some(0x20..=0x7f) => {
                    value.push(char::from(self.bytes[self.offset]));
                    self.offset += 1;
                }
                Some(_) => self.utf8_character(&mut value)?,
                None => return Err(invalid_string()),
            }
        }
    }

    fn escape(&mut self, value: &mut String) -> Result<(), RequestParseError> {
        self.offset += 1;
        let escaped = self.current().ok_or_else(invalid_string)?;
        self.offset += 1;
        if escaped == b'u' {
            return self.unicode_escape(value);
        }
        let character = simple_escape(escaped).ok_or_else(invalid_string)?;
        value.push(character);
        Ok(())
    }

    fn unicode_escape(&mut self, value: &mut String) -> Result<(), RequestParseError> {
        let leading = self.hex_code_unit()?;
        let scalar = if (0xd800..=0xdbff).contains(&leading) {
            self.require(b'\\')?;
            self.require(b'u')?;
            let trailing = self.hex_code_unit()?;
            if !(0xdc00..=0xdfff).contains(&trailing) {
                return Err(invalid_string());
            }
            0x1_0000 + ((u32::from(leading) - 0xd800) << 10) + (u32::from(trailing) - 0xdc00)
        } else if (0xdc00..=0xdfff).contains(&leading) {
            return Err(invalid_string());
        } else {
            u32::from(leading)
        };
        value.push(char::from_u32(scalar).ok_or_else(invalid_string)?);
        Ok(())
    }

    fn hex_code_unit(&mut self) -> Result<u16, RequestParseError> {
        let end = self.offset.checked_add(4).ok_or_else(invalid_string)?;
        let digits = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(invalid_string)?;
        let mut value = 0_u16;
        for digit in digits {
            value = value
                .checked_mul(16)
                .and_then(|prefix| hex_value(*digit).map(|suffix| prefix + suffix))
                .ok_or_else(invalid_string)?;
        }
        self.offset = end;
        Ok(value)
    }

    fn utf8_character(&mut self, value: &mut String) -> Result<(), RequestParseError> {
        let suffix = self.utf8.get(self.offset..).ok_or_else(invalid_string)?;
        let character = suffix.chars().next().ok_or_else(invalid_string)?;
        value.push(character);
        self.offset += character.len_utf8();
        Ok(())
    }

    fn number(&mut self) -> Result<ProtocolJsonValue, RequestParseError> {
        let start = self.offset;
        self.take(b'-');
        self.integer_digits()?;
        if self.take(b'.') {
            self.required_digits()?;
        }
        if matches!(self.current(), Some(b'e' | b'E')) {
            self.offset += 1;
            if matches!(self.current(), Some(b'+' | b'-')) {
                self.offset += 1;
            }
            self.required_digits()?;
        }
        let lexeme = self
            .utf8
            .get(start..self.offset)
            .ok_or(RequestParseError::Format("number extent is invalid"))?;
        let number = lexeme.parse::<f64>().map_err(|_| invalid_number())?;
        if !number.is_finite() {
            return Err(RequestParseError::Format(
                "request JSON number is outside the finite binary64 domain",
            ));
        }
        Ok(ProtocolJsonValue::Number(lexeme.into()))
    }

    fn integer_digits(&mut self) -> Result<(), RequestParseError> {
        match self.current() {
            Some(b'0') => {
                self.offset += 1;
                if matches!(self.current(), Some(b'0'..=b'9')) {
                    return Err(invalid_number());
                }
                Ok(())
            }
            Some(b'1'..=b'9') => self.required_digits(),
            _ => Err(invalid_number()),
        }
    }

    fn required_digits(&mut self) -> Result<(), RequestParseError> {
        let start = self.offset;
        while matches!(self.current(), Some(b'0'..=b'9')) {
            self.offset += 1;
        }
        if self.offset == start {
            Err(invalid_number())
        } else {
            Ok(())
        }
    }

    fn keyword(
        &mut self,
        spelling: &[u8],
        value: ProtocolJsonValue,
    ) -> Result<ProtocolJsonValue, RequestParseError> {
        if !self.remaining().starts_with(spelling) {
            return Err(RequestParseError::Format("JSON keyword is invalid"));
        }
        self.offset += spelling.len();
        Ok(value)
    }

    fn require(&mut self, expected: u8) -> Result<(), RequestParseError> {
        if !self.take(expected) {
            return Err(RequestParseError::Format(
                "request contains invalid JSON punctuation",
            ));
        }
        Ok(())
    }

    fn take(&mut self, expected: u8) -> bool {
        if self.current() == Some(expected) {
            self.offset += 1;
            true
        } else {
            false
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.current(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.offset += 1;
        }
    }

    fn current(&self) -> Option<u8> {
        self.bytes.get(self.offset).copied()
    }

    fn remaining(&self) -> &[u8] {
        self.bytes.get(self.offset..).unwrap_or_default()
    }
}

const fn hex_value(digit: u8) -> Option<u16> {
    match digit {
        b'0'..=b'9' => Some(u16::from_be_bytes([0, digit - b'0'])),
        b'a'..=b'f' => Some(u16::from_be_bytes([0, digit - b'a' + 10])),
        b'A'..=b'F' => Some(u16::from_be_bytes([0, digit - b'A' + 10])),
        _ => None,
    }
}

const fn simple_escape(escaped: u8) -> Option<char> {
    match escaped {
        b'"' => Some('"'),
        b'\\' => Some('\\'),
        b'/' => Some('/'),
        b'b' => Some('\u{0008}'),
        b'f' => Some('\u{000c}'),
        b'n' => Some('\n'),
        b'r' => Some('\r'),
        b't' => Some('\t'),
        _ => None,
    }
}

const fn invalid_string() -> RequestParseError {
    RequestParseError::Format("request contains an invalid JSON string")
}

const fn invalid_number() -> RequestParseError {
    RequestParseError::Format("request contains an invalid JSON number")
}
