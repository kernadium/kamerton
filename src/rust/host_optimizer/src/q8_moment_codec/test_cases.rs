//! Test-only reader for the shared, exact q8 codec vectors.

use std::collections::HashSet;
use std::error::Error;

use kamerton_contracts::v1::{ProtocolJsonValue, parse_json};
use kamerton_dtypes::{BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind};

const HARD_CASES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json"
));
// The retained census consists of nine encodes and three independent decodes for each moment.
const ENCODE_CASE_COUNT_PER_MOMENT: usize = 9;
const DECODE_CASE_COUNT_PER_MOMENT: usize = 3;
const BINARY32_HEX_WIDTH: usize = 8;

type CaseError = Box<dyn Error>;

/// One typed test case; encode cases also supply expected encoded bytes for testing decode.
pub struct Q8HardCase {
    /// Stable fixture ID used in mismatch diagnostics.
    pub id: Box<str>,
    /// First (signed) or second (unsigned) moment.
    pub kind: BlockwiseQ8MomentKind,
    /// Raw values to encode, or none for a decode-only case.
    pub input: Option<Vec<f32>>,
    /// Expected encoded bytes, also supplied directly to the decoder.
    pub codes: Vec<u8>,
    /// Exact scale word of the encoded block.
    pub scale: f32,
    decoded_words: Vec<u32>,
}

impl Q8HardCase {
    /// Check the actual encoded bytes and scale without floating-point equality.
    pub fn assert_encoded(&self, codes: &[u8], scales: &[f32]) {
        assert_eq!(codes, self.codes, "{}: encoded codes", self.id);
        let scale_words: Vec<_> = scales.iter().map(|scale| scale.to_bits()).collect();
        assert_eq!(scale_words, [self.scale.to_bits()], "{}: scale", self.id);
    }

    /// Check every decoded bit, including signed zero and subnormal values.
    pub fn assert_decoded(&self, values: &[f32]) {
        let words: Vec<_> = values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(words, self.decoded_words, "{}: decoded words", self.id);
    }
}

/// Loads the sole shared fixture, validating its case roster and every block extent.
///
/// # Errors
/// Refuses malformed data, duplicate or absent IDs, and the wrong encode/decode census.
pub fn load_hard_cases() -> Result<Vec<Q8HardCase>, CaseError> {
    let document = parse_json(HARD_CASES)?;
    if number(field(&document, "block_size")?)? != BLOCKWISE_Q8_BLOCK_SIZE.to_string() {
        return Err("unexpected q8 fixture block size".into());
    }
    let mut cases = Vec::new();
    let mut case_ids = HashSet::new();
    for row in array(field(&document, "cases")?)? {
        let id = string(field(row, "id")?)?;
        if id.is_empty() || !case_ids.insert(id) {
            return Err(format!("missing or duplicated q8 fixture ID: {id:?}").into());
        }
        cases.push(parse_case(row, id).map_err(|error| format!("{id}: {error}"))?);
    }
    check_case_counts(&cases)?;
    Ok(cases)
}

fn check_case_counts(cases: &[Q8HardCase]) -> Result<(), CaseError> {
    for kind in [BlockwiseQ8MomentKind::First, BlockwiseQ8MomentKind::Second] {
        let (encodes, decodes) = cases.iter().filter(|case| case.kind == kind).fold(
            (0, 0),
            |(encodes, decodes), case| match case.input {
                Some(_) => (encodes + 1, decodes),
                None => (encodes, decodes + 1),
            },
        );
        if (encodes, decodes) != (ENCODE_CASE_COUNT_PER_MOMENT, DECODE_CASE_COUNT_PER_MOMENT) {
            return Err(
                format!("unexpected q8 fixture census for {kind:?}: {encodes}/{decodes}").into(),
            );
        }
    }
    Ok(())
}

fn parse_case(row: &ProtocolJsonValue, id: &str) -> Result<Q8HardCase, CaseError> {
    let kind = match string(field(row, "kind")?)? {
        "signed_first_moment" => BlockwiseQ8MomentKind::First,
        "unsigned_second_moment" => BlockwiseQ8MomentKind::Second,
        unknown => return Err(format!("unknown q8 moment kind {unknown:?}").into()),
    };
    let (input, codes_field, scale_field) = match string(field(row, "operation")?)? {
        "encode" => (
            Some(block(row, "input_words", |value| {
                Ok(f32::from_bits(word(value)?))
            })?),
            "expected_codes",
            "expected_scale_word",
        ),
        "decode" => (None, "codes", "scale_word"),
        unknown => return Err(format!("unknown q8 operation {unknown:?}").into()),
    };
    Ok(Q8HardCase {
        id: id.into(),
        kind,
        input,
        codes: block(row, codes_field, |value| Ok(number(value)?.parse()?))?,
        scale: f32::from_bits(word(field(row, scale_field)?)?),
        decoded_words: block(row, "expected_decoded_words", word)?,
    })
}

fn block<Value>(
    row: &ProtocolJsonValue,
    name: &str,
    parse: impl Fn(&ProtocolJsonValue) -> Result<Value, CaseError>,
) -> Result<Vec<Value>, CaseError> {
    let values = array(field(row, name)?)?;
    if values.len() != BLOCKWISE_Q8_BLOCK_SIZE {
        return Err(format!("wrong q8 block length for {name}: {}", values.len()).into());
    }
    values.iter().map(parse).collect()
}

fn field<'value>(
    row: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, CaseError> {
    row.object_members()
        .and_then(|members| members.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing q8 fixture field {name}").into())
}

fn array(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], CaseError> {
    match value {
        ProtocolJsonValue::Array(values) => Ok(values),
        _ => Err("q8 fixture field must be an array".into()),
    }
}

fn number(value: &ProtocolJsonValue) -> Result<&str, CaseError> {
    match value {
        ProtocolJsonValue::Number(lexeme) => Ok(lexeme),
        _ => Err("q8 fixture field must be a number".into()),
    }
}

fn string(value: &ProtocolJsonValue) -> Result<&str, CaseError> {
    match value {
        ProtocolJsonValue::String(text) => Ok(text),
        _ => Err("q8 fixture field must be a string".into()),
    }
}

fn word(value: &ProtocolJsonValue) -> Result<u32, CaseError> {
    let hex = string(value)?;
    if hex.len() != BINARY32_HEX_WIDTH
        || !hex
            .bytes()
            .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
    {
        return Err(format!("malformed q8 binary32 word {hex:?}").into());
    }
    Ok(u32::from_str_radix(hex, 16)?)
}
