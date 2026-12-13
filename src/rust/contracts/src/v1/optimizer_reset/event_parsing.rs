//! Exact current reset-event grammar and semantic maps; value/lineage checks remain caller-owned.

use super::event_encoding::{
    ACTION_PREFIX, BLOCK_PREFIX, COHORT_PREFIX, DOWN_PREFIX, FORMATS_PREFIX, GATE_PREFIX,
    GENERATION_PREFIX, INITIALIZATION_PREFIX, INTERMEDIATE_PREFIX, POLICY_PREFIX,
    POST_GENERATION_PREFIX, POST_LEDGER_PREFIX, PRE_GENERATION_PREFIX, PRE_LEDGER_PREFIX,
    PROTOCOL_PREFIX, SCHEMA_PREFIX, SEED_PREFIX, SLICES_PREFIX, SPEC_PREFIX, UP_PREFIX,
    VARIANT_PREFIX,
};
use super::{
    OptimizerResetCoordinate, OptimizerResetEventSlice, OptimizerResetEventValues,
    OptimizerResetSelection,
};

/// Parsed scalar/slice data with no decision, model, lineage or generation authority implied.
pub struct ParsedOptimizerResetEvent<'a> {
    /// Existing reset-event scalar DTO, still awaiting caller-owned validation.
    pub values: OptimizerResetEventValues<'a>,
    /// Encoded schema identifier, not an accepted version.
    pub schema: &'a str,
    /// Ordered encoded slices; model bounds and lineage checks remain caller-owned.
    pub selected_slices: Vec<OptimizerResetEventSlice>,
}

/// Parses the retained exact grammar without selecting authority or replaying a reset.
///
/// # Errors
/// Returns the existing bounded format reason for invalid UTF-8, grammar or decimal extents.
/// Canonical spelling and event semantics still require the caller's authenticated roundtrip.
pub fn parse_optimizer_reset_event(
    bytes: &[u8],
) -> Result<ParsedOptimizerResetEvent<'_>, &'static str> {
    let text = std::str::from_utf8(bytes).map_err(|_| "reset event encoding")?;
    let mut cursor = Cursor { text, at: 0 };
    let maps = super::super::consumed_versions::for_record(
        super::super::consumed_versions::RecordMeaning::NeuronResetEvent,
    )
    .and_then(|versions| versions.canonical_maps())
    .map_err(|_| "event meanings")?;
    let header = header(&mut cursor, &maps)?;
    let selected_slices = slices(&mut cursor, &maps[0])?;
    Ok(ParsedOptimizerResetEvent {
        values: header.values,
        schema: header.schema,
        selected_slices,
    })
}

/// The decoded scalar members, borrowed from the event text.
struct Header<'a> {
    values: OptimizerResetEventValues<'a>,
    schema: &'a str,
}

fn header<'a>(cursor: &mut Cursor<'a>, maps: &[Vec<u8>; 3]) -> Result<Header<'a>, &'static str> {
    cursor.expect(ACTION_PREFIX)?;
    let action_identity_sha256 = cursor.quoted_tail()?;
    cursor.expect(FORMATS_PREFIX)?;
    cursor.expect(std::str::from_utf8(&maps[1]).map_err(|_| "event meanings")?)?;
    cursor.expect(INITIALIZATION_PREFIX)?;
    let initialization_event_identity_sha256 = cursor.quoted_tail()?;
    cursor.expect(VARIANT_PREFIX)?;
    let optimizer_variant_identifier = cursor.quoted_tail()?;
    cursor.expect(SEED_PREFIX)?;
    let parameter_seed = cursor.quoted_tail()?;
    cursor.expect(POLICY_PREFIX)?;
    let policy_identity_sha256 = if cursor.accept("null") {
        None
    } else {
        cursor.expect("\"")?;
        let identity = cursor.quoted_tail()?;
        cursor.expect("\"")?;
        Some(identity)
    };
    cursor.expect(POST_LEDGER_PREFIX)?;
    let post_generation_ledger_sha256 = cursor.quoted_tail()?;
    cursor.expect(POST_GENERATION_PREFIX)?;
    let post_parameter_generation_id = cursor.quoted_tail()?;
    cursor.expect(PRE_LEDGER_PREFIX)?;
    let pre_generation_ledger_sha256 = cursor.quoted_tail()?;
    cursor.expect(PRE_GENERATION_PREFIX)?;
    let pre_parameter_generation_id = cursor.quoted_tail()?;
    cursor.expect(PROTOCOL_PREFIX)?;
    cursor.expect(std::str::from_utf8(&maps[2]).map_err(|_| "event meanings")?)?;
    cursor.expect(SCHEMA_PREFIX)?;
    let schema = cursor.quoted_tail()?;
    cursor.expect("\"")?;
    Ok(Header {
        values: OptimizerResetEventValues {
            action_identity_sha256,
            initialization_event_identity_sha256,
            policy_identity_sha256,
            parameter_seed,
            optimizer_variant_identifier,
            pre_parameter_generation_id,
            post_parameter_generation_id,
            pre_generation_ledger_sha256,
            post_generation_ledger_sha256,
        },
        schema,
    })
}

fn slices(
    cursor: &mut Cursor<'_>,
    spec: &[u8],
) -> Result<Vec<OptimizerResetEventSlice>, &'static str> {
    cursor.expect(SLICES_PREFIX)?;
    let mut slices = Vec::new();
    loop {
        cursor.expect(BLOCK_PREFIX)?;
        let block_number = cursor.decimal()?;
        cursor.expect(INTERMEDIATE_PREFIX)?;
        let intermediate_index = cursor.decimal()?;
        cursor.expect(GENERATION_PREFIX)?;
        let generation = u32::try_from(cursor.decimal()?).map_err(|_| "reset event generation")?;
        cursor.expect(DOWN_PREFIX)?;
        let down = cursor.quoted_tail()?.to_owned();
        cursor.expect(GATE_PREFIX)?;
        let gate = cursor.quoted_tail()?.to_owned();
        cursor.expect(UP_PREFIX)?;
        let up = cursor.quoted_tail()?.to_owned();
        cursor.expect(COHORT_PREFIX)?;
        let cohort = cursor.decimal()?;
        cursor.expect("\"}")?;
        let coordinate = OptimizerResetCoordinate::new(block_number, intermediate_index);
        let selection = OptimizerResetSelection::new(coordinate, cohort, generation);
        slices.push(OptimizerResetEventSlice::new(selection, up, gate, down));
        if !cursor.accept(",") {
            break;
        }
    }
    cursor.expect("]")?;
    cursor.expect(SPEC_PREFIX)?;
    cursor.expect(std::str::from_utf8(spec).map_err(|_| "event meanings")?)?;
    cursor.expect("}")?;
    cursor.finish()?;
    Ok(slices)
}

/// A strict forward reader over the exact grammar; any deviation is a refusal.
struct Cursor<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Cursor<'a> {
    fn accept(&mut self, literal: &str) -> bool {
        let found = self.text[self.at..].starts_with(literal);
        if found {
            self.at += literal.len();
        }
        found
    }

    fn expect(&mut self, literal: &str) -> Result<(), &'static str> {
        if self.accept(literal) {
            Ok(())
        } else {
            Err("reset event grammar")
        }
    }

    /// Returns the text up to the next quote, which the following literal consumes.
    fn quoted_tail(&mut self) -> Result<&'a str, &'static str> {
        let rest = &self.text[self.at..];
        let length = rest
            .find(['"', '\\'])
            .filter(|&length| rest.as_bytes()[length] == b'"')
            .ok_or("reset event grammar")?;
        self.at += length;
        Ok(&rest[..length])
    }

    /// Reads one run of ASCII digits; canonical spelling is proven by the round trip.
    fn decimal(&mut self) -> Result<u64, &'static str> {
        let rest = &self.text[self.at..];
        let length = rest.bytes().take_while(u8::is_ascii_digit).count();
        let value = rest[..length].parse().map_err(|_| "reset event decimal")?;
        self.at += length;
        Ok(value)
    }

    fn finish(&self) -> Result<(), &'static str> {
        if self.at == self.text.len() {
            Ok(())
        } else {
            Err("reset event grammar")
        }
    }
}
