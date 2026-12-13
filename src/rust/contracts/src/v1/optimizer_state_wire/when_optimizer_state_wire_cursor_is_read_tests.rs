use super::{OptimizerStateWireCursor, OptimizerStateWireLexicalError};

#[test]
fn should_refuse_invalid_utf8_when_cursor_is_created() {
    // Given: a byte slice containing an invalid UTF-8 sequence.
    let invalid = [0xff, 0xfe];

    // When: constructing the wire cursor.
    let result = OptimizerStateWireCursor::new(&invalid);

    // Then: construction refuses with the lexical error.
    assert!(matches!(result, Err(OptimizerStateWireLexicalError)));
}

#[test]
fn should_refuse_escapes_and_control_bytes_when_ascii_string_is_read()
-> Result<(), OptimizerStateWireLexicalError> {
    // Given: quoted strings containing a backslash escape or a control byte.
    let mut escaped = OptimizerStateWireCursor::new(br#""a\nb""#)?;
    let mut control = OptimizerStateWireCursor::new(b"\"a\x01b\"")?;

    // When: reading each quoted ASCII string.
    let escaped_result = escaped.read_ascii_string();
    let control_result = control.read_ascii_string();

    // Then: both are refused.
    assert_eq!(escaped_result, Err(OptimizerStateWireLexicalError));
    assert_eq!(control_result, Err(OptimizerStateWireLexicalError));
    Ok(())
}

#[test]
fn should_enforce_bounds_and_positivity_when_integers_are_read()
-> Result<(), OptimizerStateWireLexicalError> {
    // Given: quoted and unquoted decimal inputs at and beyond their bounds.
    let mut zero_cursor = OptimizerStateWireCursor::new(br#""0""#)?;
    let mut overflow_cursor = OptimizerStateWireCursor::new(br#""11""#)?;
    let mut u32_cursor = OptimizerStateWireCursor::new(b"42")?;

    // When: reading with positivity and maximum constraints.
    let zero_refusal = zero_cursor.read_quoted_u64(10, true);
    let overflow_refusal = overflow_cursor.read_quoted_u64(10, false);
    let valid_u32 = u32_cursor.read_u32(42);

    // Then: zero and overflow are refused while the in-bound u32 succeeds.
    assert_eq!(zero_refusal, Err(OptimizerStateWireLexicalError));
    assert_eq!(overflow_refusal, Err(OptimizerStateWireLexicalError));
    assert_eq!(valid_u32, Ok(42));
    Ok(())
}

#[test]
fn should_validate_sha256_and_trailing_bytes_when_wire_is_finished()
-> Result<(), OptimizerStateWireLexicalError> {
    // Given: a valid lowercase SHA-256 followed by an unexpected trailing byte, plus an uppercase digest.
    let valid_digest = "a".repeat(64);
    let trailing_wire = format!("\"{valid_digest}\"x");
    let uppercase_wire = format!("\"{}\"", "A".repeat(64));
    let mut trailing_cursor = OptimizerStateWireCursor::new(trailing_wire.as_bytes())?;
    let mut uppercase_cursor = OptimizerStateWireCursor::new(uppercase_wire.as_bytes())?;

    // When: reading the digests and finishing the trailing cursor.
    let read_valid = trailing_cursor.read_sha256();
    let finish_trailing = trailing_cursor.finish();
    let read_uppercase = uppercase_cursor.read_sha256();

    // Then: the valid digest reads, trailing bytes fail finish, and uppercase is refused.
    assert_eq!(read_valid, Ok(valid_digest.as_str()));
    assert_eq!(finish_trailing, Err(OptimizerStateWireLexicalError));
    assert_eq!(read_uppercase, Err(OptimizerStateWireLexicalError));
    Ok(())
}
