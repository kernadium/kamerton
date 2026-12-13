//! Synthetic control records exercise the production wire/state, not numerical acceptance.

use super::*;
use kamerton_contracts::v1::{parse_json, snapshot_json::field};
use std::io::Cursor;

fn opening() -> Open {
    Open {
        request_bytes: b"{}".to_vec(),
        session_id: "0123456789abcdef0123456789abcdef".into(),
        work_limit: 7,
    }
}

#[rstest::rstest]
#[case::exact_maximum(SessionWorkMode::Exact, 4096, true)]
#[case::exact_excess(SessionWorkMode::Exact, 4097, false)]
#[case::positive_prefix_maximum(SessionWorkMode::PositivePrefix, 2_147_483_647, true)]
#[case::positive_prefix_excess(SessionWorkMode::PositivePrefix, 2_147_483_648, false)]
#[case::positive_prefix_zero(SessionWorkMode::PositivePrefix, 0, false)]
fn should_keep_parser_bounds_mode_aware_when_forward_allowance_is_only_a_maximum(
    #[case] mode: SessionWorkMode,
    #[case] maximum: u64,
    #[case] accepted: bool,
) {
    // Given: scalar canonical controls, without any input or numerical allocation by the maximum.
    let open = format!(
        "{{\"kind\":\"open\",\"request\":{{}},\"sequence\":0,\"session_id\":\"0123456789abcdef0123456789abcdef\",\"session_work_limit\":{maximum}}}"
    );
    let run = format!("{{\"kind\":\"run\",\"sequence\":1,\"work_count\":{maximum}}}");
    // When: only explicitly widened positive-prefix parsers admit the wider domain.
    assert_eq!(
        Open::parse_with_mode(open.as_bytes(), mode).is_ok(),
        accepted
    );
    assert_eq!(
        Command::parse_with_mode(run.as_bytes(), mode).is_ok(),
        accepted
    );
    // Then: default/non-cyclic parsing retains its original bound even on the same input bytes.
    assert_eq!(
        Open::parse(open.as_bytes()).is_ok(),
        (1..=4096).contains(&maximum)
    );
    assert_eq!(
        Command::parse(run.as_bytes()).is_ok(),
        (1..=4096).contains(&maximum)
    );
}

#[test]
fn should_report_actual_prefix_when_positive_prefix_finish_is_below_its_declared_maximum()
-> Result<(), SessionError> {
    // Given: a seven-step maximum and an actual acknowledged prefix of one.
    let mut session = Session::with_work_mode(&opening(), SessionWorkMode::PositivePrefix);
    session.accept(&Command::Run {
        sequence: 1,
        count: 1,
    })?;
    session.completed(1)?;
    // When: the controller finishes below the maximum, without outstanding work.
    session.accept(&Command::Finish { sequence: 2 })?;
    // Then: FINISHED records the witness, not the declared maximum, and the session is closed.
    assert_eq!(
        field(
            &session.finished(ProtocolJsonValue::Null),
            "completed_total_work"
        ),
        Some(number(1))
    );
    assert_eq!(
        session.accept(&Command::Empty { sequence: 3 }),
        Err(SessionError::Usage)
    );
    Ok(())
}

#[test]
fn should_refuse_zero_and_outstanding_work_when_mode_allows_prefix_finish()
-> Result<(), SessionError> {
    // Given: a positive-prefix maximum with no actual work completed.
    let mut session = Session::with_work_mode(&opening(), SessionWorkMode::PositivePrefix);
    assert_eq!(
        session.accept(&Command::Finish { sequence: 1 }),
        Err(SessionError::Usage)
    );
    // When: positive work is reserved but has not been acknowledged by its owner.
    session.accept(&Command::Run {
        sequence: 1,
        count: 1,
    })?;
    // Then: neither an outstanding nor a short native completion permits publication.
    assert_eq!(
        session.accept(&Command::Finish { sequence: 2 }),
        Err(SessionError::Usage)
    );
    assert_eq!(session.completed(0), Err(SessionError::Io));
    assert_eq!(
        session.accept(&Command::Finish { sequence: 2 }),
        Err(SessionError::Usage)
    );
    Ok(())
}

#[test]
fn should_retire_positive_prefix_when_a_run_exceeds_remaining_allowance() -> Result<(), SessionError>
{
    // Given: one completed unit under a seven-unit positive-prefix maximum.
    let mut session = Session::with_work_mode(&opening(), SessionWorkMode::PositivePrefix);
    session.accept(&Command::Run {
        sequence: 1,
        count: 1,
    })?;
    session.completed(1)?;
    // When: a RUN attempts seven more rather than the six remaining.
    assert_eq!(
        session.accept(&Command::Run {
            sequence: 2,
            count: 7
        }),
        Err(SessionError::Usage)
    );
    // Then: the already positive prefix cannot be finalized after the refused attempt.
    assert_eq!(
        session.accept(&Command::Finish { sequence: 2 }),
        Err(SessionError::Usage)
    );
    Ok(())
}

#[test]
fn should_retain_received_request_slice_when_canonical_open_contains_unicode()
-> Result<(), SessionError> {
    // Given: the actual original UTF-8 request embedded verbatim in a canonical frame.
    let request = "{\"request_id\":\"unicode-λ\"}".as_bytes();
    let bytes = format!(
        "{{\"kind\":\"open\",\"request\":{},\"sequence\":0,\"session_id\":\"0123456789abcdef0123456789abcdef\",\"session_work_limit\":7}}",
        std::str::from_utf8(request).map_err(|_| SessionError::Io)?
    );
    // When: production parses OPEN and frames its READY.
    let open = Open::parse(bytes.as_bytes())?;
    assert_eq!(open.request_bytes, request);
    let source =
        parse_json(br#"{"seven_field_carrier":"TEST_ONLY"}"#).map_err(|_| SessionError::Io)?;
    let ready = Session::new(&open).ready("actual-raw-hash", source.clone());
    let mut wire = Vec::new();
    write_frame(&mut wire, &ready)?;
    // Then: no source projection or raw request replacement occurs at the shared wire seam.
    let received =
        parse_json(&read_frame(&mut Cursor::new(wire))?).map_err(|_| SessionError::Io)?;
    assert_eq!(field(&received, "source_binding"), Some(source));
    assert_eq!(field(&received, "session_work_limit"), Some(number(7)));
    Ok(())
}

#[rstest::rstest]
#[case::wrong_kind("open", "ready")]
#[case::wrong_sequence("\"sequence\":0", "\"sequence\":1")]
#[case::bad_nonce("0123456789abcdef0123456789abcdef", "bad")]
#[case::uppercase_nonce("0123456789abcdef0123456789abcdef", "0123456789ABCDEF0123456789ABCDEF")]
#[case::zero_work("\"session_work_limit\":7", "\"session_work_limit\":0")]
#[case::excess_work("\"session_work_limit\":7", "\"session_work_limit\":4097")]
#[case::scalar_request("\"request\":{}", "\"request\":7")]
#[case::noncanonical("{\"kind\"", "{ \"kind\"")]
#[case::extra_field("\"kind\":", "\"extra\":0,\"kind\":")]
fn should_refuse_invalid_open_before_admitting_any_prepared_owner(
    #[case] before: &str,
    #[case] after: &str,
) {
    // Given: one independently malformed adjacent OPEN control.
    let valid = r#"{"kind":"open","request":{},"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":7}"#;
    let changed = valid.replace(before, after);
    // When: the actual shared opening parser examines the original frame bytes.
    let observed = Open::parse(changed.as_bytes());
    // Then: no request can reach source admission, loading, READY or numerical execution.
    assert!(observed.is_err());
}

#[rstest::rstest]
#[case::noncanonical(br#"{ "kind":"empty","sequence":1}"#)]
#[case::duplicate(br#"{"kind":"empty","kind":"run","sequence":1}"#)]
#[case::extra(br#"{"extra":0,"kind":"empty","sequence":1}"#)]
#[case::fraction(br#"{"kind":"run","sequence":1,"work_count":0.5}"#)]
#[case::zero(br#"{"kind":"run","sequence":1,"work_count":0}"#)]
#[case::oversized(br#"{"kind":"run","sequence":1,"work_count":4097}"#)]
#[case::unsafe_sequence(br#"{"kind":"empty","sequence":9007199254740992}"#)]
#[case::unknown(br#"{"kind":"train","sequence":1}"#)]
fn should_refuse_malformed_control_before_it_can_reserve_work(#[case] bytes: &[u8]) {
    // Given/When: independently malformed controls meet the real closed parser.
    // Then: no command capable of reaching engine work is produced.
    assert!(Command::parse(bytes).is_err());
}

#[rstest::rstest]
#[case::missing_prefix(vec![])]
#[case::truncated_prefix(vec![0, 0])]
#[case::empty(vec![0, 0, 0, 0])]
#[case::oversized(vec![1, 0, 0, 1])]
#[case::truncated_body(vec![0, 0, 0, 2, b'{'])]
fn should_refuse_invalid_frame_without_scanning_for_another_boundary(#[case] bytes: Vec<u8>) {
    // Given/When: the real blocking reader receives missing/invalid/truncated bytes.
    // Then: it refuses instead of ignoring a partial frame.
    assert_eq!(read_frame(&mut Cursor::new(bytes)), Err(SessionError::Io));
}

#[test]
fn should_preserve_outstanding_failure_and_exact_cumulative_completion() -> Result<(), SessionError>
{
    // Given: seven actual forwards admitted once; EMPTY carries no work.
    let mut session = Session::new(&opening());
    session.accept(&Command::Empty { sequence: 1 })?;
    assert_eq!(field(&session.empty(), "sequence"), Some(number(1)));
    assert_eq!(
        session.accept(&Command::Finish { sequence: 2 }),
        Err(SessionError::Usage)
    );
    // When: a short RUN is reserved but the engine reports only partial work.
    session.accept(&Command::Run {
        sequence: 2,
        count: 3,
    })?;
    assert_eq!(session.completed(2), Err(SessionError::Io));
    // Then: no next command/retry can reuse that partially consumed allowance.
    assert_eq!(
        session.accept(&Command::Run {
            sequence: 3,
            count: 1
        }),
        Err(SessionError::Usage)
    );
    let mut healthy = Session::new(&opening());
    healthy.accept(&Command::Run {
        sequence: 1,
        count: 3,
    })?;
    assert_eq!(
        field(&healthy.completed(3)?, "completed_work"),
        Some(number(3))
    );
    assert_eq!(
        healthy.accept(&Command::Run {
            sequence: 1,
            count: 1
        }),
        Err(SessionError::Usage)
    );
    assert_eq!(
        healthy.accept(&Command::Run {
            sequence: 2,
            count: 5
        }),
        Err(SessionError::Usage)
    );
    healthy.accept(&Command::Run {
        sequence: 2,
        count: 4,
    })?;
    assert_eq!(
        field(&healthy.completed(7)?, "completed_total_work"),
        Some(number(7))
    );
    healthy.accept(&Command::Finish { sequence: 3 })?;
    assert_eq!(
        healthy.accept(&Command::Empty { sequence: 4 }),
        Err(SessionError::Usage)
    );
    Ok(())
}

#[test]
fn should_return_io_failure_when_response_cannot_be_written() {
    // Given: a real response projector and a closed writer.
    struct Closed;
    impl std::io::Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    // When: the real wire writer attempts the acknowledgement.
    let observed = write_frame(&mut Closed, &Session::new(&opening()).empty());
    // Then: no success can be manufactured from an unflushed acknowledgement.
    assert_eq!(observed, Err(SessionError::Io));
}
