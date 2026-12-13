//! Orchestration source facts plus actual compiler, embedded lock and executed application bytes.
//!
//! External retained build evidence proves source linkage; runtime never invents it by querying HEAD.

use super::super::operation_error::OperationFailure;
use super::snapshot_json::{array, object, string};
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_cryptography::sha256_hex;

const LOCK: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock"));

pub(in crate::runner) use kamerton_runner_support::SourceContext;

/// Controls platform producer services without inventing executable evidence.
#[derive(Clone, Copy)]
pub(in crate::runner) enum ProducerEvidence<'source> {
    /// The process route requires authenticated executable and source evidence.
    Required(Option<&'source SourceContext>),
    /// Memory hosts return artifact bytes only, never producer reports.
    Omitted,
}

impl ProducerEvidence<'_> {
    pub(in crate::runner) fn resolve(self) -> Result<Option<ProtocolJsonValue>, OperationFailure> {
        match self {
            Self::Required(source) => actual(source).map(Some),
            Self::Omitted => Ok(None),
        }
    }
}

pub(in crate::runner) fn actual(
    source: Option<&SourceContext>,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let source = source.ok_or_else(|| {
        OperationFailure::failed(
            "gradient snapshot requires orchestration source commit/tree binding",
        )
    })?;
    let executable = std::env::current_exe().map_err(OperationFailure::io)?;
    let name = executable
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| OperationFailure::failed("executed application identity absent"))?;
    if name.trim_end_matches(".exe") != "kamerton-engine-rust_educational" {
        return Err(OperationFailure::failed(
            "gradient snapshot requires the shipped educational executable",
        ));
    }
    let binary_sha256 = super::super::artifact_authentication::producer_identity()
        .map_err(|_| OperationFailure::io("executed application authentication failed"))?;
    Ok(object(vec![
        (
            "implementation",
            object(vec![
                ("projection_id", string("rust")),
                ("family_id", string("rust_educational")),
                ("engine_id", string("rust_educational")),
                ("registered", ProtocolJsonValue::Boolean(true)),
            ]),
        ),
        ("source", source.record()),
        (
            "toolchain",
            array([object(vec![
                ("name", string("rustc")),
                ("version", string(env!("KAMERTON_RUST_COMPILER_VERSION"))),
            ])]),
        ),
        (
            "dependency_locks",
            files("src/rust/Cargo.lock", &sha256_hex(LOCK)),
        ),
        (
            "build_artifacts",
            files("kamerton-engine-rust_educational", &binary_sha256),
        ),
    ]))
}

fn files(path: &str, sha256: &str) -> ProtocolJsonValue {
    object(vec![
        (
            "files",
            array([object(vec![
                ("path", string(path)),
                ("sha256", string(sha256)),
            ])]),
        ),
        ("absence_reason", ProtocolJsonValue::Null),
    ])
}
