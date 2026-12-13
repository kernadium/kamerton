//! rust_burn producer selection over backend-free closed metadata; never ambient substitution.

use super::{EXECUTABLE, Failure, ProtocolJsonValue, implementation, packages};
use kamerton_runner_support::SnapshotProducerRecord;

pub(in super::super) fn validate_producer(
    value: &ProtocolJsonValue,
    backend: &str,
) -> Result<(), Failure> {
    let producer = SnapshotProducerRecord::decode(value).map_err(|reason| (4, reason.into()))?;
    let mut names: Vec<&str> = producer
        .toolchain
        .iter()
        .map(|entry| entry.name.as_ref())
        .collect();
    names.sort_unstable();
    let mut expected = packages(backend)?;
    expected.push("rustc");
    // Both retained rust_burn fusion selections are real producer builds. This metadata identifies
    // the producing build, not the consuming executable's optional fusion feature.
    if backend == "burn_rocm" && names.contains(&"burn-fusion") {
        expected.push("burn-fusion");
    }
    expected.sort_unstable();
    if kamerton_contracts::v1::canonicalize_protocol_json(&producer.implementation)
        .map_err(|reason| (4, reason.to_string()))?
        != kamerton_contracts::v1::canonicalize_protocol_json(&implementation())
            .map_err(|reason| (1, reason.to_string()))?
        || !producer
            .roots
            .iter()
            .any(|path| path.as_ref() == "src/rust/burn/Cargo.toml")
        || names != expected
        || producer.dependency_lock.path.as_ref() != "src/rust/Cargo.lock"
        || producer.build_artifact.path.as_ref() != EXECUTABLE
    {
        return Err((
            2,
            "snapshot producer does not identify an rust_burn build".into(),
        ));
    }
    Ok(())
}
