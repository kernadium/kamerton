//! Exact cache republication with original producer authority, null workload and atomic refusals.

use super::cache_chain::Overrides;
use super::optimizer_update_cases::optimizer;
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION};
use super::training_chain::{StatePaths, TrainingChain};
use std::error::Error;

#[test]
fn should_republish_exact_cache_with_original_snapshot_and_require_original_forward_report()
-> Result<(), Box<dyn Error>> {
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        // Given: a forward cache whose original numerical configuration has a batch and loss.
        let chain = TrainingChain::initialized_in(&optimizer("adamw32"), execution)?;
        let parameters = StatePaths::initial().parameters;
        let forward = chain.forward_run(1, &parameters, true)?;
        assert_eq!(
            forward.status.code(),
            Some(0),
            "{}",
            chain.report("outputs/forward-1-report.json")?
        );
        let cache = "outputs/forward-1-activation_cache.bin";
        let producer = "outputs/forward-1-report.json";

        // When: dump uses its null workload, then cached backward uses the copy and original report.
        let dumped = chain.dump_cache(1, cache, producer, false)?;
        let dump_report = chain.report("outputs/dump-1-report.json")?;
        assert_eq!(dumped.status.code(), Some(0), "{dump_report}");
        let copied = "outputs/dump-1-cache.bin";
        let extra = [("activation_cache", copied.to_owned())];
        let backward =
            chain.backward_from_cache((1, 1), &parameters, &extra, Overrides::default())?;

        // Then: bytes and original snapshot are unchanged, and republication is not a producer.
        assert_eq!(chain.read(cache)?, chain.read(copied)?);
        assert_eq!(snapshot(&chain.report(producer)?)?, snapshot(&dump_report)?);
        assert_eq!(
            backward.status.code(),
            Some(0),
            "{}",
            chain.report("outputs/cached-1-report.json")?
        );
        assert!(dump_report.contains("\"verb\":\"dump-activations\""));
        assert!(dump_report.contains("\"producer_verb\":\"forward\""));
        let recursive = chain.dump_cache(2, copied, "outputs/dump-1-report.json", false)?;
        assert_eq!(recursive.status.code(), Some(2));
        assert!(!chain.directory.exists("outputs/dump-2-cache.bin"));
        let batch_dump = chain.dump_cache(3, cache, producer, true)?;
        assert_eq!(batch_dump.status.code(), Some(2));
        assert!(!chain.directory.exists("outputs/dump-3-cache.bin"));
    }
    Ok(())
}

#[test]
fn should_refuse_authenticated_malformed_cache_container_in_both_consumers()
-> Result<(), Box<dyn Error>> {
    // Given: a genuine cache with a corrupted TensorPack header and matching outer content hashes.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let parameters = StatePaths::initial().parameters;
    assert_eq!(
        chain.forward_run(1, &parameters, true)?.status.code(),
        Some(0)
    );
    let cache = "outputs/forward-1-activation_cache.bin";
    let producer = "outputs/forward-1-report.json";
    let original = chain.read(cache)?;
    let mut malformed = original.clone();
    malformed[0] ^= 1;
    let report = chain.report(producer)?.replace(
        &kamerton_cryptography::sha256_hex(&original),
        &kamerton_cryptography::sha256_hex(&malformed),
    );
    chain.directory.write(cache, &malformed)?;
    chain.directory.write(producer, report.as_bytes())?;

    // When: each consumer authenticates those exact changed bytes.
    let backward = chain.backward_from_cache((1, 1), &parameters, &[], Overrides::default())?;
    let dump = chain.dump_cache(1, cache, producer, false)?;

    // Then: both return persisted-format exit 4 and commit no numerical/cache output.
    assert_eq!(backward.status.code(), Some(4));
    assert_eq!(dump.status.code(), Some(4));
    assert!(
        !chain
            .directory
            .exists("outputs/cached-1-gradient_snapshot.bin")
    );
    assert!(
        !chain
            .directory
            .exists("outputs/cached-1-backward_output.bin")
    );
    assert!(!chain.directory.exists("outputs/dump-1-cache.bin"));
    Ok(())
}

fn snapshot(report: &str) -> Result<&str, Box<dyn Error>> {
    let start = report.find("\"snapshots\":[").ok_or("snapshot absent")?;
    let end = report[start..]
        .find("],\"source_state_configuration_sha256\"")
        .ok_or("snapshot boundary absent")?;
    Ok(&report[start..start + end + 1])
}
