//! Real-filesystem recovery at deterministic staging and create-once boundaries.

use std::{error::Error, fs, io::Cursor, path::Path};

use kamerton_cryptography::sha256_hex;

use super::{
    ArtifactPublicationErrorCode, BytePublicationSource, PublicationTransaction, commit_error,
    publish_one,
};
use crate::artifact_publication_typed_test_support::TestDirectory;

#[test]
fn should_roll_back_outputs_when_report_loses_create_once_race() -> Result<(), Box<dyn Error>> {
    // Given: all stages passed preflight before another writer claims the report destination.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    let report_path = directory.path().join("report.json");
    fs::write(&report_path, b"incumbent report")?;

    // When: outputs publish first, report publication fails, and the transaction recovers.
    let failure = transaction
        .publish_all()
        .err()
        .ok_or("report must remain create-once")?;
    assert_eq!(
        failure.code(),
        ArtifactPublicationErrorCode::OutputAlreadyExists
    );
    assert_eq!(fs::read(directory.path().join("first.bin"))?, b"first");
    assert_eq!(fs::read(directory.path().join("second.bin"))?, b"second");
    let observed = transaction.recover(failure);

    // Then: both owned outputs are recovered, but the other writer's report is untouched.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputAlreadyExists
    );
    assert_eq!(
        observed.recovered_published_paths(),
        output_paths(directory.path())
    );
    assert!(observed.manual_recovery_paths().is_empty());
    assert_eq!(fs::read(&report_path)?, b"incumbent report");
    assert_eq!(fs::read_dir(directory.path())?.count(), 2); // Existing outputs directory + report.
    Ok(())
}

#[test]
fn should_recover_earlier_output_when_later_output_loses_create_once_race()
-> Result<(), Box<dyn Error>> {
    // Given: the second destination is claimed after preflight, before the ordered commit.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    let incumbent = directory.path().join("second.bin");
    fs::write(&incumbent, b"other writer")?;

    // When: the first output publishes and the second create-once operation fails.
    let failure = transaction
        .publish_all()
        .err()
        .ok_or("second output must be fresh")?;
    let observed = transaction.recover(failure);

    // Then: only the first owned final is removed, and the report never becomes visible.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputAlreadyExists
    );
    assert_eq!(
        observed.recovered_published_paths(),
        [directory.path().join("first.bin")]
    );
    assert!(observed.manual_recovery_paths().is_empty());
    assert_eq!(fs::read(incumbent)?, b"other writer");
    assert!(!directory.path().join("report.json").exists());
    assert_eq!(fs::read_dir(directory.path())?.count(), 2);
    Ok(())
}

#[test]
fn should_retain_unowned_stage_when_report_identity_changes() -> Result<(), Box<dyn Error>> {
    // Given: the staged report is replaced with equal-length bytes after preflight.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    let report_stage = transaction
        .report
        .as_ref()
        .ok_or("report stage absent")?
        .temporary
        .clone();
    fs::write(&report_stage, b"changed")?;

    // When: authentication refuses that report after both outputs publish.
    let failure = transaction
        .publish_all()
        .err()
        .ok_or("report digest must be checked again")?;
    assert_eq!(
        failure.code(),
        ArtifactPublicationErrorCode::OutputCommitFailed
    );
    let observed = transaction.recover(failure);

    // Then: output rollback completes, while recovery reports and preserves the changed path.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCleanupFailed
    );
    assert_eq!(
        observed.recovered_published_paths(),
        output_paths(directory.path())
    );
    assert_eq!(
        observed.manual_recovery_paths(),
        std::slice::from_ref(&report_stage)
    );
    assert_eq!(fs::read(report_stage)?, b"changed");
    assert!(!directory.path().join("report.json").exists());
    Ok(())
}

#[test]
fn should_finish_rollback_when_report_stage_is_already_absent() -> Result<(), Box<dyn Error>> {
    // Given: an external actor removes the staged report after preflight.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    fs::remove_file(
        &transaction
            .report
            .as_ref()
            .ok_or("report stage absent")?
            .temporary,
    )?;

    // When: commit detects its absence after publishing the outputs, then recovers.
    let failure = transaction
        .publish_all()
        .err()
        .ok_or("missing report cannot commit")?;
    let observed = transaction.recover(failure);

    // Then: an already absent stage is not falsely classified as requiring manual recovery.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCommitFailed
    );
    assert_eq!(
        observed.recovered_published_paths(),
        output_paths(directory.path())
    );
    assert!(observed.manual_recovery_paths().is_empty());
    assert_eq!(fs::read_dir(directory.path())?.count(), 1);
    Ok(())
}

#[test]
fn should_preserve_changed_final_when_partial_output_cannot_be_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: one output committed, its bytes changed, and another writer claimed the next output.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    publish_one(&mut transaction.outputs[0])?;
    let changed = directory.path().join("first.bin");
    fs::write(&changed, b"third")?;
    fs::write(directory.path().join("second.bin"), b"incumbent")?;

    // When: the next real create-once operation fails and recovery checks the earlier final.
    let failure = publish_one(&mut transaction.outputs[1])
        .err()
        .ok_or("later output is occupied")?;
    let observed = transaction.recover(failure);

    // Then: neither nonowned byte identity is removed; only the changed owned path needs help.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCleanupFailed
    );
    assert!(observed.recovered_published_paths().is_empty());
    assert_eq!(
        observed.manual_recovery_paths(),
        std::slice::from_ref(&changed)
    );
    assert_eq!(fs::read(changed)?, b"third");
    assert_eq!(fs::read(directory.path().join("second.bin"))?, b"incumbent");
    assert!(!directory.path().join("report.json").exists());
    assert_eq!(fs::read_dir(directory.path())?.count(), 3);
    Ok(())
}

#[test]
fn should_preserve_output_set_when_published_report_cannot_be_recovered()
-> Result<(), Box<dyn Error>> {
    // Given: a fully linked report was changed before failure recovery could authenticate it.
    // This directly exercises recovery's post-report boundary without a timing-dependent race.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    transaction.publish_all()?;
    let report_path = directory.path().join("report.json");
    fs::write(&report_path, b"changed")?;

    // When: the recovery boundary receives a commit failure with that report still published.
    let observed = transaction.recover(commit_error("commit failed after report link"));

    // Then: the surviving commit marker prevents automatic deletion of either result output.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCleanupFailed
    );
    assert!(observed.recovered_published_paths().is_empty());
    assert_eq!(
        observed.manual_recovery_paths(),
        [
            report_path.clone(),
            directory.path().join("first.bin"),
            directory.path().join("second.bin"),
        ]
    );
    assert_eq!(fs::read(report_path)?, b"changed");
    assert_eq!(fs::read(directory.path().join("first.bin"))?, b"first");
    assert_eq!(fs::read(directory.path().join("second.bin"))?, b"second");
    Ok(())
}

#[test]
fn should_remove_report_before_outputs_when_committed_set_is_recoverable()
-> Result<(), Box<dyn Error>> {
    // Given: a complete transaction reaches recovery with all exact owned identities intact.
    let directory = TestDirectory::new()?;
    let mut transaction = staged_transaction(directory.path())?;
    transaction.publish_all()?;

    // When: the post-report recovery boundary handles a commit failure.
    let observed = transaction.recover(commit_error("commit failed after report link"));

    // Then: recovery evidence is report-first, and every final and stage is absent.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCommitFailed
    );
    assert_eq!(
        observed.recovered_published_paths(),
        [
            directory.path().join("report.json"),
            directory.path().join("first.bin"),
            directory.path().join("second.bin"),
        ]
    );
    assert!(observed.manual_recovery_paths().is_empty());
    assert_eq!(fs::read_dir(directory.path())?.count(), 1);
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[test]
fn should_preserve_symlink_and_target_when_stage_is_replaced() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    // Given: an external writer replaces the first output's stage with a symlink.
    let directory = TestDirectory::new()?;
    let outside = TestDirectory::new()?;
    let target = outside.path().join("incumbent.bin");
    fs::write(&target, b"outside identity")?;
    let mut transaction = staged_transaction(directory.path())?;
    let stage = transaction.outputs[0].temporary.clone();
    fs::remove_file(&stage)?;
    symlink(&target, &stage)?;

    // When: publication and then recovery authenticate the substituted stage.
    let failure = transaction
        .publish_all()
        .err()
        .ok_or("symlink stage must not publish")?;
    let observed = transaction.recover(failure);

    // Then: the substituted link and its external target survive, with exact manual evidence.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCleanupFailed
    );
    assert_eq!(
        observed.manual_recovery_paths(),
        std::slice::from_ref(&stage)
    );
    assert!(observed.recovered_published_paths().is_empty());
    assert_eq!(fs::read_link(stage)?, target);
    assert_eq!(fs::read(&target)?, b"outside identity");
    assert!(!directory.path().join("first.bin").exists());
    assert!(!directory.path().join("report.json").exists());
    Ok(())
}

fn staged_transaction(directory: &Path) -> Result<PublicationTransaction, Box<dyn Error>> {
    let mut transaction = PublicationTransaction::new(directory.to_path_buf());
    let mut first = Cursor::new(b"first");
    let mut second = Cursor::new(b"second");
    let mut report = Cursor::new(b"report!");
    transaction.stage_output(&mut BytePublicationSource::new(
        "first.bin",
        5,
        sha256_hex(b"first"),
        &mut first,
    )?)?;
    transaction.stage_output(&mut BytePublicationSource::new(
        "second.bin",
        6,
        sha256_hex(b"second"),
        &mut second,
    )?)?;
    transaction.stage_report(&mut BytePublicationSource::new(
        "report.json",
        7,
        sha256_hex(b"report!"),
        &mut report,
    )?)?;
    transaction.preflight()?;
    Ok(transaction)
}

fn output_paths(directory: &Path) -> [std::path::PathBuf; 2] {
    [directory.join("first.bin"), directory.join("second.bin")]
}
