//! Cheap ordinary setup/transport refusals, without saved captures or numerical sweeps.

use super::qualification_setup::{
    existing_file, explicit_path, require_fresh_retention, run_owned_retention_path,
};
use crate::runner::canonical_comparison;
use kamerton_contracts::v1::ProtocolJsonValue;
use rstest::rstest;
use std::{error::Error, ffi::OsString, path::Path};

#[rstest]
#[case::absent(None)]
#[case::empty(Some(OsString::new()))]
fn should_refuse_missing_setup_when_an_explicit_qualification_path_is_required(
    #[case] value: Option<OsString>,
) {
    // Given: no selected input/output path, not a default owner directory.
    // When: the same explicit qualification setup boundary is evaluated.
    let result = explicit_path(value);
    // Then: missing setup is a hard error, never an empty successful observation.
    assert_eq!(
        result,
        Err("explicit qualification setup path is required".into())
    );
}

#[rstest]
#[case::missing_file("absent-qualification-interpreter")]
#[case::directory("src")]
fn should_refuse_unusable_inputs_when_the_qualification_file_locator_is_checked(
    #[case] relative: &str,
) {
    // Given: an absent file or a directory cannot be the selected interpreter.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    // When: the actual setup boundary checks this exact locator.
    let result = existing_file(Some(path.into_os_string()));
    // Then: no fallback interpreter or capture is selected.
    assert_eq!(
        result,
        Err("explicit qualification input file is absent".into())
    );
}

#[test]
fn should_bind_a_repository_relative_input_when_cargo_runs_from_its_package()
-> Result<(), Box<dyn Error>> {
    // Given: an explicit root-relative source file and the same file located from this package.
    let selected = OsString::from("src/rust/Cargo.toml");
    let expected = Path::new(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml");
    // When: the ordinary qualification locator validates this supplied relative path.
    let actual = existing_file(Some(selected))?;
    // Then: it selects that repository file, not a package-relative path or fallback.
    assert!(actual.is_absolute());
    assert_eq!(actual.canonicalize()?, expected.canonicalize()?);
    Ok(())
}

#[test]
fn should_refuse_an_absent_repository_relative_qualification_input() {
    // Given: a deliberately absent explicitly selected root-relative file.
    let selected = OsString::from("absent-rust_optimized-qualification-input");
    // When: the same input boundary resolves and checks that exact locator.
    let result = existing_file(Some(selected));
    // Then: repository anchoring never supplies an alternative interpreter or input.
    assert_eq!(
        result,
        Err("explicit qualification input file is absent".into())
    );
}

#[test]
fn should_preserve_the_supplied_locator_when_an_explicit_input_file_exists()
-> Result<(), Box<dyn Error>> {
    // Given: this test's existing executable provides a hermetic regular-file control.
    let path = std::env::current_exe()?;
    // When: setup validates a selected regular file without starting a judge.
    let actual = existing_file(Some(path.clone().into_os_string()))?;
    // Then: it retains the locator, making no interpreter authentication or numerical claim.
    assert_eq!(actual, path);
    Ok(())
}

#[test]
fn should_preserve_an_absolute_retention_locator_without_selecting_another_run()
-> Result<(), Box<dyn Error>> {
    // Given: an explicitly selected absolute capture path, without an implicit scratch fallback.
    let selected = std::env::temp_dir().join("explicit-qualification-retention");
    // When: the actual retention locator resolves that supplied absolute path.
    let actual = run_owned_retention_path(Some(selected.clone().into_os_string()), None)?;
    // Then: ownership remains with the explicit caller, not a substituted directory.
    assert_eq!(actual, selected);
    Ok(())
}

#[rstest]
#[case::absent(None, "explicit qualification setup path is required")]
#[case::relative(
    Some(OsString::from("build/tmp")),
    "qualification requires an existing absolute run scratch directory"
)]
fn should_refuse_relative_retention_without_an_explicit_absolute_run_scratch(
    #[case] scratch: Option<OsString>,
    #[case] expected: &str,
) {
    // Given: relative capture names and absent or relative run ownership.
    // When: the retention boundary evaluates the exact supplied scratch locator.
    let result = run_owned_retention_path(
        Some(OsString::from("build/rust_optimized/optimizer")),
        scratch,
    );
    // Then: no repository or system temporary directory becomes an implicit fallback.
    assert_eq!(result, Err(expected.into()));
}

#[test]
fn should_refuse_a_retention_path_that_escapes_the_run_owned_scratch() {
    // Given: an explicit scratch directory and a relative output that would leave its ownership.
    // When: the retention boundary evaluates the parent traversal.
    let result = run_owned_retention_path(
        Some(OsString::from("../another-run")),
        Some(std::env::temp_dir().into_os_string()),
    );
    // Then: no other run's evidence is selected or modified.
    assert_eq!(
        result,
        Err("qualification retention path leaves the run scratch directory".into())
    );
}

#[test]
fn should_isolate_two_runs_and_refuse_reusing_either_occupied_retention_directory()
-> Result<(), Box<dyn Error>> {
    // Given: two newly created run scratch directories and one already retained capture root.
    let directory = std::env::temp_dir().join(format!(
        "kamerton-qualification-ownership-{}",
        std::process::id()
    ));
    std::fs::create_dir(&directory)?;
    let original = directory.join("optimizer");
    require_fresh_retention(&original)?;
    std::fs::write(
        original.join("prior-evidence"),
        b"immutable earlier capture",
    )?;
    let mut outputs = Vec::new();
    for run in ["first-run", "second-run"] {
        let scratch = directory.join(run);
        std::fs::create_dir(&scratch)?;
        let selected = Some(OsString::from("optimizer"));
        let output =
            run_owned_retention_path(selected.clone(), Some(scratch.clone().into_os_string()))?;
        // When: the same registered name resolves once for producer and again for its reader.
        assert_eq!(
            output,
            run_owned_retention_path(selected, Some(scratch.into_os_string()))?
        );
        require_fresh_retention(&output)?;
        std::fs::write(output.join("current-evidence"), run.as_bytes())?;
        // Then: a fresh different run is allowed, but each occupied run still refuses unchanged.
        assert_eq!(
            require_fresh_retention(&output),
            Err("qualification retention directory is not fresh".into())
        );
        assert_eq!(
            std::fs::read(original.join("prior-evidence"))?,
            b"immutable earlier capture"
        );
        outputs.push(output);
    }
    assert_ne!(outputs[0], outputs[1]);
    std::fs::remove_dir_all(directory)?; // Only this test's own newly created temporary files.
    Ok(())
}

#[rstest]
#[case::optimizer(false)]
#[case::elementary(true)]
fn should_keep_transport_refusal_when_the_explicit_interpreter_is_absent(#[case] elementary: bool) {
    // Given: an absent explicit interpreter and deliberately unjudged payloads.
    let absent = Path::new(env!("CARGO_MANIFEST_DIR")).join("absent-qualification-interpreter");
    assert!(!absent.exists());
    // When: the existing checking-only transport checks its required host locator first.
    let result = if elementary {
        canonical_comparison::compare_optimizer_elementary_with_interpreter(
            &ProtocolJsonValue::Null,
            "bf16",
            1,
            b"[]",
            &absent,
        )
    } else {
        canonical_comparison::compare_optimizer_with_interpreter(
            &ProtocolJsonValue::Null,
            "bf16",
            1,
            &std::array::from_fn(|_| Vec::new()),
            &absent,
        )
    };
    // Then: neither transport starts or authenticates a judge, and neither produces a verdict.
    assert!(result.is_err_and(|error| error.contains("locked repository interpreter is absent")));
}
