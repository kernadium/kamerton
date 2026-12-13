//! Pure environment selectors: no global environment mutation or device initialization.

use super::*;
use std::{error::Error, fs};

#[test]
fn should_record_only_diagnostic_inputs_when_semantic_overrides_are_absent()
-> Result<(), Box<dyn Error>> {
    // Given: an explicit development namespace and file log, not stdout logging.
    let inputs = [
        ("CUBECL_ENVIRONMENT".into(), "owned-dev-01".into()),
        (
            "CUBECL_DEBUG_LOG".into(),
            "/owned-build/compilation.log".into(),
        ),
    ];
    // When: these benign diagnostic controls are admitted before config initialization.
    let observed = authenticate(Path::new("/nonexistent-native-fixture"), inputs)?;
    // Then: both actual values survive route disclosure, no hidden semantic override.
    assert_eq!(observed.diagnostic_environment.len(), 2);
    assert_eq!(observed.diagnostic_environment[0].0, "CUBECL_DEBUG_LOG");
    Ok(())
}

#[test]
fn should_refuse_when_autotune_semantics_are_overridden() -> Result<(), Box<dyn Error>> {
    // Given: an otherwise selected route with an ambient tuning override.
    let input = [("CUBECL_AUTOTUNE_LEVEL".into(), "full".into())];
    // When: authenticate the ambient native configuration inputs.
    // Then: enforce absence before upstream caches that configuration.
    assert_eq!(
        authenticate(Path::new("/nonexistent-native-fixture"), input)
            .err()
            .ok_or("semantic override admitted")?,
        "ambient native semantic override refused: CUBECL_AUTOTUNE_LEVEL"
    );
    Ok(())
}

#[rstest::rstest]
#[case::literal("stdout")]
#[cfg_attr(unix, case::absolute_alias("/dev/stdout"))]
fn should_refuse_when_compilation_logging_would_pollute_protocol_stdout(#[case] destination: &str) {
    // Given: the literal stdout selector or its independently named absolute alias.
    let input = [("CUBECL_DEBUG_LOG".into(), destination.into())];
    // When: authenticate the requested compilation log destination.
    // Then: refuse without opening or printing to protocol stdout.
    assert!(authenticate(Path::new("/nonexistent-native-fixture"), input).is_err());
}

#[test]
fn should_refuse_when_an_ancestor_contains_runtime_configuration() -> Result<(), Box<dyn Error>> {
    // Given: an existing ancestor config, with a process-unique owned temporary root.
    let root = env::temp_dir().join(format!("kamerton-native-config-{}", std::process::id()));
    fs::create_dir(&root)?;
    fs::create_dir(root.join("child"))?;
    fs::write(root.join("burn.toml"), b"[cubecl]\n")?;
    // When: current-directory configuration discovery would reach that ancestor.
    let refusal = authenticate(&root.join("child"), [])
        .err()
        .ok_or("ancestor config admitted")?;
    // Then: refuse even before parsing the file; preserve no hidden runtime selection.
    fs::remove_dir_all(&root)?;
    assert!(refusal.contains("ambient native runtime configuration refused:"));
    Ok(())
}
