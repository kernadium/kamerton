//! Admit only declared diagnostic namespace/log inputs before native runtime configuration loads.

use std::{env, ffi::OsString, path::Path};

/// Exact benign environment inputs retained beside source-selected native route evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeConfigurationInputs {
    /// Current-directory ancestor search was checked for all four upstream file names.
    pub checked_directory: String,
    /// Only the diagnostic environment namespace and an absolute file log are admissible.
    pub diagnostic_environment: Vec<(String, String)>,
}

impl NativeConfigurationInputs {
    /// Records actual diagnostics and explicit absence of semantic overrides/config files.
    #[must_use]
    pub fn protocol_json(&self) -> kamerton_contracts::v1::ProtocolJsonValue {
        use kamerton_contracts::v1::snapshot_json::{array, object, string};
        object(vec![
            ("checked_directory", string(&self.checked_directory)),
            ("ancestor_configuration_files", string("checked_absent")),
            ("semantic_environment_overrides", string("checked_absent")),
            (
                "diagnostic_environment",
                array(self.diagnostic_environment.iter().map(|(name, value)| {
                    object(vec![("name", string(name)), ("value", string(value))])
                })),
            ),
        ])
    }
}

/// Refuse ambient native runtime semantic changes before upstream initializes its static config.
///
/// # Errors
/// Refuses any CubeCL/Burn semantic environment override or ancestor config, including unreadable
/// files and dangling symlinks. No config is loaded, no environment changed, and no stdout emitted.
pub fn authenticate_native_configuration_inputs() -> Result<NativeConfigurationInputs, String> {
    let cwd = env::current_dir().map_err(|error| error.to_string())?;
    authenticate(&cwd, env::vars_os())
}

pub(crate) fn authenticate(
    directory: &Path,
    environment: impl IntoIterator<Item = (OsString, OsString)>,
) -> Result<NativeConfigurationInputs, String> {
    let mut diagnostic_environment = Vec::new();
    for (name, value) in environment {
        let name = name.to_string_lossy();
        if !name.starts_with("CUBECL_") && !name.starts_with("BURN_") {
            continue;
        }
        let value = value
            .into_string()
            .map_err(|_| "native configuration input is not UTF-8")?;
        admit_diagnostic(&name, &value)?;
        diagnostic_environment.push((name.into_owned(), value));
    }
    require_configuration_absent(directory)?;
    diagnostic_environment.sort();
    Ok(NativeConfigurationInputs {
        checked_directory: directory.to_string_lossy().into_owned(),
        diagnostic_environment,
    })
}

fn admit_diagnostic(name: &str, value: &str) -> Result<(), String> {
    match name {
        "CUBECL_ENVIRONMENT" if valid_namespace(value) => Ok(()),
        "CUBECL_DEBUG_LOG" if Path::new(value).is_absolute() => admit_log_file(Path::new(value)),
        _ => Err(format!("ambient native semantic override refused: {name}")),
    }
}

fn valid_namespace(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn admit_log_file(path: &Path) -> Result<(), String> {
    match path.symlink_metadata() {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        _ => Err(
            "native debug log must select a regular file, not protocol stdout or a device".into(),
        ),
    }
}

fn require_configuration_absent(directory: &Path) -> Result<(), String> {
    for ancestor in directory.ancestors() {
        for name in ["cubecl.toml", "CubeCL.toml", "burn.toml", "Burn.toml"] {
            let candidate = ancestor.join(name);
            match candidate.symlink_metadata() {
                Ok(_) => {
                    return Err(format!(
                        "ambient native runtime configuration refused: {}",
                        candidate.display()
                    ));
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!(
                        "native runtime configuration absence cannot be established: {}: {error}",
                        candidate.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod when_native_configuration_is_admitted_tests;
