//! Shared test-only Python transport to the ONE canonical judge.

use super::authentication;
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

/// Start the canonical reference under its pinned numerics profile.
///
/// Every test that runs the reference as a judge uses this one environment: the forced Haswell
/// kernels with one thread, the fixed L2 size OpenBLAS assumes, and NumPy's X86_V4 dispatch off.
pub(crate) fn canonical_reference_command(python: &Path, python_path: &Path) -> Command {
    let mut command = Command::new(python);
    command
        .env("PYTHONPATH", python_path)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OPENBLAS_CORETYPE", "Haswell")
        .env("OPENBLAS_L2_SIZE", "2048")
        .env("NPY_DISABLE_CPU_FEATURES", "X86_V4");
    command
}

const CALIBRATION_INVENTORY: &str = r#"
import json
import sys
from pathlib import Path

from kamerton_canonical.diagnostics.tolerance_calibration import (
    CALIBRATION_PATH,
    comparison_policy,
)
from kamerton_canonical.diagnostics.tolerance_calibration_store import (
    registered_calibration_rows,
)

source_root = Path(sys.argv[1])
calibration_path = source_root / CALIBRATION_PATH
if source_root.resolve(strict=True) != source_root:
    raise RuntimeError("source root must be canonical")
if any(path.is_symlink() for path in (calibration_path, *calibration_path.parents[:3])):
    raise RuntimeError("calibrated registry must not traverse symlinks")
if not calibration_path.is_file():
    raise RuntimeError("calibrated registry must be a regular file")
policy = comparison_policy(source_root)
selected = {tuple(row) for row in policy["normative_value"]["scope"]["calibrated_inventory"]}
rows = registered_calibration_rows(calibration_path.read_bytes())
if not rows:
    raise RuntimeError("registered_calibration_rows returned no calibration entries")
if set(rows) != selected:
    raise RuntimeError("calibrated inventory identity differs")
payload = []
for key, row in sorted(rows.items()):
    case_id, roster_id, numeric_mode, phase_id, family, role = key
    control_screen_met = row["control_screen_met"]
    if not isinstance(control_screen_met, bool):
        raise RuntimeError(f"non-boolean control_screen_met for {roster_id}/{phase_id}/{role}")
    payload.append(
        {
            "case_id": case_id,
            "roster_id": roster_id,
            "numeric_mode": numeric_mode,
            "phase_id": phase_id,
            "family": family,
            "role": role,
            "control_screen_met": control_screen_met,
        }
    )
print(json.dumps(payload, allow_nan=False, separators=(",", ":")))
"#;

/// Reads the canonical calibration registry dynamically through the public Python API.
///
/// # Errors
/// Refuses missing interpreter, Python execution failure, or malformed JSON output.
pub(crate) fn load_calibration_rows(python: &Path) -> Result<ProtocolJsonValue, String> {
    run_canonical_json_script(
        CALIBRATION_INVENTORY,
        ProtocolJsonValue::Object(Vec::new().into()),
        python,
    )
}

pub(super) fn judge_with_interpreter(
    script: &str,
    input: ProtocolJsonValue,
    python: &Path,
) -> Result<ProtocolJsonValue, String> {
    run_canonical_json_script(
        &format!("{}\n{script}", authentication::PRELUDE),
        input,
        python,
    )
}

pub(super) fn run_canonical_json_script(
    script: &str,
    input: ProtocolJsonValue,
    python: &Path,
) -> Result<ProtocolJsonValue, String> {
    if !python.is_file() {
        return Err("locked repository interpreter is absent; use the existing bootstrap".into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let source = std::env::var_os("KAMERTON_TEST_TOLERANCE_SOURCE_ROOT")
        .map_or_else(|| root.clone(), std::path::PathBuf::from);
    let mut child = canonical_reference_command(python, &source.join("canonical-reference/src"))
        .arg("-c")
        .arg(script)
        .arg(&source)
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| error.to_string())?;
    child
        .stdin
        .take()
        .ok_or("canonical judge stdin absent")?
        .write_all(&canonicalize_protocol_json(&input).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    let output = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "canonical judge refused: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    if output.stdout.len() > 1_048_576 {
        return Err("canonical judge output exceeds the focused diagnostic bound".into());
    }
    parse_json(&output.stdout).map_err(|error| error.to_string())
}

/// Granularity requested from the canonical optimizer judge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OptimizerComparisonScope {
    WholeAsset,
    PerRole,
}

impl OptimizerComparisonScope {
    const fn include_roles(self) -> bool {
        match self {
            Self::WholeAsset => false,
            Self::PerRole => true,
        }
    }
}

pub(super) fn optimizer_request(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    members: &[Vec<u8>; 4],
    scope: OptimizerComparisonScope,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            ("manifest_reference".into(), manifest_reference.clone()),
            ("numeric_mode".into(), string(numeric_mode)),
            ("phase".into(), string(format!("apply{apply_number:02}"))),
            (
                "include_roles".into(),
                ProtocolJsonValue::Boolean(scope.include_roles()),
            ),
            (
                "members".into(),
                ProtocolJsonValue::Array(members.iter().map(|value| bytes(value)).collect()),
            ),
        ]
        .into(),
    )
}

pub(super) fn string(value: impl Into<Box<str>>) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.into())
}

pub(super) fn bytes(value: &[u8]) -> ProtocolJsonValue {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(value.len() * 2);
    for byte in value {
        hex.push(char::from(DIGITS[usize::from(byte >> 4)]));
        hex.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    ProtocolJsonValue::Object(
        vec![
            ("payload_hex".into(), string(hex)),
            ("byte_count".into(), string(value.len().to_string())),
            (
                "sha256".into(),
                string(kamerton_cryptography::sha256_hex(value)),
            ),
        ]
        .into(),
    )
}
