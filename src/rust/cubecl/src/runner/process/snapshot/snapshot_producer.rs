//! Orchestration source facts plus actual compiler, runtime packages, lock and executed bytes.
//!
//! External retained build evidence proves source linkage; runtime never invents it by querying
//! HEAD. Registered rust_cubecl reports its current registry implementation identity using the existing
//! PROTOCOL-001 snapshot_identity.producer_identity schema.

use kamerton_contracts::v1::{
    ProtocolJsonValue, SnapshotProducerValues, locked_rust_toolchain, project_snapshot_producer,
};
use kamerton_cryptography::sha256_hex;

use crate::engine::CubeClRuntimeRoute;

use super::artifact_authentication;
use super::operation_failure::OperationFailure;
use super::snapshot_json::{object, string};

/// The rust_cubecl executable's file name, which producer records and argv name.
pub(super) const EXECUTABLE: &str = "kamerton-engine-rust_cubecl";
/// Locked packages that compiled or executed the graph on each route.
#[cfg(test)]
const CPU_PACKAGES: [&str; 5] = [
    "cubecl",
    "cubecl-cpu",
    "cubecl-llvm",
    "llvm-sys",
    "tracel-llvm-bundler",
];
const HIP_PACKAGES: [&str; 7] = [
    "cubecl",
    "cubecl-hip",
    "cubecl-hip-sys",
    "cubecl-cpp",
    "cubecl-llvm",
    "llvm-sys",
    "tracel-llvm-bundler",
];
const LOCK: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock"));

pub(super) use kamerton_runner_support::SourceContext;

/// Checks retained producer facts without substituting this process's source or binary identity.
pub(super) fn validate(value: &ProtocolJsonValue, backend: &str) -> Result<(), OperationFailure> {
    require_fields(
        value,
        &[
            "implementation",
            "source",
            "toolchain",
            "dependency_locks",
            "build_artifacts",
        ],
    )?;
    let implementation = value
        .object_member("implementation")
        .ok_or_else(|| OperationFailure::io("producer implementation absent"))?;
    validate_implementation_shape(implementation)?;
    let expected = implementation_identity();
    if super::snapshot_json::digest(implementation)? != super::snapshot_json::digest(&expected)? {
        return Err(OperationFailure::usage(
            "producer implementation differs from rust_cubecl execution",
        ));
    }
    validate_source(value)?;
    validate_toolchain(value, backend)?;
    for (name, path) in [
        ("dependency_locks", "src/rust/Cargo.lock"),
        ("build_artifacts", EXECUTABLE),
    ] {
        validate_files(
            value
                .object_member(name)
                .ok_or_else(|| OperationFailure::io("producer files absent"))?,
            path,
        )?;
    }
    Ok(())
}

fn validate_source(value: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    let producer = kamerton_runner_support::SnapshotProducerRecord::decode(value)
        .map_err(OperationFailure::io)?;
    if !producer
        .roots
        .iter()
        .any(|path| path.as_ref() == "src/rust/cubecl/Cargo.toml")
    {
        return Err(OperationFailure::usage(
            "producer configured rust_cubecl source paths differ",
        ));
    }
    Ok(())
}

fn validate_implementation_shape(value: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    require_fields(
        value,
        &["projection_id", "family_id", "engine_id", "registered"],
    )?;
    if ["projection_id", "family_id"]
        .iter()
        .any(|name| value.string_member(name).is_none())
        || !matches!(
            value.object_member("engine_id"),
            Some(ProtocolJsonValue::Null | ProtocolJsonValue::String(_))
        )
        || !matches!(
            value.object_member("registered"),
            Some(ProtocolJsonValue::Boolean(_))
        )
    {
        return Err(OperationFailure::io(
            "producer implementation field type differs",
        ));
    }
    Ok(())
}

fn validate_toolchain(value: &ProtocolJsonValue, backend: &str) -> Result<(), OperationFailure> {
    let packages: &[&str] = match backend {
        #[cfg(test)]
        "cubecl_cpu" => &CPU_PACKAGES,
        "cubecl_hip" => &HIP_PACKAGES,
        _ => return Err(OperationFailure::usage("gradient producer backend differs")),
    };
    let mut names = packages.to_vec();
    names.push("rustc");
    names.sort_unstable();
    let Some(ProtocolJsonValue::Array(rows)) = value.object_member("toolchain") else {
        return Err(OperationFailure::io("producer toolchain is not an array"));
    };
    if rows.len() != names.len() {
        return Err(OperationFailure::io(
            "producer toolchain inventory is incomplete",
        ));
    }
    for (row, name) in rows.iter().zip(names) {
        require_fields(row, &["name", "version"])?;
        if row.object_member("name") != Some(&string(name))
            || !matches!(row.string_member("version"), Some(version) if !version.is_empty())
        {
            return Err(OperationFailure::io("producer toolchain identity invalid"));
        }
    }
    Ok(())
}

fn require_fields(value: &ProtocolJsonValue, names: &[&str]) -> Result<(), OperationFailure> {
    let members = value
        .object_members()
        .ok_or_else(|| OperationFailure::io("producer object required"))?;
    if members.len() != names.len() || names.iter().any(|name| value.object_member(name).is_none())
    {
        return Err(OperationFailure::io("producer object fields differ"));
    }
    Ok(())
}

fn validate_files(value: &ProtocolJsonValue, path: &str) -> Result<(), OperationFailure> {
    use kamerton_contracts::v1::require_producer_sha256_member;
    require_fields(value, &["files", "absence_reason"])?;
    let Some(ProtocolJsonValue::Array(files)) = value.object_member("files") else {
        return Err(OperationFailure::io(
            "producer file inventory is not an array",
        ));
    };
    if files.len() != 1 || value.object_member("absence_reason") != Some(&ProtocolJsonValue::Null) {
        return Err(OperationFailure::io("producer file identity absent"));
    }
    require_fields(&files[0], &["path", "sha256"])?;
    if files[0].object_member("path") != Some(&string(path)) {
        return Err(OperationFailure::io("producer file path differs"));
    }
    require_producer_sha256_member(&files[0], "sha256")
        .map_err(|error| super::producer_report::ProducerReportError::from(error).into_failure())?;
    Ok(())
}

/// Returns the closed producer identity of this executable on `route`.
pub(super) fn actual(
    source: Option<&SourceContext>,
    route: CubeClRuntimeRoute,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let source = source.ok_or_else(|| {
        OperationFailure::failed(
            "a graph snapshot requires orchestration source commit/tree binding",
        )
    })?;
    let executable = std::env::current_exe().map_err(OperationFailure::io)?;
    let name = executable
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| OperationFailure::failed("executed application identity absent"))?;
    if name.trim_end_matches(".exe") != EXECUTABLE {
        return Err(OperationFailure::failed(
            "a graph snapshot requires the shipped CubeCL executable",
        ));
    }
    let binary_sha256 = artifact_authentication::producer_identity()
        .map_err(|_| OperationFailure::io("executed application authentication failed"))?;
    Ok(project_snapshot_producer(SnapshotProducerValues {
        implementation: implementation_identity(),
        commit: source.commit(),
        tree: source.tree(),
        roots: &source.roots(),
        toolchain: toolchain(route)?,
        lock_sha256: &sha256_hex(LOCK),
        executable: EXECUTABLE,
        executable_sha256: &binary_sha256,
    }))
}

/// Projects the current registered preview tuple without adding execution qualification.
fn implementation_identity() -> ProtocolJsonValue {
    object(vec![
        ("projection_id", string("rust")),
        ("family_id", string("rust_cubecl")),
        ("engine_id", string("rust_cubecl")),
        ("registered", ProtocolJsonValue::Boolean(true)),
    ])
}

/// Returns every consumed compiler and graph runtime package, unique and UTF-8 sorted by name.
fn toolchain(route: CubeClRuntimeRoute) -> Result<ProtocolJsonValue, OperationFailure> {
    let packages: &[&str] = match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => &CPU_PACKAGES,
        CubeClRuntimeRoute::HipAccelerator => &HIP_PACKAGES,
    };
    locked_rust_toolchain(LOCK, env!("KAMERTON_RUST_COMPILER_VERSION"), packages)
        .map_err(OperationFailure::failed)
}

#[cfg(test)]
mod when_registered_producer_is_projected_tests {
    use super::*;

    #[rstest::rstest]
    #[case::null_engine_id("engine_id", ProtocolJsonValue::Null)]
    #[case::unregistered_flag("registered", ProtocolJsonValue::Boolean(false))]
    fn should_refuse_unregistered_identity_fields_when_a_registered_cubecl_producer_is_consumed(
        #[case] name: &str,
        #[case] unregistered: ProtocolJsonValue,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Given: the current tuple and untouched placeholders for unrelated later-stage fields.
        let ProtocolJsonValue::Object(members) = implementation_identity() else {
            return Err("implementation object absent".into());
        };
        let mut members = members.to_vec();
        // When: substitute one shape-valid unregistered implementation identity field.
        members
            .iter_mut()
            .find(|(key, _)| key.as_ref() == name)
            .ok_or("implementation field absent")?
            .1 = unregistered;
        let producer = object(vec![
            ("implementation", ProtocolJsonValue::Object(members.into())),
            ("source", ProtocolJsonValue::Null),
            ("toolchain", ProtocolJsonValue::Null),
            ("dependency_locks", ProtocolJsonValue::Null),
            ("build_artifacts", ProtocolJsonValue::Null),
        ]);
        // Then: admission refuses the foreign implementation before unrelated placeholder fields.
        assert!(matches!(
            validate(&producer, "cubecl_hip"),
            Err(OperationFailure {
                class: super::super::operation_failure::OperationFailureClass::Usage,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn should_bind_the_registered_preview_when_projecting_a_cubecl_producer()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: the literal current rust_cubecl registry tuple, independent of the projection helper.
        let expected = br#"{"engine_id":"rust_cubecl","family_id":"rust_cubecl","projection_id":"rust","registered":true}"#;
        // When: project the implementation used by both snapshot publication and admission.
        let actual =
            kamerton_contracts::v1::canonicalize_protocol_json(&implementation_identity())?;
        // Then: the unchanged closed schema identifies the registered preview exactly.
        assert_eq!(actual, expected);
        Ok(())
    }
}
