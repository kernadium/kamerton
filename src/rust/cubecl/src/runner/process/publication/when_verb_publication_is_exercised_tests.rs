//! Host-side CubeCL verb publication, output reference binding, and execution resolution controls.

use std::error::Error;

use kamerton_contracts::v1::{ExecutionConfiguration, ExecutionConfigurationValues};
use kamerton_cryptography::sha256_hex;

use super::execution_resolution::resolve_execution;
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{TENSORPACK, envelope_request, hip_configuration};
use super::snapshot_lineage_test_support::class_of;
use super::verb_publication::declared_output;
use super::{ExecutionIdentityField, RequestDispatchError};

fn execution_with(
    configuration_id: &str,
    compute_dtype: &str,
    storage_dtype: &str,
) -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_cubecl".into(),
        backend_id: "cubecl_hip".into(),
        provider_id: "project_owned_cubecl".into(),
        configuration_id: configuration_id.into(),
        target_id: "hip".into(),
        device_id: "hip_device_0".into(),
        master_dtype: "fp32".into(),
        compute_dtype: compute_dtype.into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: storage_dtype.into(),
        materialization_permission: "forbid".into(),
    })
}

#[test]
fn should_bind_declared_outputs_and_refuse_fp16_or_unknown_execution_routes()
-> Result<(), Box<dyn Error>> {
    // Given: one request declaring output bytes, an fp16 execution, and an unknown configuration id.
    let cfg = hip_configuration(false, true)?;
    let req = envelope_request("forward", &cfg, vec![], &[("output", TENSORPACK)])?;
    let fp16 = execution_with("rust_cubecl_cubecl_hip_fp16", "fp16", "fp16");
    let unknown = execution_with("rust_cubecl_unknown", "fp32", "fp32");
    // When: bind declared and absent output roles and resolve unsupported executions.
    let bound = declared_output(&req, "output", b"payload").map_err(|e| e.message)?;
    let missing = declared_output(&req, "loss", b"payload");
    let fp16_err = resolve_execution(&fp16);
    let unknown_err = resolve_execution(&unknown);
    // Then: declared outputs retain exact content digest while absent/unsupported routes fail closed.
    assert_eq!(bound.name(), "output");
    assert_eq!(bound.byte_count(), "7");
    assert_eq!(bound.sha256(), sha256_hex(b"payload"));
    assert_eq!(class_of(missing), Some(OperationFailureClass::Failed));
    assert_eq!(fp16_err, Err(RequestDispatchError::Fp16NotInTrainingRecipe));
    assert_eq!(
        unknown_err,
        Err(RequestDispatchError::UnsupportedExecutionIdentity(
            ExecutionIdentityField::ConfigurationId
        ))
    );
    Ok(())
}

#[cfg(feature = "hip")]
mod hip_host_publication_tests {
    use std::error::Error;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use kamerton_contracts::v1::ExecutionConfigurationValues;
    use kamerton_runner_support::authenticate_memory_inputs;

    use super::super::{
        ArtifactPublicationPlan, DispatchRoute, ExecutionIdentityField, RequestDispatchError,
        capability_refusal::CapabilityDenial,
        capability_registry::TARGET_IDENTITY,
        execution_resolution::{admitted_executions, resolve_execution},
        operation_failure::{OperationFailure, OperationFailureClass},
        outcome_report::empty_provenance,
        request_test_support::{TENSORPACK, envelope_request, hip_configuration},
        verb_publication::{
            PreparedOutcome, StateVerb, VerbContext, publish_outcome, publish_state_outcome,
        },
    };
    use crate::engine::CubeClRuntimeRoute;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "kamerton-cubecl-pub-{}-{label}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(dir.join("out"))?;
            Ok(Self(dir))
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn mutated_execution(
        override_fn: fn(&mut ExecutionConfigurationValues),
    ) -> kamerton_contracts::v1::ExecutionConfiguration {
        let mut v = ExecutionConfigurationValues {
            engine_id: "rust_cubecl".into(),
            backend_id: "cubecl_hip".into(),
            provider_id: "project_owned_cubecl".into(),
            configuration_id: "rust_cubecl_cubecl_hip_fp32".into(),
            target_id: "hip".into(),
            device_id: "hip_device_0".into(),
            master_dtype: "fp32".into(),
            compute_dtype: "fp32".into(),
            accumulation_dtype: "fp32".into(),
            storage_dtype: "fp32".into(),
            materialization_permission: "forbid".into(),
        };
        override_fn(&mut v);
        kamerton_contracts::v1::ExecutionConfiguration::new(v)
    }

    fn publish_in_temp(
        label: &str,
        req: &kamerton_contracts::v1::EngineRequest,
        digest: &str,
        auth: &kamerton_runner_support::AuthenticatedInputs,
        src_cfg: &str,
        outcome: PreparedOutcome,
    ) -> Result<(TempDir, i32), Box<dyn Error>> {
        let dir = TempDir::new(label)?;
        let plan = ArtifactPublicationPlan::resolve(
            dir.0.join("request.json"),
            dir.0.join("out/report.json"),
            digest,
            req,
        )
        .map_err(|e| format!("{e:?}"))?;
        let code = publish_state_outcome(
            StateVerb {
                context: VerbContext {
                    request: req,
                    request_sha256: digest,
                    plan: &plan,
                    authenticated: auth,
                    runtime_route: CubeClRuntimeRoute::HipAccelerator,
                    source: None,
                },
                admitted_source_configuration: Some(src_cfg.to_owned()),
            },
            DispatchRoute::Forward,
            outcome,
        )
        .map_err(|e| format!("{e:?}"))?;
        Ok((dir, code))
    }

    #[test]
    fn should_resolve_both_hip_routes_and_name_every_mismatched_execution_field() {
        // Given: both offered HIP execution configurations plus single-field mutations for all 10 fields.
        let offered = admitted_executions();
        type Mutator = fn(&mut ExecutionConfigurationValues);
        let cases: [(Mutator, ExecutionIdentityField); 10] = [
            (
                |v| v.engine_id = "rust_burn".into(),
                ExecutionIdentityField::EngineId,
            ),
            (
                |v| v.backend_id = "cubecl_cpu".into(),
                ExecutionIdentityField::BackendId,
            ),
            (
                |v| v.provider_id = "other".into(),
                ExecutionIdentityField::ProviderId,
            ),
            (
                |v| v.target_id = "cpu".into(),
                ExecutionIdentityField::TargetId,
            ),
            (
                |v| v.device_id = "hip_device_1".into(),
                ExecutionIdentityField::DeviceId,
            ),
            (
                |v| v.master_dtype = "bf16".into(),
                ExecutionIdentityField::MasterDataType,
            ),
            (
                |v| v.compute_dtype = "bf16".into(),
                ExecutionIdentityField::ComputeDataType,
            ),
            (
                |v| v.accumulation_dtype = "bf16".into(),
                ExecutionIdentityField::AccumulationDataType,
            ),
            (
                |v| v.storage_dtype = "bf16".into(),
                ExecutionIdentityField::StorageDataType,
            ),
            (
                |v| v.materialization_permission = "allow".into(),
                ExecutionIdentityField::MaterializationPermission,
            ),
        ];
        // When: resolve offered configs and every single-field mismatch on host CPU.
        let ok_routes: Vec<_> = offered.iter().map(resolve_execution).collect();
        let errs: Vec<_> = cases
            .iter()
            .map(|(f, _)| resolve_execution(&mutated_execution(*f)))
            .collect();
        // Then: both offered HIP routes succeed and every mutation reports its exact field identity.
        assert_eq!(ok_routes, vec![Ok(CubeClRuntimeRoute::HipAccelerator); 2]);
        for ((_, expected), actual) in cases.iter().zip(errs) {
            assert_eq!(
                actual,
                Err(RequestDispatchError::UnsupportedExecutionIdentity(
                    *expected
                ))
            );
        }
    }

    #[test]
    fn should_publish_success_and_every_classified_failure_with_exact_exit_codes_and_provenance()
    -> Result<(), Box<dyn Error>> {
        // Given: one admitted HIP forward request and distinct temp plans for success and 6 failure classes.
        let cfg = hip_configuration(false, true)?;
        let req = envelope_request("forward", &cfg, vec![], &[("output", TENSORPACK)])?;
        let digest = "a".repeat(64);
        let src_cfg = "b".repeat(64);
        let auth = authenticate_memory_inputs(&req, &[], &[]).map_err(|e| format!("{e:?}"))?;
        let ok_dir = TempDir::new("ok")?;
        let ok_plan = ArtifactPublicationPlan::resolve(
            ok_dir.0.join("request.json"),
            ok_dir.0.join("out/report.json"),
            digest.as_str(),
            &req,
        )
        .map_err(|e| format!("{e:?}"))?;
        let ok_code = publish_outcome(
            &req,
            &digest,
            &ok_plan,
            DispatchRoute::Forward,
            Ok((
                vec![kamerton_runner_support::PublishedMember::new(
                    "output",
                    b"ok".to_vec(),
                )],
                empty_provenance(),
            )),
        )
        .map_err(|e| format!("{e:?}"))?;
        let (s_dir, state_ok) = publish_in_temp(
            "state-ok",
            &req,
            &digest,
            &auth,
            &src_cfg,
            Ok((
                vec![kamerton_runner_support::PublishedMember::new(
                    "output",
                    b"ok".to_vec(),
                )],
                empty_provenance(),
            )),
        )?;
        let failures = [
            ("usage", OperationFailure::usage("bad"), 2),
            ("io", OperationFailure::io("corrupt"), 4),
            (
                "nf",
                OperationFailure::classified(OperationFailureClass::NonFinite, "nan"),
                3,
            ),
            ("fail", OperationFailure::failed("failed"), 1),
            ("unimpl", OperationFailure::unimplemented("unserved"), 1),
            (
                "cap",
                OperationFailure::refused(CapabilityDenial::new(
                    CubeClRuntimeRoute::HipAccelerator,
                    None,
                    TARGET_IDENTITY,
                    "no hip",
                )),
                5,
            ),
        ];
        // When: publish every classified failure via publish_state_outcome carrying source provenance.
        let mut codes = Vec::new();
        for (label, failure, expected_code) in failures {
            let (dir, code) = publish_in_temp(label, &req, &digest, &auth, &src_cfg, Err(failure))?;
            let text = std::fs::read_to_string(dir.0.join("out/report.json"))?;
            assert!(text.contains(&src_cfg) && !dir.0.join("out/output.bin").exists());
            codes.push((code, expected_code));
        }
        // Then: success commits output + exit 0, and every refusal commits only its classified report.
        assert_eq!((ok_code, state_ok), (0, 0));
        assert!(
            ok_dir.0.join("out/output.bin").is_file() && s_dir.0.join("out/output.bin").is_file()
        );
        assert!(codes.iter().all(|(actual, expected)| actual == expected));
        Ok(())
    }
}
