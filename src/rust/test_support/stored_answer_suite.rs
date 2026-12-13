//! Shared six-scenario stored-answer suite support routed through the ONE canonical judge.

#[path = "canonical_comparison"]
mod canonical {
    pub(super) mod authentication;
    pub(super) mod graph;
    pub(super) mod optimizer;
    pub(super) mod result;
    pub(super) mod transport;
}
#[path = "stored_answer_tensorpack.rs"]
pub(crate) mod tensorpack;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, ExecutionConfiguration, InitializationRecord,
    ModelConfiguration, NumericDataType, serialize_configuration,
};
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{
    answer_directory, read_current_golden_case, read_retained_cas_reference, retained_array,
    retained_field, retained_json, retained_text,
};

pub(crate) use canonical::result::calibration_closure::{
    CalibrationClosure, JudgmentEnforcement, PhaseOutcomeContext, RoleDisposition,
    RoleDispositionTally, RoleOutcome, StoredRoleKey, format_failures, parse_calibration_rows,
    role_failed_with, role_passed, slice_calibration_phase, slice_calibration_rows, tally_outcomes,
    verify_calibration_closure,
};
pub(crate) use tensorpack::{
    ForwardNameConvention, decode_tensorpack_bytes, encode_backward_tensorpack,
    find_non_square_control_gap_role, mutate_tensorpack_bf16_codes, mutate_tensorpack_fp32_first,
    project_forward_tensorpack, replace_optimizer_state_tensorpack, retype_tensorpack_record,
    transpose_tensorpack_record,
};

/// Authenticated starting artifacts loaded for one optimizer apply phase.
pub(crate) struct OptimizerStartingArtifacts {
    pub(crate) parameters: AuthenticatedArtifact,
    pub(crate) descriptor: AuthenticatedArtifact,
    pub(crate) state_tensorpack: AuthenticatedArtifact,
    pub(crate) ledger: AuthenticatedArtifact,
    pub(crate) initialization: InitializationRecord,
    pub(crate) parameter_generation_id: String,
}

/// One authenticated artifact payload loaded from a golden case manifest.
#[derive(Clone, Debug)]
pub(crate) struct AuthenticatedArtifact {
    pub(crate) digest_sha256: String,
    pub(crate) bytes: Vec<u8>,
}

/// Named `(family, role)` identity targeted by baseline and planted-fault assertions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TargetedRole {
    pub(crate) family: &'static str,
    pub(crate) role: &'static str,
}

impl TargetedRole {
    pub(crate) const fn new(family: &'static str, role: &'static str) -> Self {
        Self { family, role }
    }
}

/// Aggregated canonical outcomes for one scenario slice.
#[derive(Clone, Debug)]
pub(crate) struct SliceReport {
    pub(crate) roster_id: String,
    pub(crate) outcomes: Vec<RoleOutcome>,
    pub(crate) exact_failures: Vec<String>,
}

impl SliceReport {
    pub(crate) fn tally(&self) -> RoleDispositionTally {
        tally_outcomes(&self.outcomes)
    }

    pub(crate) fn role_passed(&self, family: &str, role: &str) -> bool {
        role_passed(&self.outcomes, family, role)
    }

    pub(crate) fn role_failed_with(&self, family: &str, role: &str, reason_id: &str) -> bool {
        role_failed_with(&self.outcomes, family, role, reason_id)
    }

    pub(crate) fn failure_summary(&self) -> String {
        format_failures(&self.outcomes)
    }
}

/// Authenticated golden case manifest for reading fixtures without fallback substitution.
pub(crate) struct GoldenCaseManifest {
    pub(crate) roster_id: String,
    pub(crate) case_id: String,
    pub(crate) numeric_mode: String,
    pub(crate) manifest_reference: ProtocolJsonValue,
    manifest_sha256: String,
    artifacts: BTreeMap<String, ProtocolJsonValue>,
    objects_root: PathBuf,
}

impl GoldenCaseManifest {
    /// Loads and authenticates one golden case manifest through `kamerton_runner_support`.
    pub(crate) fn open(roster_id: &str, numeric_mode: &str) -> Result<Self, String> {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let manifest_reference = read_current_golden_case(&repository, roster_id, numeric_mode)?;
        let objects_root = answer_directory(&repository, "docs/evidence/goldens/v1")?;
        let manifest_sha256 =
            retained_text(retained_field(&manifest_reference, "sha256")?)?.to_owned();
        let manifest_bytes = read_retained_cas_reference(&objects_root, &manifest_reference)?;
        let manifest_document = retained_json(&manifest_bytes)?;
        let case_id = retained_text(retained_field(&manifest_document, "case_id")?)?.to_owned();
        let mut artifacts = BTreeMap::new();
        for entry in retained_array(retained_field(&manifest_document, "artifacts")?)? {
            let role = retained_text(retained_field(entry, "role")?)?.to_owned();
            if artifacts.insert(role.clone(), entry.clone()).is_some() {
                return Err(format!("duplicated manifest artifact role {role}"));
            }
        }
        Ok(Self {
            roster_id: roster_id.to_owned(),
            case_id,
            numeric_mode: numeric_mode.to_owned(),
            manifest_reference,
            manifest_sha256,
            artifacts,
            objects_root,
        })
    }

    /// Reads and authenticates one exact artifact role listed in this case manifest.
    pub(crate) fn load_artifact(&self, role: &str) -> Result<AuthenticatedArtifact, String> {
        let entry = self
            .artifacts
            .get(role)
            .ok_or_else(|| format!("missing manifest role {role} in {}", self.roster_id))?;
        let digest_sha256 = retained_text(retained_field(entry, "sha256")?)?.to_owned();
        let bytes = read_retained_cas_reference(&self.objects_root, entry)?;
        Ok(AuthenticatedArtifact {
            digest_sha256,
            bytes,
        })
    }

    /// Loads one single-record 32-bit TensorPack artifact and decodes its shape and little-endian words.
    pub(crate) fn load_single_tensor_words<TWord>(
        &self,
        role: &str,
        expected_type: ElementDataType,
        decode_word: fn([u8; 4]) -> TWord,
    ) -> Result<(TensorShape, Vec<TWord>), String> {
        let mut records = decode_tensorpack_bytes(&self.load_artifact(role)?.bytes)?;
        let record = records
            .pop()
            .filter(|_| records.is_empty())
            .ok_or_else(|| format!("expected exactly one tensor record in {role}"))?;
        if record.data_type() != expected_type {
            return Err(format!("expected {expected_type:?} record in {role}"));
        }
        let (chunks, remainder) = record.payload().as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(format!("unaligned 32-bit tensor payload in {role}"));
        }
        let shape = TensorShape::new(record.dimensions()).map_err(|error| error.to_string())?;
        let values = chunks.iter().copied().map(decode_word).collect();
        Ok((shape, values))
    }

    /// Admits the manifest's BF16 configuration rebound onto the full `ExecutionConfiguration`
    /// returned by `resolve_execution`.
    pub(crate) fn admit_bf16_configuration(
        &self,
        resolve_execution: impl FnOnce(
            &ExecutionConfiguration,
        ) -> Result<ExecutionConfiguration, String>,
    ) -> Result<AdmittedConfiguration, String> {
        let payload = self.load_artifact("configuration")?;
        let original = AdmittedConfiguration::admit(
            &payload.bytes,
            payload.bytes.len() as u64,
            &payload.digest_sha256,
        )
        .map_err(|error| error.to_string())?;
        if original.execution_configuration().compute_data_type() != NumericDataType::Bfloat16 {
            return Err(format!("scenario {} is not BF16", self.roster_id));
        }
        let execution = resolve_execution(original.execution_configuration())?;
        if &execution == original.execution_configuration() {
            return Ok(original);
        }
        let rebound = ConfigurationRecord::new(
            *original.model_configuration(),
            original.optimizer_configuration().copied(),
            execution,
            original.workload_configuration().copied(),
        );
        let serialized = serialize_configuration(&rebound).map_err(|error| error.to_string())?;
        AdmittedConfiguration::admit(
            &serialized,
            serialized.len() as u64,
            &sha256_hex(&serialized),
        )
        .map_err(|error| error.to_string())
    }

    /// Loads and authenticates all starting optimizer artifacts and initialization record.
    pub(crate) fn load_optimizer_starting_artifacts(
        &self,
        prefix: &str,
        model: &ModelConfiguration,
    ) -> Result<OptimizerStartingArtifacts, String> {
        let parameters = self.load_artifact(&format!("{prefix}_starting_parameters"))?;
        let descriptor = self.load_artifact(&format!("{prefix}_starting_optimizer_state"))?;
        let state_tensorpack =
            self.load_artifact(&format!("{prefix}_starting_optimizer_state_tensorpack"))?;
        let ledger = self.load_artifact(&format!("{prefix}_starting_neuron_reset_ledger"))?;
        let initialization_artifact = self.load_artifact("initialization_record")?;
        let descriptor_json = retained_json(&descriptor.bytes)?;
        let parameter_generation_id =
            retained_text(retained_field(&descriptor_json, "parameter_generation_id")?)?.to_owned();
        let initialization = InitializationRecord::admit(
            &initialization_artifact.bytes,
            initialization_artifact.bytes.len() as u64,
            &initialization_artifact.digest_sha256,
            model,
        )
        .map_err(|error| error.to_string())?;
        Ok(OptimizerStartingArtifacts {
            parameters,
            descriptor,
            state_tensorpack,
            ledger,
            initialization,
            parameter_generation_id,
        })
    }

    /// Returns phase metadata binding canonical responses back to this authenticated manifest.
    pub(crate) fn phase_context<'a>(&'a self, phase_id: &'a str) -> PhaseOutcomeContext<'a> {
        PhaseOutcomeContext {
            case_id: &self.case_id,
            roster_id: &self.roster_id,
            numeric_mode: &self.numeric_mode,
            phase_id,
            manifest_sha256: &self.manifest_sha256,
        }
    }
}

fn repository_python() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(".venv/bin/python")
}

/// Sends one phase's forward and backward TensorPacks to the ONE canonical Python judge.
pub(crate) fn compare_graph_phase(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    phase_id: &str,
    forward: &[u8],
    backward: &[u8],
) -> Result<ProtocolJsonValue, String> {
    canonical::graph::compare_graph_phase(
        manifest_reference,
        numeric_mode,
        phase_id,
        forward,
        backward,
        &repository_python(),
    )
}

/// Sends one optimizer phase's four member payloads to the ONE canonical per-role judge.
pub(crate) fn compare_optimizer_roles(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    members: &[Vec<u8>; 4],
) -> Result<ProtocolJsonValue, String> {
    canonical::optimizer::compare_optimizer_with_mode(
        manifest_reference,
        numeric_mode,
        apply_number,
        members,
        canonical::transport::OptimizerComparisonScope::PerRole,
        &repository_python(),
    )
}

/// Loads the canonical calibrated inventory map `StoredRoleKey -> control_screen_met`.
pub(crate) fn load_expected_inventory() -> Result<BTreeMap<StoredRoleKey, bool>, String> {
    let payload = canonical::transport::load_calibration_rows(&repository_python())?;
    parse_calibration_rows(&payload)
}

/// Evaluates graph TensorPacks through the ONE canonical judge with explicit enforcement mode.
pub(crate) fn evaluate_graph_payloads(
    case: &GoldenCaseManifest,
    phase_id: &str,
    forward: &[u8],
    backward: &[u8],
    enforcement: JudgmentEnforcement,
) -> Result<SliceReport, String> {
    let response = compare_graph_phase(
        &case.manifest_reference,
        &case.numeric_mode,
        phase_id,
        forward,
        backward,
    )?;
    let forward_digest = sha256_hex(forward);
    let backward_digest = sha256_hex(backward);
    let outcomes = canonical::result::calibration_closure::extract_graph_outcomes(
        case.phase_context(phase_id),
        [&forward_digest, &backward_digest],
        &response,
        enforcement,
    )?;
    Ok(SliceReport {
        roster_id: case.roster_id.clone(),
        outcomes,
        exact_failures: Vec::new(),
    })
}

/// Evaluates optimizer member payloads through the ONE canonical judge with explicit enforcement.
pub(crate) fn evaluate_optimizer_payloads(
    case: &GoldenCaseManifest,
    apply_number: u64,
    members: &[Vec<u8>; 4],
    enforcement: JudgmentEnforcement,
) -> Result<SliceReport, String> {
    let phase_id = format!("apply{apply_number:02}");
    let response = compare_optimizer_roles(
        &case.manifest_reference,
        &case.numeric_mode,
        apply_number,
        members,
    )?;
    let digests = [
        sha256_hex(&members[0]),
        sha256_hex(&members[1]),
        sha256_hex(&members[2]),
        sha256_hex(&members[3]),
    ];
    let parsed = canonical::result::calibration_closure::extract_optimizer_outcomes(
        case.phase_context(&phase_id),
        [&digests[0], &digests[1], &digests[2], &digests[3]],
        &response,
        enforcement,
    )?;
    Ok(SliceReport {
        roster_id: case.roster_id.clone(),
        outcomes: parsed.outcomes,
        exact_failures: parsed.exact_failures,
    })
}

/// Verifies scenario counts, zero canonical failures, and exact two-way calibration closure.
pub(crate) fn assert_calibrated_slice(
    label: &str,
    report: &SliceReport,
    expected_slice: &BTreeMap<StoredRoleKey, bool>,
) -> Result<CalibrationClosure, String> {
    let tally = report.tally();
    let expected_passed = expected_slice.values().filter(|&&met| met).count();
    let expected_no_evidence = expected_slice.len() - expected_passed;
    eprintln!(
        "{label} scenario={} total={} passed={} no_evidence={} failed={}",
        report.roster_id, tally.total, tally.passed, tally.no_evidence, tally.failed
    );
    if expected_slice.is_empty() {
        return Err(format!("{label} expected calibration slice is empty"));
    }
    if tally.failed != 0 {
        return Err(format!(
            "{label} canonical TOL-001 failures in {}: {}",
            report.roster_id,
            report.failure_summary()
        ));
    }
    let verified = verify_calibration_closure(&report.outcomes, expected_slice)?;
    if verified.passed != expected_passed || verified.no_evidence != expected_no_evidence {
        return Err(format!(
            "{label} closure count mismatch in {}: got ({}, {}) expected ({expected_passed}, {expected_no_evidence})",
            report.roster_id, verified.passed, verified.no_evidence
        ));
    }
    Ok(verified)
}
