//! Every supplied capture subset is complete, read-only, and preserves the inherited final metric.
use super::{
    inspection_capture_test_support as fixture,
    operation_failure::OperationFailureClass,
    when_inspection_cache_is_consumed_tests::{configuration, ordinary_forward},
};
use crate::runner::diagnostic_snapshot::{CubeClDiagnosticCaptureError, OrdinaryEngineSnapshot};
use cubecl::cpu::CpuDevice;
use kamerton_contracts::v1::{ArtifactReference, ElementDataType};
use kamerton_diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticInspectionRequest, DiagnosticLayerSignal,
    DiagnosticNeuronSignal, ReadOnlyDiagnosticEngineSnapshot,
};
use kamerton_tensorpack::encode_tensorpack;
use std::error::Error;

#[test]
fn should_consume_each_complete_capture_subset_without_fabricating_activations()
-> Result<(), Box<dyn Error>> {
    // Given: both stored dtype cases with all existing synthetic selected capture subsets.
    // When: each case joins its complete raw captures without an optional cache.
    for dtype in ["fp32", "bf16"] {
        observe_subsets(dtype)?;
    }
    // Then: the helper retains observed raw metrics and absent activation evidence.
    Ok(())
}

fn observe_subsets(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: real checkpoint parameters and explicitly synthetic raw-capture decoder fixtures.
    let state = crate::runner::when_training_state_is_composed_tests::training_from_configuration(
        &cubecl::Device::Cpu(CpuDevice),
        configuration(dtype)?,
    )?;
    let configuration = state.configuration();
    let dump = crate::dump_state(state.engine())?;
    let generation = dump.artifact().parameter_generation_id().as_str();
    let fingerprint = dump.artifact().parameter_fingerprint().as_str();
    crate::transfer_observation::take();
    for mask in 1..16 {
        let records = fixture::records(configuration, generation, &"a".repeat(64), mask)?;
        let bytes = encode_tensorpack(records.clone())?;
        let artifact = fixture::reference("diagnostic_capture", &bytes);
        let decoded =
            fixture::decode(configuration, records, generation).map_err(|error| error.message)?;
        let groups = fixture::GROUPS
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1 << index) != 0)
            .map(|(_, group)| format!("\"{group}\""))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            decoded.selection,
            format!("{{\"signal_groups\":[{groups}]}}").as_bytes()
        );
        let mut snapshot = OrdinaryEngineSnapshot::capture(
            configuration,
            (
                dump.bytes(),
                dump.artifact().byte_count(),
                dump.artifact().sha256(),
            ),
        )?;
        // When: the fully validated selected raw evidence is adopted without a cache.
        snapshot.adopt_backward(decoded.signals, artifact.sha256(), generation, fingerprint)?;
        assert_eq!(
            snapshot
                .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
                .is_some(),
            mask & 1 != 0
        );
        assert_eq!(
            snapshot
                .layer_signal(0, DiagnosticLayerSignal::ActivationGradient)
                .is_some(),
            mask & 2 != 0
        );
        let final_layer = configuration.model_configuration().block_count() as usize;
        let output = snapshot.layer_signal(final_layer, DiagnosticLayerSignal::ActivationGradient);
        assert_eq!(output.is_some(), mask & 4 != 0);
        if let Some(output) = output {
            assert!(output.values().values().iter().all(|value| *value == 3.0));
        }
        assert_eq!(snapshot.per_sample_losses().is_some(), mask & 8 != 0);
        assert!(
            snapshot
                .layer_signal(0, DiagnosticLayerSignal::Activation)
                .is_none()
        );
        assert_capture_projection(configuration, &snapshot, dump.bytes(), artifact)?;
    }
    assert_eq!(crate::transfer_observation::take(), Default::default());
    Ok(())
}

fn assert_capture_projection(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    snapshot: &OrdinaryEngineSnapshot,
    parameters: &[u8],
    artifact: ArtifactReference,
) -> Result<(), Box<dyn Error>> {
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        snapshot,
        None,
    ))?;
    // Then: raw gradient metrics can be observed, but no asserted digest supplies activation evidence.
    assert!(
        inspection
            .metrics()
            .iter()
            .filter(|metric| metric.field().field_id().ends_with("activation_statistics"))
            .all(|metric| metric.disposition() == DiagnosticEvidenceDisposition::NoEvidence)
    );
    let projected = super::inspection_json::project(
        &inspection,
        snapshot.parameter_generation_id(),
        &[
            fixture::reference("parameters", parameters),
            artifact,
            ArtifactReference::new(
                "diagnostic_capture_report".into(),
                kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID.into(),
                "application/json".into(),
                "report.json".into(),
                "4".into(),
                "c".repeat(64).into(),
            ),
        ],
        configuration.model_configuration().block_count() as u64,
    )
    .map_err(|error| error.message)?;
    assert!(!String::from_utf8(projected)?.contains(&"a".repeat(64)));
    Ok(())
}

#[test]
fn should_refuse_every_broken_capture_before_exposing_a_signal() -> Result<(), Box<dyn Error>> {
    // Given: both dtype cases and the existing independently broken synthetic captures.
    // When: each case runs complete closed decoding before read-only adoption.
    for dtype in ["fp32", "bf16"] {
        reject_copies(dtype)?;
    }
    // Then: the helper preserves typed malformed/nonfinite refusals and no exposed signal.
    Ok(())
}

fn reject_copies(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: valid synthetic containers altered at exactly one inventory or metadata boundary.
    let configuration = configuration(dtype)?;
    let generation = "1".repeat(64);
    let records = fixture::records(&configuration, &generation, &"a".repeat(64), 15)?;
    let mut cases = Vec::new();
    for index in 0..records.len() {
        // Removing a whole optional singleton group changes the authenticated selection, not
        // the container inventory. Its producer join is tested separately.
        if matches!(
            records[index].name().as_str(),
            "output_gradient" | "per_sample_loss" | "blocks.00000000.gated_activation_gradient"
        ) {
            continue;
        }
        let mut copy = records.clone();
        copy.remove(index);
        cases.push((copy, OperationFailureClass::Io));
    }
    let mut extra = records.clone();
    extra.push(fixture::record(
        "foreign",
        ElementDataType::Unsigned8,
        &[1],
        &[0],
    )?);
    cases.push((extra, OperationFailureClass::Io));
    cases.push((
        fixture::replace(
            &records,
            "metadata.capture_numeric_trace",
            ElementDataType::Unsigned8,
            &[],
            &[2],
        )?,
        OperationFailureClass::Io,
    ));
    cases.push((
        fixture::replace(
            &records,
            "metadata.cache_integrity_digest",
            ElementDataType::Unsigned8,
            &[64],
            "A".repeat(64).as_bytes(),
        )?,
        OperationFailureClass::Io,
    ));
    cases.push((
        fixture::replace(
            &records,
            "metadata.parameter_generation_id",
            ElementDataType::Unsigned8,
            &[64],
            "2".repeat(64).as_bytes(),
        )?,
        OperationFailureClass::Usage,
    ));
    cases.extend(nonfinite_copies(&records)?);
    crate::transfer_observation::take();
    for (copy, expected) in cases {
        // When: complete closed decoding runs before a read-only snapshot receives any signal.
        let failure = fixture::decode(&configuration, copy, &generation)
            .err()
            .ok_or("accepted broken capture")?;
        // Then: malformed evidence and nonfinite evidence remain typed failures, not NoEvidence.
        assert_eq!(failure.class, expected, "{}", failure.message);
    }
    assert!(
        fixture::decode(
            &configuration,
            fixture::records(&configuration, &generation, &"a".repeat(64), 0)?,
            &generation
        )
        .is_err()
    );
    assert_eq!(crate::transfer_observation::take(), Default::default());
    Ok(())
}

type RefusalCase = (
    Vec<kamerton_tensorpack::TensorRecord>,
    OperationFailureClass,
);
fn nonfinite_copies(
    records: &[kamerton_tensorpack::TensorRecord],
) -> Result<Vec<RefusalCase>, Box<dyn Error>> {
    let mut cases = Vec::new();
    for record in records
        .iter()
        .filter(|record| record.data_type() != ElementDataType::Unsigned8)
    {
        let mut bytes = record.payload().to_vec();
        if record.data_type() == ElementDataType::Binary32 {
            bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        } else {
            bytes[..2].copy_from_slice(&0x7fc0_u16.to_le_bytes());
        }
        cases.push((
            fixture::replace(
                records,
                record.name().as_str(),
                record.data_type(),
                record.dimensions(),
                &bytes,
            )?,
            OperationFailureClass::NonFinite,
        ));
    }
    Ok(cases)
}

#[test]
fn should_preserve_the_snapshot_when_capture_contradicts_an_independent_cache()
-> Result<(), Box<dyn Error>> {
    // Given: actual caches and matching synthetic captured signals under both stored dtypes.
    // When: each case alters a generation, fingerprint or independent cache identity.
    for dtype in ["fp32", "bf16"] {
        reject_contradictions(dtype)?;
    }
    // Then: the helper checks refusal before any identity or numeric value is adopted.
    Ok(())
}

fn reject_contradictions(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: actual native cache values and checkpoint plus synthetic matching captured signals.
    let mut state =
        crate::runner::when_training_state_is_composed_tests::training_from_configuration(
            &cubecl::Device::Cpu(CpuDevice),
            configuration(dtype)?,
        )?;
    let forward = ordinary_forward(&mut state)?;
    let configuration = state.configuration();
    let bytes = encode_tensorpack(crate::export_activation_cache(
        state.engine(),
        &forward,
        configuration.configuration_sha256(),
    )?)?;
    let cache = fixture::reference("activation_cache", &bytes);
    let dump = crate::dump_state(state.engine())?;
    let (generation, fingerprint) = (
        dump.artifact().parameter_generation_id().as_str(),
        dump.artifact().parameter_fingerprint().as_str(),
    );
    let graph = super::inspect_cache::capture(
        configuration,
        super::apply_inputs::Input {
            bytes: &bytes,
            reference: &cache,
        },
        generation,
        fixture::BATCH,
    )
    .map_err(|error| error.message)?;
    let mut snapshot = OrdinaryEngineSnapshot::capture(
        configuration,
        (
            dump.bytes(),
            dump.artifact().byte_count(),
            dump.artifact().sha256(),
        ),
    )?;
    snapshot.adopt_graph(graph, cache.sha256(), generation, fingerprint)?;
    crate::transfer_observation::take();
    reject_adoption(
        configuration,
        &mut snapshot,
        (generation, fingerprint, cache.sha256()),
    )?;
    let decoded = fixture::decode(
        configuration,
        fixture::records(configuration, generation, cache.sha256(), 15)?,
        generation,
    )
    .map_err(|error| error.message)?;
    snapshot.adopt_backward(decoded.signals, &"b".repeat(64), generation, fingerprint)?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &snapshot,
        None,
    ))?;
    assert!(inspection.metrics().iter().any(|metric| {
        metric
            .field()
            .field_id()
            .ends_with("error_correlation_score")
            && metric.disposition() == DiagnosticEvidenceDisposition::Observed
    }));
    assert_eq!(crate::transfer_observation::take(), Default::default());
    Ok(())
}

fn reject_adoption(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    snapshot: &mut OrdinaryEngineSnapshot,
    (generation, fingerprint, cache): (&str, &str, &str),
) -> Result<(), Box<dyn Error>> {
    let identity = snapshot.snapshot_identity_sha256().to_owned();
    for (wrong_generation, wrong_fingerprint, wrong_cache) in [
        ("2".repeat(64), fingerprint.to_owned(), cache.to_owned()),
        (generation.to_owned(), "2".repeat(64), cache.to_owned()),
        (
            generation.to_owned(),
            fingerprint.to_owned(),
            "a".repeat(64),
        ),
    ] {
        let decoded = fixture::decode(
            configuration,
            fixture::records(configuration, &wrong_generation, &wrong_cache, 15)?,
            &wrong_generation,
        )
        .map_err(|error| error.message)?;
        // When: generation, parameter fingerprint, or independently authenticated cache disagrees.
        assert!(matches!(
            snapshot.adopt_backward(
                decoded.signals,
                &"b".repeat(64),
                &wrong_generation,
                &wrong_fingerprint
            ),
            Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)
        ));
        // Then: no identity or numerical value is adopted on the refusal.
        assert_eq!(snapshot.snapshot_identity_sha256(), identity);
        assert!(
            snapshot
                .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
                .is_none()
        );
    }
    Ok(())
}
