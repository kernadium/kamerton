//! Real backward gradients join checkpoint bytes without runtime work or mutable adoption on refusal.
use super::when_inspection_cache_is_consumed_tests::{configuration, ordinary_forward};
use crate::runner::diagnostic_snapshot::{CubeClDiagnosticCaptureError, OrdinaryEngineSnapshot};
use cubecl::cpu::CpuDevice;
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_diagnostics::{DiagnosticInspectionRequest, ReadOnlyDiagnosticEngineSnapshot};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

#[test]
fn should_adopt_real_gradients_without_runtime_work_and_preserve_the_snapshot_on_refusal()
-> Result<(), Box<dyn Error>> {
    // Given: real backward gradients and exact checkpoint parameters in both stored dtypes.
    // When: each case joins finite gradients and rejects malformed or foreign lineage.
    for dtype in ["fp32", "bf16"] {
        inspect_gradients(dtype)?;
    }
    // Then: the helper retains exact gradients, saved generation and zero inspection transfers.
    Ok(())
}

fn inspect_gradients(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: a real backward result, exact input checkpoint, and its original saved generation.
    let mut state =
        crate::runner::when_training_state_is_composed_tests::training_from_configuration(
            &cubecl::Device::Cpu(CpuDevice),
            configuration(dtype)?,
        )?;
    let forward = ordinary_forward(&mut state)?;
    let shape = TensorShape::new(&[1, 2])?;
    let target = crate::CubeClGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.5, -0.25],
    };
    let backward = crate::backward(&mut state.engine, &forward, &target, "inspect-batch")?;
    let records = gradient_records(&backward)?;
    let bytes = encode_tensorpack(records.clone())?;
    let dump = crate::dump_state(state.engine())?;
    let configuration = state.configuration();
    let mut snapshot = OrdinaryEngineSnapshot::capture(
        configuration,
        (
            dump.bytes(),
            dump.artifact().byte_count(),
            dump.artifact().sha256(),
        ),
    )?;
    let generation = dump.artifact().parameter_generation_id().as_str();
    let fingerprint = dump.artifact().parameter_fingerprint().as_str();
    crate::transfer_observation::take();
    // When: inspection joins real finite gradients and then rejects wrong lineage or malformed payloads.
    snapshot.adopt_gradients(
        configuration,
        (&bytes, bytes.len() as u64, &sha256_hex(&bytes)),
        generation,
        fingerprint,
    )?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &snapshot,
        None,
    ))?;
    assert!(inspection.metrics().iter().any(|metric| {
        metric
            .field()
            .field_id()
            .ends_with("per_weight_block.absolute_mean")
            && metric.raw_numbers().is_some()
    }));
    for (index, entry) in backward.gradient_registry().entries().iter().enumerate() {
        let expected = entry
            .values()
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        assert_eq!(
            snapshot
                .parameter_gradient(index)
                .ok_or("gradient")?
                .values(),
            expected
        );
    }
    reject_copies(
        configuration,
        &mut snapshot,
        records,
        generation,
        fingerprint,
    )?;
    // Then: exact values and saved generation survive, with no tensor upload/readback during inspect.
    assert_eq!(snapshot.parameter_generation_id(), generation);
    assert_eq!(crate::transfer_observation::take(), Default::default());
    Ok(())
}

fn gradient_records(
    backward: &crate::CubeClGraphBackwardResult,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(backward
        .gradient_registry()
        .entries()
        .iter()
        .map(|entry| {
            TensorRecord::new(
                TensorName::parse(entry.canonical_name())?,
                ElementDataType::Binary32,
                entry.shape().dimensions().to_vec(),
                entry
                    .values()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?)
}

fn reject_copies(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    snapshot: &mut OrdinaryEngineSnapshot,
    records: Vec<TensorRecord>,
    generation: &str,
    fingerprint: &str,
) -> Result<(), Box<dyn Error>> {
    let mut absent = records.clone();
    absent.pop();
    let mut nonfinite = records.clone();
    let record = &records[0];
    let mut payload = record.payload().to_vec();
    payload[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    nonfinite[0] = TensorRecord::new(
        TensorName::parse(record.name().as_str())?,
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?;
    let complete = encode_tensorpack(records)?;
    let digest = sha256_hex(&complete);
    let identity = snapshot.snapshot_identity_sha256().to_owned();
    let before = snapshot.parameter_gradient(0).ok_or("gradient")?.clone();
    for (wrong_generation, wrong_fingerprint) in [
        ("0".repeat(64), fingerprint.to_owned()),
        (generation.to_owned(), "0".repeat(64)),
    ] {
        let error = snapshot
            .adopt_gradients(
                configuration,
                (&complete, complete.len() as u64, &digest),
                &wrong_generation,
                &wrong_fingerprint,
            )
            .err()
            .ok_or("accepted foreign gradient")?;
        assert!(matches!(
            error,
            CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch
        ));
    }
    for (copy, nonfinite) in [(absent, false), (nonfinite, true)] {
        let bytes = encode_tensorpack(copy)?;
        let error = snapshot
            .adopt_gradients(
                configuration,
                (&bytes, bytes.len() as u64, &sha256_hex(&bytes)),
                generation,
                fingerprint,
            )
            .err()
            .ok_or("accepted malformed gradients")?;
        let expected = if nonfinite {
            matches!(
                error,
                CubeClDiagnosticCaptureError::EngineState(
                    crate::CubeClEngineStateError::ParameterMaterialization(
                        crate::CubeClParameterInitializationError::NonFiniteValue
                    )
                )
            )
        } else {
            matches!(
                error,
                CubeClDiagnosticCaptureError::EngineState(
                    crate::CubeClEngineStateError::ParameterInventoryMismatch
                )
            )
        };
        assert!(expected);
    }
    assert_eq!(snapshot.snapshot_identity_sha256(), identity);
    assert_eq!(snapshot.parameter_gradient(0), Some(&before));
    Ok(())
}
