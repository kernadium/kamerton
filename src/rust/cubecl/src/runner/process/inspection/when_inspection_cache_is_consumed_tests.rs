//! Ordinary inspect's cache decoder preserves real store values and refuses broken evidence.
use super::{apply_inputs::Input, inspect_cache, operation_failure::OperationFailureClass};
use crate::engine::optimizer_reset_test_support::reset_configuration;
use crate::runner::diagnostic_snapshot::OrdinaryEngineSnapshot;
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_contracts::v1::{ArtifactReference, ElementDataType, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_diagnostics::{
    DiagnosticInspectionRequest, DiagnosticLayerSignal, DiagnosticNeuronSignal,
    ReadOnlyDiagnosticEngineSnapshot,
};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

pub(super) fn configuration(dtype: &str) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes =
        String::from_utf8(reset_configuration(2, 2, OptimizerVariant::AdamW32)?.serialize()?)?
            .replace(
                "\"compute_dtype\":\"fp32\"",
                &format!("\"compute_dtype\":\"{dtype}\""),
            )
            .replace(
                "\"storage_dtype\":\"fp32\"",
                &format!("\"storage_dtype\":\"{dtype}\""),
            );
    Ok(AdmittedConfiguration::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )?)
}

fn reference(bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        "activation_cache".into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        "cache.tpk".into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

fn signals(
    configuration: &AdmittedConfiguration,
    records: Vec<TensorRecord>,
    generation: &str,
) -> Result<
    crate::runner::diagnostic_snapshot::OrdinaryGraphSignals,
    super::operation_failure::OperationFailure,
> {
    let bytes =
        encode_tensorpack(records).map_err(super::operation_failure::OperationFailure::io)?;
    let artifact = reference(&bytes);
    inspect_cache::capture(
        configuration,
        Input {
            bytes: &bytes,
            reference: &artifact,
        },
        generation,
        "inspect-batch",
    )
}

#[test]
fn should_observe_original_store_values_without_runtime_work_when_a_cache_is_inspected()
-> Result<(), Box<dyn Error>> {
    // Given: both existing FP32 and BF16 checkpoint/cache cases.
    // When: each case executes the read-only inspection helper over its actual cache.
    for dtype in ["fp32", "bf16"] {
        observe_cache(dtype)?;
    }
    // Then: the helper checks original store bits and absence of runtime transfers.
    Ok(())
}

fn observe_cache(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: a real ordinary forward cache and the complete parameters it consumed.
    let configuration = configuration(dtype)?;
    let mut state =
        crate::runner::when_training_state_is_composed_tests::training_from_configuration(
            &cubecl::Device::Cpu(CpuDevice),
            configuration,
        )?;
    let result = ordinary_forward(&mut state)?;
    let configuration = state.configuration();
    let records = crate::export_activation_cache(
        state.engine(),
        &result,
        configuration.configuration_sha256(),
    )?;
    let dump = crate::dump_state(state.engine())?;
    let bytes = encode_tensorpack(records.clone())?;
    let artifact = reference(&bytes);
    crate::transfer_observation::take();
    // When: host-only inspection adopts the exact retained cache and its saved generation.
    let graph = inspect_cache::capture(
        configuration,
        Input {
            bytes: &bytes,
            reference: &artifact,
        },
        dump.artifact().parameter_generation_id().as_str(),
        "inspect-batch",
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
    snapshot.adopt_graph(
        graph,
        artifact.sha256(),
        dump.artifact().parameter_generation_id().as_str(),
        dump.artifact().parameter_fingerprint().as_str(),
    )?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &snapshot,
        None,
    ))?;
    // Then: graph metrics are observed without runtime transfers; decoded values are store-exact.
    assert_eq!(crate::transfer_observation::take(), Default::default());
    assert!(inspection.metrics().iter().any(|metric| {
        metric
            .field()
            .field_id()
            .ends_with("per_neuron.activation_statistics")
            && metric.raw_numbers().is_some()
    }));
    assert_signal(
        &snapshot,
        &records,
        "blocks.00000000.gated_activation",
        true,
    )?;
    assert_signal(&snapshot, &records, "final_normalized", false)?;
    reject_copies(
        configuration,
        records,
        dump.artifact().parameter_generation_id().as_str(),
    )?;
    Ok(())
}

pub(super) fn ordinary_forward(
    state: &mut crate::runner::CubeClTrainingState,
) -> Result<crate::CubeClGraphForwardResult, Box<dyn Error>> {
    let workload = *state
        .configuration()
        .workload_configuration()
        .ok_or("workload")?;
    let batch = usize::try_from(workload.batch_size())?;
    let shape = TensorShape::new(&[batch as u64, 2])?;
    Ok(crate::forward(
        &mut state.engine,
        workload,
        &shape,
        &vec![0.75; batch * 2],
        "inspect-batch",
    )?)
}

fn assert_signal(
    snapshot: &OrdinaryEngineSnapshot,
    records: &[TensorRecord],
    name: &str,
    neuron: bool,
) -> Result<(), Box<dyn Error>> {
    let record = records
        .iter()
        .find(|record| record.name().as_str() == name)
        .ok_or("record")?;
    let expected = decode_oracle_values(record)?;
    let signal = if neuron {
        snapshot.neuron_signal(0, DiagnosticNeuronSignal::Activation)
    } else {
        snapshot.layer_signal(
            usize::try_from(snapshot_block_count(records))?,
            DiagnosticLayerSignal::Activation,
        )
    }
    .ok_or("signal")?;
    assert_eq!(signal.values().values(), expected);
    Ok(())
}

fn snapshot_block_count(records: &[TensorRecord]) -> u64 {
    records
        .iter()
        .filter(|record| record.name().as_str().ends_with("gated_activation"))
        .count() as u64
}

fn decode_oracle_values(record: &TensorRecord) -> Result<Vec<f64>, Box<dyn Error>> {
    match record.data_type() {
        ElementDataType::Binary32 => {
            let (chunks, remainder) = record.payload().as_chunks::<4>();
            if !remainder.is_empty() {
                return Err("unaligned binary32 oracle payload".into());
            }
            Ok(chunks
                .iter()
                .map(|word| f64::from(f32::from_le_bytes(*word)))
                .collect())
        }
        ElementDataType::BFloat16 => {
            let (chunks, remainder) = record.payload().as_chunks::<2>();
            if !remainder.is_empty() {
                return Err("unaligned bfloat16 oracle payload".into());
            }
            Ok(chunks
                .iter()
                .map(|word| f64::from(f32::from(half::bf16::from_le_bytes(*word))))
                .collect())
        }
        other => Err(format!("unexpected inspection oracle dtype {other:?}").into()),
    }
}

fn reject_copies(
    configuration: &AdmittedConfiguration,
    records: Vec<TensorRecord>,
    generation: &str,
) -> Result<(), Box<dyn Error>> {
    let mutate = |name: &str, payload: &[u8]| -> Result<Vec<TensorRecord>, Box<dyn Error>> {
        let mut copy = records.clone();
        let index = copy
            .iter()
            .position(|record| record.name().as_str() == name)
            .ok_or("record")?;
        let record = &copy[index];
        copy[index] = TensorRecord::new(
            TensorName::parse(name)?,
            record.data_type(),
            record.dimensions().to_vec(),
            payload.to_vec(),
        )?;
        Ok(copy)
    };
    // Given: valid containers with one malformed inventory or metadata leaf, and nonfinite numeric payloads.
    let mut absent = records.clone();
    absent.pop();
    let mut bad_mode = records
        .iter()
        .find(|record| record.name().as_str() == "metadata.numeric_mode")
        .ok_or("mode")?
        .payload()
        .to_vec();
    bad_mode[0] = b'x';
    let name = "blocks.00000000.silu_gate";
    let mut nonfinite = records
        .iter()
        .find(|record| record.name().as_str() == name)
        .ok_or("scratch")?
        .payload()
        .to_vec();
    nonfinite[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let copies = [
        (absent, OperationFailureClass::Io),
        (
            mutate("metadata.numeric_mode", &bad_mode)?,
            OperationFailureClass::Io,
        ),
        (mutate(name, &nonfinite)?, OperationFailureClass::NonFinite),
    ];
    for (copy, expected) in copies {
        // When: the complete cache is checked before any diagnostic projection.
        let error = signals(configuration, copy, generation)
            .err()
            .ok_or("accepted malformed cache")?;
        // Then: malformed and nonfinite classes stay distinct, with no runtime work.
        assert_eq!(error.class, expected);
        assert_eq!(crate::transfer_observation::take(), Default::default());
    }
    Ok(())
}
