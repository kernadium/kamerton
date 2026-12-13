//! Real process inspect consumes synthetic raw-capture schema fixtures, not a new capture producer.
use super::{
    capture_fixture as fixture,
    inspection_cases::{assert_result, inspect, member},
    process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION},
    training_chain::{StatePaths, TrainingChain},
};
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_tensorpack::{TensorRecord, encode_tensorpack};
use std::error::Error;

#[test]
fn should_authenticate_all_capture_joins_when_supplied_evidence_is_inspected()
-> Result<(), Box<dyn Error>> {
    // Given: both stored dtype routes with real lineage and explicitly synthetic capture fixtures.
    // When: each existing process case joins the supplied capture and optional gradients.
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        exercise(execution)?;
    }
    // Then: the helper checks all producer joins, finite domain and contradiction refusals.
    Ok(())
}

fn exercise(execution: &str) -> Result<(), Box<dyn Error>> {
    // Given: real initialized parameters and an actual backward process's authenticated lineage.
    // Raw capture values are explicitly synthetic: no ordinary capture producer is being claimed.
    let chain = TrainingChain::initialized_in(super::TRAINING_OPTIMIZER, execution)?;
    let state = StatePaths::initial();
    let backward = chain.backward(1, &state.parameters, None)?;
    assert_eq!(backward.status.code(), Some(0));
    let records = fixture::pack(&chain)?;
    fixture::publish(&chain, records.clone(), None)?;
    let mut inputs = vec![
        ("parameters", state.parameters.clone()),
        ("diagnostic_capture", "capture.tpk".into()),
        ("diagnostic_capture_report", "capture-report.json".into()),
    ];
    // When: inspect consumes capture alone and then the same invocation's optional parameter gradients.
    let result = assert_result(&chain, 1, inspect(&chain, 1, &chain.training, &inputs)?, 0)?
        .ok_or("result")?;
    assert_gradient_without_activation(&result)?;
    inputs.extend([
        (
            "gradient_snapshot",
            "outputs/backward-1-gradient_snapshot.bin".into(),
        ),
        ("gradient_snapshot_report", "capture-report.json".into()),
    ]);
    assert_result(&chain, 2, inspect(&chain, 2, &chain.training, &inputs)?, 0)?;
    inputs.truncate(3);
    // Then: full inventory/selection, finite domain and independent cache assertion contradictions
    // produce typed failure reports, with no diagnostic artifact published.
    let mut omitted = records.clone();
    omitted.retain(|record| record.name().as_str() != "output_gradient");
    let mut extra = records.clone();
    extra.push(fixture::record_bytes(
        "foreign",
        ElementDataType::Unsigned8,
        &[1],
        &[0],
    )?);
    for (label, copy, code) in [(3, omitted, 4), (4, nonfinite(&records)?, 3), (5, extra, 4)] {
        fixture::publish(&chain, copy, None)?;
        assert_result(
            &chain,
            label,
            inspect(&chain, label, &chain.training, &inputs)?,
            code,
        )?;
    }
    let report = fixture::cache_producer(fixture::bound_report(
        &chain,
        &encode_tensorpack(records.clone())?,
    )?)?;
    fixture::publish(&chain, records, Some(report))?;
    assert_result(&chain, 6, inspect(&chain, 6, &chain.training, &inputs)?, 2)?;
    Ok(())
}

fn assert_gradient_without_activation(result: &ProtocolJsonValue) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Array(metrics) = member(result, "metrics")? else {
        return Err("metrics".into());
    };
    let mut gradient = false;
    let mut absent_activation = false;
    for metric in &metrics {
        let field = member(metric, "field_id")?;
        let disposition = member(metric, "disposition")?;
        if field
            == ProtocolJsonValue::String("diagnostics.raw.v1.per_neuron.gradient_statistics".into())
        {
            gradient |= disposition == ProtocolJsonValue::String("Observed".into());
        }
        if field
            == ProtocolJsonValue::String(
                "diagnostics.raw.v1.per_neuron.activation_statistics".into(),
            )
        {
            absent_activation |= disposition == ProtocolJsonValue::String("NoEvidence".into());
        }
    }
    assert!(gradient && absent_activation);
    Ok(())
}

fn nonfinite(records: &[TensorRecord]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let mut copy = records.to_vec();
    let index = copy
        .iter()
        .position(|record| record.name().as_str() == "per_sample_loss")
        .ok_or("loss")?;
    copy[index] = fixture::record_bytes(
        "per_sample_loss",
        ElementDataType::Binary32,
        &[1],
        &f32::NAN.to_le_bytes(),
    )?;
    Ok(copy)
}
