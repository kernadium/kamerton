//! Black-box HIP forward and backward over the mandatory retained bf16 cells.

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;

use super::graph_fixture::{
    GOLDEN_BF16_GRAPH_CASES, GraphFixture, records, single_tensor_record as single,
};

#[test]
fn should_publish_native_bfloat16_prediction_and_fp32_loss_when_golden_bf16_forward_executes()
-> Result<(), Box<dyn Error>> {
    for case in &GOLDEN_BF16_GRAPH_CASES {
        // Given: the exact authenticated sources, twice, under the SAME HIP BF16 identity.
        let first = GraphFixture::forward(case, true)?;
        let second = GraphFixture::forward(case, true)?;

        // When: the executable runs both identical requests.
        let process = first.run("forward")?;
        let repeat = second.run("forward")?;

        // Then: physical publication and SAME-route repeatability are exact, not CPU-peer gates.
        assert_eq!(process.status.code(), Some(0), "{}", case.case_id);
        assert_eq!(repeat.status.code(), Some(0), "{}", case.case_id);
        let output = first.output("output")?;
        single(&output, "output", &[4, 64], ElementDataType::BFloat16)?;
        let loss = first.output("loss")?;
        single(&loss, "loss", &[], ElementDataType::Binary32)?;
        assert_eq!(output, second.output("output")?);
        assert_eq!(loss, second.output("loss")?);
        assert_eq!(first.directory.report()?, second.directory.report()?);
    }
    Ok(())
}

#[test]
fn should_publish_native_bfloat16_input_gradient_and_fp32_gradients_when_golden_bf16_backward_executes()
-> Result<(), Box<dyn Error>> {
    for case in &GOLDEN_BF16_GRAPH_CASES {
        // Given: exact source-owned shape/name contracts, twice, under the SAME HIP BF16 identity.
        let first = GraphFixture::backward(case)?;
        let second = GraphFixture::backward(case)?;
        let input = records(first.input("input")?)?;
        let parameters = records(first.input("parameters")?)?;

        // When: the executable runs both identical backward requests.
        let process = first.run("backward")?;
        let repeat = second.run("backward")?;

        // Then: all physical roles and SAME-route repeats remain exact, not CPU-peer judgments.
        assert_eq!(process.status.code(), Some(0), "{}", case.case_id);
        assert_eq!(repeat.status.code(), Some(0), "{}", case.case_id);
        let backward_output = first.output("backward_output")?;
        let backward = records(&backward_output)?;
        assert_eq!(backward.len(), 2);
        assert_eq!(backward[0].name().as_str(), "input_gradient");
        assert_eq!(backward[0].data_type(), ElementDataType::BFloat16);
        assert_eq!(backward[0].dimensions(), input[0].dimensions());
        assert_eq!(backward[1].name().as_str(), "loss");
        assert!(backward[1].dimensions().is_empty());
        assert_eq!(backward[1].data_type(), ElementDataType::Binary32);
        let gradient_snapshot = first.output("gradient_snapshot")?;
        let gradients = records(&gradient_snapshot)?;
        assert_eq!(gradients.len(), parameters.len());
        for parameter in &parameters {
            let name = parameter.name().as_str();
            let record = gradients
                .iter()
                .find(|record| record.name().as_str() == name)
                .ok_or("source-owned gradient is not published")?;
            assert_eq!(record.data_type(), ElementDataType::Binary32);
            assert_eq!(record.dimensions(), parameter.dimensions(), "{name}");
        }
        assert_eq!(backward_output, second.output("backward_output")?);
        assert_eq!(gradient_snapshot, second.output("gradient_snapshot")?);
        let report = first.directory.report()?;
        assert_eq!(report, second.directory.report()?);
        assert!(report.contains("\"configuration_id\":\"rust_cubecl_cubecl_hip_bf16\""));
        assert!(report.contains("\"type\":\"gradient_snapshot_v1\""));
    }
    Ok(())
}
