//! Host-side CubeCL initialization preparation for graph-only, AdamW32, and blockwise-q8 configs.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationError, ConfigurationRecord, InitializationRecord,
    OptimizerConfiguration, OptimizerVariant, decode_optimizer_state_artifact,
    serialize_configuration,
};
use kamerton_contracts::v1::decode_neuron_reset_generation_ledger;
use kamerton_cryptography::sha256_hex;

use super::initialization::{
    InitializationFailure, InitializationFailureClass, failure, output_reference, prepare,
};
use super::request_test_support::{STATE, TENSORPACK, envelope_request, hip_configuration};

const INIT_CONTRACT: (&str, &str) = ("kamerton:initialization:1.0", "application/json");

fn optimizer_init_config(
    variant: OptimizerVariant,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = hip_configuration(false, false)?;
    let opt = OptimizerConfiguration::new(variant, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let bytes = serialize_configuration(&ConfigurationRecord::new(
        *base.model_configuration(),
        Some(opt),
        base.execution_configuration().clone(),
        None,
    ))?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn training_outputs() -> Vec<(&'static str, (&'static str, &'static str))> {
    vec![
        ("initial_parameters", TENSORPACK),
        ("initialization_record", INIT_CONTRACT),
        ("initial_optimizer_state", STATE),
        ("initial_optimizer_state_tensorpack", TENSORPACK),
        ("initial_neuron_reset_ledger", STATE),
    ]
}

#[test]
fn should_prepare_graph_only_and_training_initialization_products_on_cpu()
-> Result<(), Box<dyn Error>> {
    // Given: graph-only, AdamW32, and HybridBlockwiseAdamW8Bit init requests plus seed input.
    let device = cubecl::Device::Cpu(CpuDevice);
    let init_in = crate::engine::test_support::initialization_input(0x2026)?;
    let graph_cfg = hip_configuration(false, false)?;
    let graph_req = envelope_request(
        "init",
        &graph_cfg,
        vec![],
        &[
            ("initial_parameters", TENSORPACK),
            ("initialization_record", INIT_CONTRACT),
        ],
    )?;
    let adamw_cfg = optimizer_init_config(OptimizerVariant::AdamW32)?;
    let q8_cfg = optimizer_init_config(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let outs = training_outputs();
    let adamw_req = envelope_request("init", &adamw_cfg, vec![], &outs)?;
    let q8_req = envelope_request("init", &q8_cfg, vec![], &outs)?;
    // When: prepare each initialization product directly on the CubeCL CPU device.
    let graph_prod = prepare(&device, &graph_req, &init_in)?;
    let adamw_prod = prepare(&device, &adamw_req, &init_in)?;
    let q8_prod = prepare(&device, &q8_req, &init_in)?;
    // Then: graph-only omits training state while both optimizers root their ledgers at the record.
    assert!(graph_prod.training.is_none());
    let graph_rec = InitializationRecord::admit(
        &graph_prod.initialization_record,
        graph_prod.initialization_record.len() as u64,
        &sha256_hex(&graph_prod.initialization_record),
        graph_cfg.model_configuration(),
    )?;
    assert_eq!(
        graph_rec.parameter_tensorpack().sha256(),
        sha256_hex(&graph_prod.initial_parameters)
    );
    for (prod, cfg) in [(&adamw_prod, &adamw_cfg), (&q8_prod, &q8_cfg)] {
        let train = prod.training.as_ref().ok_or("training product absent")?;
        let ledger = decode_neuron_reset_generation_ledger(&train.initial_neuron_reset_ledger)?;
        assert!(ledger.entries().is_empty());
        assert_eq!(
            ledger.initialization_event_identity_sha256(),
            sha256_hex(&prod.initialization_record)
        );
        let desc = decode_optimizer_state_artifact(
            &train.initial_optimizer_state,
            train.initial_optimizer_state.len() as u64,
            &sha256_hex(&train.initial_optimizer_state),
        )?;
        assert_eq!(desc.configuration_sha256(), cfg.configuration_sha256());
        assert_eq!(
            desc.state_tensorpack().sha256(),
            sha256_hex(&train.initial_optimizer_state_tensorpack)
        );
    }
    Ok(())
}

#[test]
fn should_refuse_invalid_init_authority_missing_outputs_and_preserve_failure_classes()
-> Result<(), Box<dyn Error>> {
    // Given: init requests with non-null workload, omitted parameter output, and omitted state output.
    let device = cubecl::Device::Cpu(CpuDevice);
    let init_in = crate::engine::test_support::initialization_input(0x2027)?;
    let with_workload = hip_configuration(false, true)?;
    let wl_req = envelope_request(
        "init",
        &with_workload,
        vec![],
        &[("initial_parameters", TENSORPACK)],
    )?;
    let graph_cfg = hip_configuration(false, false)?;
    let no_param_req = envelope_request("init", &graph_cfg, vec![], &[])?;
    let opt_cfg = optimizer_init_config(OptimizerVariant::AdamW32)?;
    let no_state_req = envelope_request(
        "init",
        &opt_cfg,
        vec![],
        &[("initial_parameters", TENSORPACK)],
    )?;
    // When: prepare each invalid request and inspect explicit failure constructors.
    let err_wl = prepare(&device, &wl_req, &init_in)
        .err()
        .ok_or("expected wl err")?;
    let err_no_param = prepare(&device, &no_param_req, &init_in)
        .err()
        .ok_or("expected no-param err")?;
    let err_no_state = prepare(&device, &no_state_req, &init_in)
        .err()
        .ok_or("expected no-state err")?;
    let err_input = InitializationFailure::input(&ConfigurationError::Semantic("bad seed"));
    let err_ref = output_reference(&[], "initial_parameters", b"x")
        .err()
        .ok_or("expected ref err")?;
    let err_nf = failure(InitializationFailureClass::NonFinite, "nonfinite init");
    let err_unimpl = failure(InitializationFailureClass::NotImplemented, "unserved");
    // Then: workload/output violations classify as Authority and helper classes/messages stay exact.
    assert_eq!(err_wl.class(), InitializationFailureClass::Authority);
    assert!(err_wl.to_string().contains("workload"));
    assert_eq!(err_no_param.class(), InitializationFailureClass::Authority);
    assert_eq!(err_no_state.class(), InitializationFailureClass::Authority);
    assert_eq!(err_ref.class(), InitializationFailureClass::Authority);
    assert_eq!(err_input.class(), InitializationFailureClass::Input);
    assert!(err_input.message().contains("bad seed"));
    assert_eq!(err_nf.class(), InitializationFailureClass::NonFinite);
    assert_eq!(
        err_unimpl.class(),
        InitializationFailureClass::NotImplemented
    );
    Ok(())
}
