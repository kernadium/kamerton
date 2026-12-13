//! Host-side CubeCL graph TensorPack decoding, dtype encoding, and reverse publication contracts.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, WorkloadConfiguration,
    serialize_configuration,
};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, EngineRequestValues, OutputDeclaration,
    ProtocolJsonValue, TensorShape,
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{AuthenticatedInputs, authenticate_memory_inputs};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use super::graph_tensors::{
    BackwardProduct, activation_record, binary32_record, loss_record, pack, reverse_outcome,
    reverse_outputs, sources, stores_bfloat16, target_tensor,
};
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{EXECUTION, TENSORPACK};

fn graph_config(
    loss: Option<LossIdentity>,
    with_workload: bool,
    bf16: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = crate::engine::test_support::configuration(2, 2, 2, 1, 2, true)?;
    let workload = with_workload
        .then(|| WorkloadConfiguration::new(1, loss))
        .transpose()?;
    let bytes = serialize_configuration(&ConfigurationRecord::new(
        *base.model_configuration(),
        None,
        base.execution_configuration().clone(),
        workload,
    ))?;
    let bytes = if bf16 {
        String::from_utf8(bytes)?
            .replacen(
                "\"compute_dtype\":\"fp32\"",
                "\"compute_dtype\":\"bf16\"",
                1,
            )
            .replacen(
                "\"storage_dtype\":\"fp32\"",
                "\"storage_dtype\":\"bf16\"",
                1,
            )
            .into_bytes()
    } else {
        bytes
    };
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn f32_record(name: &str, dims: &[u64], values: &[f32]) -> Result<TensorRecord, Box<dyn Error>> {
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        dims.to_vec(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )?)
}

fn pack_f32(name: &str, dims: &[u64], values: &[f32]) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(encode_tensorpack(vec![f32_record(name, dims, values)?])?)
}

fn pack_u32(name: &str, dims: &[u64], values: &[u32]) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dtype = ElementDataType::Unsigned32;
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        dtype,
        dims.to_vec(),
        bytes,
    )?])?)
}

fn decode_pack(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let n = bytes.len();
    let budget = TensorPackResourceBudget::new(n as u64, n as u32, n as u64);
    Ok(decode_tensorpack(bytes, &sha256_hex(bytes), budget)?)
}

fn build_graph_request(
    cfg: &AdmittedConfiguration,
    entries: &[(&str, &[u8])],
    outputs: &[&str],
) -> Result<EngineRequest, Box<dyn Error>> {
    let exec = super::request_schema::parse_execution(super::json_parser::parse_json(
        EXECUTION.as_bytes(),
    )?)?;
    let (c, m) = TENSORPACK;
    let inputs: Vec<_> = entries
        .iter()
        .map(|(r, b)| {
            ArtifactReference::new(
                (*r).into(),
                c.into(),
                m.into(),
                format!("{r}.tpk").into(),
                b.len().to_string().into(),
                sha256_hex(b).into(),
            )
        })
        .collect();
    let expected_outputs: Vec<_> = outputs
        .iter()
        .map(|r| {
            OutputDeclaration::new(
                (*r).into(),
                c.into(),
                m.into(),
                format!("out/{r}.tpk").into(),
            )
        })
        .collect();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "graph-tensors-1".into(),
        verb: "backward".into(),
        output_directory: "out".into(),
        requested_execution: exec,
        allow_substitution: false,
        configuration: super::json_parser::parse_json(&cfg.serialize()?)?,
        inputs: inputs.into(),
        expected_outputs: expected_outputs.into(),
    }))
}

fn auth_request(
    cfg: &AdmittedConfiguration,
    entries: &[(&str, &[u8])],
    capture: &[&str],
) -> Result<(EngineRequest, AuthenticatedInputs), Box<dyn Error>> {
    let req = build_graph_request(cfg, entries, &[])?;
    let auth = authenticate_memory_inputs(&req, entries, capture).map_err(|e| format!("{e:?}"))?;
    Ok((req, auth))
}

#[test]
fn should_decode_mse_and_cross_entropy_graph_sources_with_exact_views() -> Result<(), Box<dyn Error>>
{
    // Given: authenticated parameter, input, MSE target, and cross-entropy class target TensorPacks.
    let mse_cfg = graph_config(Some(LossIdentity::MeanSquaredError), true, false)?;
    let sce_cfg = graph_config(Some(LossIdentity::SoftmaxCrossEntropy), true, true)?;
    let params = pack_f32("input_projection.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0])?;
    let input = pack_f32("input", &[1, 2], &[0.25, -0.5])?;
    let mse_t = pack_f32("target", &[1, 2], &[0.5, 0.75])?;
    let sce_t = pack_u32("target", &[1], &[1])?;
    let roles = &["parameters", "input", "target"];
    let (mse_req, mse_auth) = auth_request(
        &mse_cfg,
        &[
            ("parameters", &params),
            ("input", &input),
            ("target", &mse_t),
        ],
        roles,
    )?;
    let (sce_req, sce_auth) = auth_request(
        &sce_cfg,
        &[
            ("parameters", &params),
            ("input", &input),
            ("target", &sce_t),
        ],
        roles,
    )?;
    // When: decode complete graph sources with MSE target, cross-entropy target, and without target.
    let decoded_mse = sources(&mse_req, &mse_auth, &mse_cfg, true).map_err(|e| e.message)?;
    let decoded_no_target = sources(&mse_req, &mse_auth, &mse_cfg, false).map_err(|e| e.message)?;
    let decoded_sce = sources(&sce_req, &sce_auth, &sce_cfg, true).map_err(|e| e.message)?;
    // Then: tensor values, shapes, digests, and target views match exact source payloads.
    assert_eq!(decoded_mse.input.values, [0.25, -0.5]);
    assert_eq!(decoded_mse.batch_identity, sha256_hex(&input));
    assert_eq!(decoded_mse.parameters.byte_count, params.len() as u64);
    assert!(decoded_no_target.target.is_none());
    assert!(!stores_bfloat16(&mse_cfg) && stores_bfloat16(&sce_cfg));
    let mse_view = decoded_mse.target.as_ref().ok_or("mse absent")?.view();
    assert!(
        matches!(mse_view, crate::CubeClGraphTarget::MeanSquaredError { values, .. } if values == [0.5, 0.75])
    );
    let sce_view = decoded_sce.target.as_ref().ok_or("sce absent")?.view();
    assert!(
        matches!(sce_view, crate::CubeClGraphTarget::SoftmaxCrossEntropy { class_index, .. } if class_index == [1])
    );
    Ok(())
}

#[test]
fn should_refuse_missing_workload_wrong_tensor_shape_dtype_or_empty_tensorpack()
-> Result<(), Box<dyn Error>> {
    // Given: configurations without workload/loss and malformed single/multi/empty input TensorPacks.
    let no_workload = graph_config(None, false, false)?;
    let no_loss = graph_config(None, true, false)?;
    let mse_cfg = graph_config(Some(LossIdentity::MeanSquaredError), true, false)?;
    let params = pack_f32("input_projection.weight", &[2, 2], &[1.0; 4])?;
    let good_input = pack_f32("input", &[1, 2], &[0.5, -0.5])?;
    let bad_packs = [
        pack_f32("wrong", &[1, 2], &[0.5, -0.5])?,
        pack_f32("input", &[1, 3], &[0.5, -0.5, 1.0])?,
        pack_u32("input", &[1, 2], &[1, 2])?,
        encode_tensorpack(Vec::new())?,
        encode_tensorpack(vec![
            f32_record("a", &[1, 2], &[0.0, 0.0])?,
            f32_record("b", &[1, 2], &[0.0, 0.0])?,
        ])?,
    ];
    let base = [("parameters", &params[..]), ("input", &good_input)];
    let pair = &["parameters", "input"];
    let (nw_req, nw_auth) = auth_request(&no_workload, &base, pair)?;
    let (nl_req, nl_auth) = auth_request(&no_loss, &base, pair)?;
    let (_, empty_auth) = auth_request(&no_workload, &base, &[])?;
    // When: decode against null workload, null loss target, unauthenticated bytes, and bad packs.
    let err_nw = sources(&nw_req, &nw_auth, &no_workload, false).err();
    let err_nl = target_tensor(&nl_req, &nl_auth, &no_loss, "target").err();
    let err_unauth = sources(&nw_req, &empty_auth, &mse_cfg, false).err();
    let mut bad_classes = Vec::new();
    for bad in &bad_packs {
        let (req, auth) = auth_request(&mse_cfg, &[("parameters", &params), ("input", bad)], pair)?;
        bad_classes.push(sources(&req, &auth, &mse_cfg, false).err().map(|e| e.class));
    }
    // Then: workload/loss/tensor mismatches classify as Usage and absent auth classifies as Io.
    assert_eq!(err_nw.map(|e| e.class), Some(OperationFailureClass::Usage));
    assert_eq!(err_nl.map(|e| e.class), Some(OperationFailureClass::Usage));
    assert_eq!(err_unauth.map(|e| e.class), Some(OperationFailureClass::Io));
    assert_eq!(bad_classes, [Some(OperationFailureClass::Usage); 5]);
    Ok(())
}

#[test]
fn should_encode_exact_bfloat16_and_fp32_reverse_outputs_and_refuse_inexact_bf16()
-> Result<(), Box<dyn Error>> {
    // Given: one CPU CubeCL backward result plus exact and inexact bf16 activation payloads.
    let init_cfg = graph_config(None, false, true)?;
    let cfg = graph_config(Some(LossIdentity::MeanSquaredError), true, true)?;
    let workload = *cfg.workload_configuration().ok_or("workload absent")?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let init_in = crate::engine::test_support::initialization_input(0x123)?;
    let mut engine = crate::initialize(&device, &init_cfg, &init_in)?;
    let shape = TensorShape::new(&[1, 2])?;
    let forward = crate::forward(&mut engine, workload, &shape, &[0.25, -0.5], "rev-batch")?;
    let target = crate::CubeClGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.5, 0.25],
    };
    let backward = crate::backward(&mut engine, &forward, &target, "rev-batch")?;
    let product = BackwardProduct::from_result(&engine, &backward).map_err(|e| e.message)?;
    let req = build_graph_request(&cfg, &[], &["backward_output", "gradient_snapshot"])?;
    // When: pack exact fp32/bf16 records, refuse an inexact bf16 bit pattern, and assemble outcome.
    let fp32_rec =
        activation_record("output", &shape, &[0.25, -0.5], false).map_err(|e| e.message)?;
    let bf16_inexact = activation_record("output", &shape, &[0.1_f32, 0.25], true);
    let loss_rec = loss_record(product.loss).map_err(|e| e.message)?;
    let rev = reverse_outputs(
        &req,
        &cfg,
        (&product.input_gradient, product.loss),
        product.gradients,
    )
    .map_err(|e| e.message)?;
    let back = decode_pack(&rev.backward_output)?;
    let loss_tpk = pack(vec![
        binary32_record("loss", &TensorShape::new(&[])?, &[product.loss]).map_err(|e| e.message)?,
    ])
    .map_err(|e| e.message)?;
    let loss_recs = decode_pack(&loss_tpk)?;
    let (members, prov) = reverse_outcome(rev, ProtocolJsonValue::Null).map_err(|e| e.message)?;
    // Then: exact records round-trip cleanly, inexact bf16 fails closed, and outcome holds both roles.
    assert_eq!(fp32_rec.data_type(), ElementDataType::Binary32);
    let empty_dims: &[u64] = &[];
    assert_eq!(loss_rec.dimensions(), empty_dims);
    assert_eq!((loss_recs.len(), loss_recs[0].name().as_str()), (1, "loss"));
    assert_eq!(
        bf16_inexact.err().map(|e| e.class),
        Some(OperationFailureClass::Failed)
    );
    assert_eq!(
        (back.len(), back[0].data_type()),
        (2, ElementDataType::BFloat16)
    );
    assert_eq!(
        (members[0].name(), members[1].name()),
        ("backward_output", "gradient_snapshot")
    );
    assert!(prov.object_member("snapshots").is_some());
    assert_eq!(
        product.generation,
        engine.parameter_generation_id().as_str()
    );
    Ok(())
}
