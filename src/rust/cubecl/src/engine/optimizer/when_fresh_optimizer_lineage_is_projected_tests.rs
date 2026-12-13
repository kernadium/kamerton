//! Fresh optimizer lineage projection used by ordinary initialization on the CPU route.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_cryptography::sha256_hex;

use super::initialize;
use super::test_support::{
    create_optimizer_state, initialization_configuration, initialization_input,
};
use crate::CubeClOptimizerAllocationPort;
use crate::optimizer::load_test_support::training_configuration;
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, OptimizerStateLoadError, dump_state,
    dump_state_tensorpack,
};

struct VariantCase {
    case_id: &'static str,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
}

const VARIANT_CASES: [VariantCase; 2] = [
    VariantCase {
        case_id: "adamw32",
        width: 2,
        intermediate_width: 3,
        variant: OptimizerVariant::AdamW32,
    },
    VariantCase {
        case_id: "hybrid_blockwise_q8",
        width: 64,
        intermediate_width: 64,
        variant: OptimizerVariant::HybridBlockwiseAdamW8Bit,
    },
];

#[test]
fn should_reproduce_the_pre_ledger_tensorpack_when_the_complete_dump_is_rooted()
-> Result<(), Box<dyn Error>> {
    for case in &VARIANT_CASES {
        // Given: one fresh resident state created for an initialized generation.
        let configuration =
            training_configuration(case.width, case.intermediate_width, case.variant)?;
        let engine = initialize(
            &cubecl::Device::Cpu(CpuDevice),
            &initialization_configuration(&configuration)?,
            &initialization_input(0)?,
        )?;
        let optimizer = configuration
            .optimizer_configuration()
            .ok_or("training configuration lacks its optimizer")?;
        let state = create_optimizer_state(&engine, optimizer)?;
        let port = CubeClOptimizerAllocationPort::new(&engine);

        // When: the state TensorPack is projected before any ledger exists, then the complete
        // dump is rooted at one lineage identity.
        let tensorpack =
            dump_state_tensorpack(&configuration, engine.parameter_registry(), &state, &port)?;
        let root = sha256_hex(case.case_id.as_bytes());
        let ledger = OptimizerNeuronResetGenerationLedger::root(&root)?;
        let dump = dump_state(
            &configuration,
            engine.parameter_registry(),
            &state,
            &ledger,
            &port,
        )?;

        // Then: the complete dump carries exactly those bytes and an empty rooted ledger.
        assert_eq!(
            dump.state_tensorpack_bytes(),
            tensorpack,
            "{}",
            case.case_id
        );
        let expected_ledger = format!(
            "{{\"initialization_event_identity_sha256\":\"{root}\",\
             \"neuron_reset_generation_entries\":[],\
             \"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}}"
        );
        assert_eq!(
            dump.neuron_reset_ledger_bytes(),
            expected_ledger.as_bytes(),
            "{}",
            case.case_id
        );
    }
    Ok(())
}

#[test]
fn should_refuse_a_root_when_the_lineage_identity_is_not_lowercase_sha256() {
    for (case_id, identity) in [
        ("uppercase", "A".repeat(64)),
        ("short", "a".repeat(63)),
        ("empty", String::new()),
    ] {
        // Given: one lineage identity outside the lowercase SHA-256 grammar.
        // When: a fresh ledger is rooted at it.
        let observed = OptimizerNeuronResetGenerationLedger::root(&identity);

        // Then: the root is refused as an invalid ledger.
        assert_eq!(
            observed,
            Err(OptimizerStateLoadError::InvalidLedger),
            "{case_id}"
        );
    }
}
