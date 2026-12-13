//! Resident optimizer-reset numeric, ownership, continuity, and physical-route tests.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{OptimizerVariant, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;

use super::optimizer_reset_assertions::assert_reset_transition;
use super::optimizer_reset_test_support::{
    ACTION_SHA256, DeterministicMaterialProvider, INITIALIZATION_SHA256, POLICY_SHA256,
    ProviderFault, nonfresh_fixture, reset_configuration, reset_request,
};
use super::{dump_state as dump_engine_state, initialize};
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, OptimizerResetCoordinate, OptimizerResetError,
    dump_state as dump_optimizer_state, load_state as load_optimizer_state,
};
use crate::{CubeClOptimizerAllocationPort, CubeClOptimizerState, reset_state};

#[derive(Debug, Eq, PartialEq)]
struct ResetEvidence {
    parameter_fingerprint: String,
    state_sha256: String,
    ledger_sha256: String,
    event_sha256: String,
}

#[test]
fn should_match_independent_transition_when_cpu_resets_both_variants() -> Result<(), Box<dyn Error>>
{
    // Given: nonfresh AdamW32 and hybrid-q8 states on the deterministic CPU route.

    // When: both complete reset transactions execute with independent deterministic material.
    let adam = exercise_reset(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
        &[OptimizerResetCoordinate::new(0, 1)],
        adam_ledger(),
    )?;
    let q8 = exercise_reset(
        &cubecl::Device::Cpu(CpuDevice),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &[
            OptimizerResetCoordinate::new(0, 0),
            OptimizerResetCoordinate::new(0, 1),
        ],
        q8_ledger(),
    )?;

    // Then: both transitions match independently decoded host state and retained exact bytes.
    assert_adam_evidence(&adam);
    assert_q8_evidence(&q8);
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_match_retained_known_answers_when_hip_resets_both_variants() -> Result<(), Box<dyn Error>>
{
    use cubecl::hip::AmdDevice;

    // Given: the same inputs on the physical CubeCL HIP route.

    // When: both complete reset transactions execute on the selected AMD device.
    let adam = exercise_reset(
        &cubecl::Device::Hip(AmdDevice::default()),
        2,
        3,
        OptimizerVariant::AdamW32,
        &[OptimizerResetCoordinate::new(0, 1)],
        adam_ledger(),
    )?;
    let q8 = exercise_reset(
        &cubecl::Device::Hip(AmdDevice::default()),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &[
            OptimizerResetCoordinate::new(0, 0),
            OptimizerResetCoordinate::new(0, 1),
        ],
        q8_ledger(),
    )?;

    // Then: physical resident execution produces the retained known answers.
    assert_adam_evidence(&adam);
    assert_q8_evidence(&q8);
    Ok(())
}

#[test]
fn should_preserve_sources_when_material_digest_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: valid resident owners and a provider whose first slice digest is forged.
    let fixture = ResetFixture::new(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(fixture.configuration.model_configuration()),
        ProviderFault::WrongDigest,
    );
    let before = fixture.source_snapshot()?;

    // When: provider authentication refuses before resident candidate allocation.
    let observed = fixture.reset(&coordinates, &provider);

    // Then: no candidate is exposed and both borrowed source owners stay byte-identical.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidMaterial("tensor binding"))
    );
    assert_eq!(provider.calls(), 1);
    assert_eq!(fixture.source_snapshot()?, before);
    Ok(())
}

#[test]
fn should_refuse_stale_generation_before_materialization() -> Result<(), Box<dyn Error>> {
    // Given: valid resident owners but a request naming a different parameter generation.
    let fixture = ResetFixture::new(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(fixture.configuration.model_configuration()),
        ProviderFault::None,
    );
    let before = fixture.source_snapshot()?;
    let stale = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
    let ledger_sha256 = sha256_hex(&fixture.ledger_payload);
    let request = reset_request(
        &fixture.configuration,
        (
            &fixture.initialization_record,
            fixture.ledger.initialization_event_identity_sha256(),
        ),
        stale,
        &coordinates,
        &fixture.ledger_payload,
        &ledger_sha256,
    )?;

    // When: reset authority authentication reaches the current-generation join.
    let observed = reset_state(
        &fixture.engine,
        &fixture.configuration,
        (&fixture.state, &fixture.ledger),
        request,
        &provider,
        &crate::engine::test_support::next_generation("reset-next")?,
    );

    // Then: the request refuses before materialization and neither source changes.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidAuthority(
            "current parameter generation"
        ))
    );
    assert_eq!(provider.calls(), 0);
    assert_eq!(fixture.source_snapshot()?, before);
    Ok(())
}

fn exercise_reset(
    device: &cubecl::Device,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
    coordinates: &[OptimizerResetCoordinate],
    expected_ledger: &[u8],
) -> Result<ResetEvidence, Box<dyn Error>> {
    let fixture = ResetFixture::new(device, width, intermediate_width, variant)?;
    let before = fixture.source_snapshot()?;
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(fixture.configuration.model_configuration()),
        ProviderFault::None,
    );
    let candidate = fixture.reset(coordinates, &provider)?;
    assert_eq!(provider.calls(), 1);
    assert_reset_transition(&fixture.engine, &fixture.state, &candidate)?;
    assert_eq!(fixture.source_snapshot()?, before);
    assert_ne!(
        candidate.parameter_registry().generation_id(),
        fixture.engine.parameter_generation_id()
    );
    assert_publication(&candidate, variant, coordinates, expected_ledger, &fixture)?;
    let port = CubeClOptimizerAllocationPort::new(&fixture.engine);
    let state_dump = dump_optimizer_state(
        &fixture.configuration,
        candidate.parameter_registry(),
        candidate.optimizer_state(),
        candidate.publication().neuron_reset_ledger(),
        &port,
    )?;
    assert_eq!(
        candidate.parameter_registry().generation_id(),
        &fixture.next_generation
    );
    Ok(ResetEvidence {
        parameter_fingerprint: candidate
            .parameter_registry()
            .parameter_fingerprint()
            .ok_or("reset fingerprint absent")?
            .as_str()
            .to_owned(),
        state_sha256: sha256_hex(state_dump.state_tensorpack_bytes()),
        ledger_sha256: candidate
            .publication()
            .generation_ledger_sha256()
            .to_owned(),
        event_sha256: candidate.publication().event_sha256().to_owned(),
    })
}

fn assert_publication(
    candidate: &crate::CubeClOptimizerResetCandidate,
    variant: OptimizerVariant,
    coordinates: &[OptimizerResetCoordinate],
    expected_ledger: &[u8],
    fixture: &ResetFixture,
) -> Result<(), Box<dyn Error>> {
    let publication = candidate.publication();
    let event = publication.event();
    let expected_ledger = String::from_utf8(expected_ledger.to_vec())?
        .replace(
            INITIALIZATION_SHA256,
            &fixture.initialization_record.sha256()?,
        )
        .into_bytes();
    assert_eq!(publication.generation_ledger_payload(), expected_ledger);
    assert_eq!(
        publication.generation_ledger_sha256(),
        sha256_hex(&expected_ledger)
    );
    assert_eq!(
        publication.event_sha256(),
        sha256_hex(publication.event_payload())
    );
    // Decode the current event grammar using the declared PRNG identity.
    // The complete serialized event is also bound by the retained event SHA-256 KAT.
    assert_eq!(
        &crate::optimizer::decode_reset_event(publication.event_payload())?,
        event
    );
    assert_ne!(publication.event_payload().last(), Some(&b'\n'));
    assert_eq!(event.action_identity_sha256(), ACTION_SHA256);
    assert_eq!(
        event.initialization_event_identity_sha256(),
        fixture.initialization_record.sha256()?
    );
    assert_eq!(event.policy_identity_sha256(), Some(POLICY_SHA256));
    assert_eq!(event.parameter_seed(), "0x0000000000000000");
    assert_eq!(event.optimizer_variant(), variant);
    assert_eq!(
        event.pre_parameter_generation_id(),
        fixture.source_generation
    );
    assert_eq!(
        event.post_parameter_generation_id(),
        candidate.parameter_registry().generation_id().as_str()
    );
    assert_eq!(
        event.pre_generation_ledger_sha256(),
        sha256_hex(&fixture.ledger_payload)
    );
    assert_eq!(
        event.post_generation_ledger_sha256(),
        sha256_hex(&expected_ledger)
    );
    assert_eq!(event.selected_slices().len(), coordinates.len());
    for (slice, coordinate) in event.selected_slices().iter().zip(coordinates) {
        assert_eq!(slice.selection().coordinate(), *coordinate);
    }
    Ok(())
}

struct ResetFixture {
    configuration: kamerton_configuration::AdmittedConfiguration,
    initialization_record: kamerton_configuration::InitializationRecord,
    engine: super::InitializedCubeClEngine,
    state: CubeClOptimizerState,
    ledger: OptimizerNeuronResetGenerationLedger,
    ledger_payload: Vec<u8>,
    source_generation: String,
    next_generation: crate::CubeClParameterGenerationId,
}

impl ResetFixture {
    fn new(
        device: &cubecl::Device,
        width: i32,
        intermediate_width: i32,
        variant: OptimizerVariant,
    ) -> Result<Self, Box<dyn Error>> {
        let configuration = reset_configuration(width, intermediate_width, variant)?;
        let engine = initialize(
            device,
            &crate::engine::test_support::initialization_configuration(&configuration)?,
            &crate::engine::test_support::initialization_input(0)?,
        )?;
        let source_generation = engine.parameter_generation_id().as_str().to_owned();
        let initialization_record =
            super::test_support::initialization_record(&configuration, &source_generation)?;
        let fixture = nonfresh_fixture(&configuration, &source_generation)?;
        let ledger_payload = fixture.ledger_bytes.clone();
        let port = CubeClOptimizerAllocationPort::new(&engine);
        let loaded = load_optimizer_state(
            &configuration,
            engine.parameter_registry(),
            fixture.artifacts()?,
            &port,
        )?;
        let (state, ledger) = loaded.into_parts();
        Ok(Self {
            configuration,
            initialization_record,
            engine,
            state,
            ledger,
            ledger_payload,
            source_generation,
            next_generation: super::test_support::next_generation("reset-next")?,
        })
    }

    fn reset(
        &self,
        coordinates: &[OptimizerResetCoordinate],
        provider: &DeterministicMaterialProvider,
    ) -> Result<crate::CubeClOptimizerResetCandidate, OptimizerResetError> {
        let ledger_sha256 = sha256_hex(&self.ledger_payload);
        let request = reset_request(
            &self.configuration,
            (
                &self.initialization_record,
                self.ledger.initialization_event_identity_sha256(),
            ),
            &self.source_generation,
            coordinates,
            &self.ledger_payload,
            &ledger_sha256,
        )?;
        reset_state(
            &self.engine,
            &self.configuration,
            (&self.state, &self.ledger),
            request,
            provider,
            &self.next_generation,
        )
    }

    fn source_snapshot(&self) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
        let parameter_bytes = dump_engine_state(&self.engine)?.bytes().to_vec();
        let port = CubeClOptimizerAllocationPort::new(&self.engine);
        let state = dump_optimizer_state(
            &self.configuration,
            self.engine.parameter_registry(),
            &self.state,
            &self.ledger,
            &port,
        )?;
        Ok((parameter_bytes, state.state_tensorpack_bytes().to_vec()))
    }
}

fn adam_ledger() -> &'static [u8] {
    b"{\"initialization_event_identity_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"neuron_reset_generation_entries\":[{\"block_number\":\"0\",\"intermediate_index\":\"0\",\"neuron_reset_generation\":1},{\"block_number\":\"0\",\"intermediate_index\":\"1\",\"neuron_reset_generation\":1}],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}"
}

fn q8_ledger() -> &'static [u8] {
    b"{\"initialization_event_identity_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"neuron_reset_generation_entries\":[{\"block_number\":\"0\",\"intermediate_index\":\"0\",\"neuron_reset_generation\":2},{\"block_number\":\"0\",\"intermediate_index\":\"1\",\"neuron_reset_generation\":1}],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}"
}

fn assert_adam_evidence(observed: &ResetEvidence) {
    assert_eq!(
        observed.parameter_fingerprint,
        "b39c38fa17552df348f5a53ead5bb65617ec6bcc930a3ac92045393bd5512831"
    );
    assert_eq!(
        observed.state_sha256,
        "c96b6aebb26598f5ea76dad28c92e73e5446a59aad77ef1e75cec1b6727b665a"
    );
    assert_eq!(
        observed.ledger_sha256,
        "6a8101c76267602db1e153246db19d6506a148f50444bb4f3059311f18040ec7"
    );
    assert_eq!(
        observed.event_sha256,
        "776f2d59a7d5565a5d3930761836b7106b6e56ba267cbc18c3fff9a29f99d4f6"
    );
}

fn assert_q8_evidence(observed: &ResetEvidence) {
    assert_eq!(
        observed.parameter_fingerprint,
        "ff7e94288b1029352c9041d14289d7afad5cdd2ae650f5e756ca3a020a1e76ca"
    );
    assert_eq!(
        observed.state_sha256,
        "f3796374e40a2164a51e8ef5ab2e98c724a9fd6250b55ce697f8e1339ec5e635"
    );
    assert_eq!(
        observed.ledger_sha256,
        "4293010b17ab40c03cf52f34ed67bb661567e2016c45b18450ed6d7e07eb2ed7"
    );
    assert_eq!(
        observed.event_sha256,
        "4ca388357443ece54c1645b8d55bde787d9e0f119dd0f3e92eaf2c232450083f"
    );
}
