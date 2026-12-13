//! Explicit checkpoint, exact artifact, and failure-atomic optimizer-state dump tests.

use std::cell::Cell;
use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_cryptography::sha256_hex;

use super::initialize;
use super::when_optimizer_state_is_loaded_tests::assert_resident_matches;
use crate::optimizer::load_test_support::{
    OptimizerStateLoadFixture, load_fixture, training_configuration,
};
use crate::optimizer::{
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerParameterSourceError,
    OptimizerStateAllocationError, OptimizerStateDumpError, OptimizerStateDumpPort,
    OptimizerStateLoadError, OptimizerStateTensorDescriptor, dump_state as dump_optimizer_state,
    load_state as load_optimizer_state,
};
use crate::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort, CubeClParameterRegistry};

#[test]
fn should_match_nonzero_retained_artifacts_when_cpu_dumps_both_variants()
-> Result<(), Box<dyn Error>> {
    // Given: nonzero AdamW32 and q8 states resident on CubeCL's CPU comparison route.

    // When: each state crosses the explicit checkpoint boundary and loads again.
    exercise_dump(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
        "c42e160584aa90aca50ec891327696e409144151273f7f143bf45e57f774dd1b",
    )?;
    let observed = exercise_dump(
        &cubecl::Device::Cpu(CpuDevice),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        "367e6a68b37bc94daec2f70de44520119ccacfa3041b4a973f364e066d36de1f",
    );

    // Then: each explicit checkpoint round trip reproduces all retained bytes exactly.
    observed
}

#[cfg(feature = "hip")]
#[test]
fn should_match_nonzero_retained_artifacts_when_hip_dumps_both_variants()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: nonzero AdamW32 and q8 states resident on the physical CubeCL HIP route.

    // When: each state crosses the physical checkpoint boundary and loads again.
    exercise_dump(
        &cubecl::Device::Hip(AmdDevice::default()),
        2,
        3,
        OptimizerVariant::AdamW32,
        "c42e160584aa90aca50ec891327696e409144151273f7f143bf45e57f774dd1b",
    )?;
    let observed = exercise_dump(
        &cubecl::Device::Hip(AmdDevice::default()),
        64,
        64,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        "367e6a68b37bc94daec2f70de44520119ccacfa3041b4a973f364e066d36de1f",
    );

    // Then: physical checkpoint readback preserves the same canonical artifacts as CPU.
    observed
}

#[test]
fn should_publish_no_member_when_checkpoint_readback_refuses() -> Result<(), Box<dyn Error>> {
    // Given: one complete nonzero resident state and a port that refuses its third readback.
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let mut fixture = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;
    fixture.make_nonzero()?;
    let candidate = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        fixture.artifacts()?,
        &port,
    )?;
    let refusing = RefusingCheckpointPort {
        inner: &port,
        read_count: Cell::new(0),
        fail_at: 3,
    };
    let mut published = None;

    // When: private staging reaches the injected provider refusal.
    let observed = match dump_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        candidate.optimizer_state(),
        candidate.neuron_reset_ledger(),
        &refusing,
    ) {
        Ok(value) => {
            published = Some(value);
            None
        }
        Err(error) => Some(error),
    };

    // Then: the refusal is typed and no descriptor, TensorPack, or ledger becomes observable.
    assert!(matches!(
        observed,
        Some(OptimizerStateDumpError::Readback(_))
    ));
    assert!(published.is_none());
    assert_eq!(refusing.read_count.get(), 3);
    Ok(())
}

#[test]
fn should_publish_no_member_when_generation_changes_after_private_staging()
-> Result<(), Box<dyn Error>> {
    // Given: a valid nonzero state whose source changes only during final authentication.
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    let mut fixture = load_fixture(&configuration, engine.parameter_generation_id().as_str())?;
    fixture.make_nonzero()?;
    let candidate = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        fixture.artifacts()?,
        &port,
    )?;
    let changing = ChangingGenerationSource {
        registry: engine.parameter_registry(),
        generation_reads: Cell::new(0),
    };
    let mut published = None;

    // When: all bytes stage successfully but the final source generation differs.
    let observed = match dump_optimizer_state(
        &configuration,
        &changing,
        candidate.optimizer_state(),
        candidate.neuron_reset_ledger(),
        &port,
    ) {
        Ok(value) => {
            published = Some(value);
            None
        }
        Err(error) => Some(error),
    };

    // Then: final authentication refuses the complete private candidate without publication.
    assert_eq!(
        observed,
        Some(OptimizerStateDumpError::Artifact(
            OptimizerStateLoadError::ParameterGenerationMismatch,
        ))
    );
    assert!(published.is_none());
    assert_eq!(changing.generation_reads.get(), 4);
    Ok(())
}

fn exercise_dump(
    device: &cubecl::Device,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
    expected_state_sha256: &str,
) -> Result<(), Box<dyn Error>> {
    let (configuration, engine, mut fixture) =
        super::optimizer_reset_test_support::initialized_load_fixture(
            device,
            width,
            intermediate_width,
            variant,
        )?;
    let port = CubeClOptimizerAllocationPort::new(&engine);
    fixture.make_nonzero()?;
    assert_eq!(sha256_hex(&fixture.state_bytes), expected_state_sha256);
    let candidate = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        fixture.artifacts()?,
        &port,
    )?;

    let dump = dump_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        candidate.optimizer_state(),
        candidate.neuron_reset_ledger(),
        &port,
    )?;

    assert_dump_matches(&dump, &fixture);
    let reread = load_optimizer_state(
        &configuration,
        engine.parameter_registry(),
        dump.as_load_artifacts(),
        &port,
    )?;
    assert_eq!(
        reread.neuron_reset_ledger(),
        candidate.neuron_reset_ledger()
    );
    assert_resident_matches(&engine, reread.optimizer_state(), &fixture)
}

fn assert_dump_matches(
    dump: &crate::optimizer::OptimizerStateDump,
    fixture: &OptimizerStateLoadFixture,
) {
    assert_eq!(dump.descriptor_bytes(), fixture.descriptor_bytes);
    assert_eq!(dump.state_tensorpack_bytes(), fixture.state_bytes);
    assert_eq!(dump.neuron_reset_ledger_bytes(), fixture.ledger_bytes);
    assert_eq!(
        dump.descriptor_byte_count() as usize,
        fixture.descriptor_bytes.len()
    );
    assert_eq!(
        dump.descriptor_sha256(),
        sha256_hex(&fixture.descriptor_bytes)
    );
}

struct RefusingCheckpointPort<'port> {
    inner: &'port CubeClOptimizerAllocationPort<'port>,
    read_count: Cell<usize>,
    fail_at: usize,
}

impl OptimizerStateDumpPort for RefusingCheckpointPort<'_> {
    type Allocation = CubeClOptimizerAllocation;

    fn synchronize_checkpoint(&self) -> Result<(), OptimizerStateAllocationError> {
        self.inner.synchronize_checkpoint()
    }

    fn readback(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        allocation: &Self::Allocation,
    ) -> Result<Vec<u8>, OptimizerStateAllocationError> {
        let next = self.read_count.get() + 1;
        self.read_count.set(next);
        if next == self.fail_at {
            return Err(OptimizerStateAllocationError::Runtime {
                operation: "injected checkpoint readback",
                detail: "test refusal".to_owned(),
            });
        }
        self.inner.readback(descriptor, allocation)
    }
}

struct ChangingGenerationSource<'registry> {
    registry: &'registry CubeClParameterRegistry,
    generation_reads: Cell<usize>,
}

impl OptimizerParameterSource for ChangingGenerationSource<'_> {
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError> {
        self.registry.parameter_count()
    }

    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError> {
        let next = self.generation_reads.get() + 1;
        self.generation_reads.set(next);
        if next <= 2 {
            self.registry.parameter_generation_id()
        } else {
            Ok("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned())
        }
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError> {
        self.registry.descriptor(index)
    }
}
