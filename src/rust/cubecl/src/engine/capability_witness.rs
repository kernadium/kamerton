//! Executed storage witnesses behind rust_cubecl's dtype presence predicates.
//!
//! A dtype is present on a queried route only when rust_cubecl's own residual operation, executed on that
//! device through the graph's storage path, returns every known answer bit for bit. The operands
//! exercise round-to-nearest-even ties and near-ties of normal binary32 and bf16 values only; they
//! make no subnormal, overflow, elementary-function or tolerance claim.

use std::panic::{AssertUnwindSafe, catch_unwind};

use cubecl::prelude::Client;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::forward::residual;
use super::forward_state::ResidentTensor;
use super::graph_storage::GraphStorageDataType;
use crate::CubeClGraphStage;
use crate::graph_support::PassStatus;

const WIDTH: usize = 6;
const STAGE: CubeClGraphStage = CubeClGraphStage::NextResidualStream;

/// Operands and known stored answers, widened exactly to binary32 bits.
struct WitnessTable {
    left: [u32; WIDTH],
    right: [u32; WIDTH],
    expected: [u32; WIDTH],
}

/// bf16: sums on ties (to even, both directions), a tie inside the operand store, and near-ties.
const BFLOAT16_TABLE: WitnessTable = WitnessTable {
    left: [
        0x3F80_0000,
        0x3F81_0000,
        0x3F81_8000,
        0xBF80_0000,
        0x3F80_0000,
        0x3F80_0000,
    ],
    right: [
        0x3B80_0000,
        0x3B80_0000,
        0x0000_0000,
        0xBB80_0000,
        0x3B81_0000,
        0x3B7F_0000,
    ],
    expected: [
        0x3F80_0000,
        0x3F82_0000,
        0x3F82_0000,
        0xBF80_0000,
        0x3F81_0000,
        0x3F80_0000,
    ],
};

/// binary32: sums on ties (to even, both directions), an exact successor and exact sums.
const BINARY32_TABLE: WitnessTable = WitnessTable {
    left: [
        0x3F80_0000,
        0x3F80_0001,
        0x3F80_0000,
        0xBF80_0000,
        0x4040_0000,
        0x3FC0_0000,
    ],
    right: [
        0x3380_0000,
        0x3380_0000,
        0x3400_0000,
        0xB380_0000,
        0x3F00_0000,
        0x4010_0000,
    ],
    expected: [
        0x3F80_0000,
        0x3F80_0002,
        0x3F80_0001,
        0xBF80_0000,
        0x4060_0000,
        0x4070_0000,
    ],
};

/// One executed storage witness: fixed operands, known answers and the observed stored values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CubeClStorageWitness {
    data_type: ElementDataType,
    left_bits: [u32; WIDTH],
    right_bits: [u32; WIDTH],
    expected_bits: [u32; WIDTH],
    observed_bits: Option<Vec<u32>>,
}

impl CubeClStorageWitness {
    /// Returns the dtype whose storage path executed.
    #[must_use]
    pub const fn data_type(&self) -> ElementDataType {
        self.data_type
    }

    /// Returns the binary32 bits of the left residual operands.
    #[must_use]
    pub const fn left_bits(&self) -> &[u32; WIDTH] {
        &self.left_bits
    }

    /// Returns the binary32 bits of the right residual operands.
    #[must_use]
    pub const fn right_bits(&self) -> &[u32; WIDTH] {
        &self.right_bits
    }

    /// Returns the known stored results, widened exactly to binary32 bits.
    #[must_use]
    pub const fn expected_bits(&self) -> &[u32; WIDTH] {
        &self.expected_bits
    }

    /// Returns the stored results read back from the device, or `None` when execution failed.
    #[must_use]
    pub fn observed_bits(&self) -> Option<&[u32]> {
        self.observed_bits.as_deref()
    }

    /// Returns unknown without readback; only a completed mismatching readback proves false.
    #[must_use]
    pub fn answer(&self) -> kamerton_contracts::v1::CapabilityAnswer {
        self.observed_bits().map_or(
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
            |observed| (observed == &self.expected_bits[..]).into(),
        )
    }

    /// Returns whether the device stored every known answer bit for bit.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.observed_bits() == Some(&self.expected_bits[..])
    }

    /// Replaces the observation, so presence derivation can be tested against a failing device.
    #[cfg(test)]
    pub(super) fn with_observation(mut self, observed_bits: Option<Vec<u32>>) -> Self {
        self.observed_bits = observed_bits;
        self
    }
}

#[cfg(test)]
mod when_storage_witness_answers_are_derived_tests;

/// Executes the bf16 and then the binary32 witness on one live client.
pub(super) fn execute_storage_witnesses(client: &Client) -> [CubeClStorageWitness; 2] {
    [
        witness(
            client,
            ElementDataType::BFloat16,
            GraphStorageDataType::BFloat16,
            &BFLOAT16_TABLE,
        ),
        witness(
            client,
            ElementDataType::Binary32,
            GraphStorageDataType::Binary32,
            &BINARY32_TABLE,
        ),
    ]
}

fn witness(
    client: &Client,
    data_type: ElementDataType,
    storage: GraphStorageDataType,
    table: &WitnessTable,
) -> CubeClStorageWitness {
    // A runtime panic has no completed storage observation; it cannot prove a negative.
    let observed_bits = catch_unwind(AssertUnwindSafe(|| execute(client, storage, table)))
        .ok()
        .flatten();
    CubeClStorageWitness {
        data_type,
        left_bits: table.left,
        right_bits: table.right,
        expected_bits: table.expected,
        observed_bits,
    }
}

fn execute(
    client: &Client,
    storage: GraphStorageDataType,
    table: &WitnessTable,
) -> Option<Vec<u32>> {
    let shape = TensorShape::new(&[1, WIDTH as u64]).ok()?;
    let left = operand(client, storage, &shape, &table.left)?;
    let right = operand(client, storage, &shape, &table.right)?;
    let status = PassStatus::default();
    let stored = residual(client, &status, &left, &right).ok()?;
    status.finish(client).ok()?;
    let values = storage
        .read_as_binary32(client, stored.tensor(), &[1, WIDTH], STAGE)
        .ok()?;
    Some(values.into_iter().map(f32::to_bits).collect())
}

/// Performs the graph's own operand store: identity for binary32, one RNE store for bf16.
fn operand(
    client: &Client,
    storage: GraphStorageDataType,
    shape: &TensorShape,
    bits: &[u32; WIDTH],
) -> Option<ResidentTensor> {
    let values = bits.map(f32::from_bits);
    let tensor = storage.upload(client, &[1, WIDTH], &values, STAGE).ok()?;
    Some(ResidentTensor::new(shape.clone(), tensor, storage))
}
