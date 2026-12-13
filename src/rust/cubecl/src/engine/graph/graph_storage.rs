//! Private compute-storage mechanics for the graph segment.
//!
//! A bf16 graph stores exact bfloat16 encodings in 16-bit buffers on every runtime. Stored values are
//! widened exactly to binary32 for evaluation, and each declared store rounds its binary32 result
//! once, round-to-nearest-even, in an integer kernel that relies on no backend bf16 type,
//! conversion, or subnormal behavior (NUMERICS-001 single store).

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_configuration::{ExecutionConfiguration, NumericDataType};

use crate::graph_support::{
    GraphDispatchGeometry, PassStatus, empty_tensor, flush, read_checked, upload_tensor,
};
use crate::{CubeClGraphError, CubeClGraphStage};

/// Physical compute storage used by the graph's declared activation stores.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GraphStorageDataType {
    /// IEEE binary32 values in 32-bit buffers.
    Binary32,
    /// Exact bfloat16 encodings in 16-bit buffers.
    BFloat16,
}

impl GraphStorageDataType {
    /// Resolves the declared activation storage of one admitted execution identity.
    pub(super) fn for_graph(configuration: &ExecutionConfiguration) -> Self {
        match (
            configuration.compute_data_type(),
            configuration.storage_data_type(),
        ) {
            (NumericDataType::Bfloat16, NumericDataType::Bfloat16) => Self::BFloat16,
            _other => Self::Binary32,
        }
    }

    pub(super) fn matches(self, tensor: &TensorHandle) -> bool {
        tensor.dtype == self.element_type()
    }

    /// Uploads binary32 host values and performs this storage's single declared store; the store's
    /// finite check is read at once.
    pub(super) fn upload(
        self,
        client: &Client,
        dimensions: &[usize],
        values: &[f32],
        stage: CubeClGraphStage,
    ) -> Result<TensorHandle, CubeClGraphError> {
        let status = PassStatus::default();
        let stored = self.upload_in_pass(client, &status, dimensions, values, stage)?;
        status.finish(client)?;
        Ok(stored)
    }

    /// Uploads binary32 host values and performs this storage's single declared store; the store's
    /// finite check is read when `status`'s pass finishes.
    pub(super) fn upload_in_pass(
        self,
        client: &Client,
        status: &PassStatus,
        dimensions: &[usize],
        values: &[f32],
        stage: CubeClGraphStage,
    ) -> Result<TensorHandle, CubeClGraphError> {
        let binary32 = upload_tensor(client, dimensions, values)?;
        self.round_binary32_in_pass(client, status, &binary32, dimensions, stage)
    }

    /// Performs one declared store of a binary32 result: identity for binary32, one RNE for bf16.
    /// The store's finite check is read when `status`'s pass finishes.
    pub(super) fn round_binary32_in_pass(
        self,
        client: &Client,
        status: &PassStatus,
        source: &TensorHandle,
        dimensions: &[usize],
        stage: CubeClGraphStage,
    ) -> Result<TensorHandle, CubeClGraphError> {
        if self == Self::Binary32 {
            return Ok(source.clone());
        }
        let destination = self.empty(client, dimensions, stage)?;
        let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count(dimensions))?;
        round_to_bfloat16_bits_kernel::launch(
            client,
            geometry.cube_count(),
            geometry.cube_dimension(),
            source.clone().into_arg(),
            destination.clone().into_arg(),
        );
        flush(client, "bf16 store flush")?;
        status.check_finite(client, &destination, stage)?;
        Ok(destination)
    }

    /// Returns the exact binary32 value of stored data: identity for binary32, widening for bf16.
    pub(super) fn widen_to_binary32(
        self,
        client: &Client,
        source: &TensorHandle,
        dimensions: &[usize],
        stage: CubeClGraphStage,
    ) -> Result<TensorHandle, CubeClGraphError> {
        if self == Self::Binary32 {
            return Ok(source.clone());
        }
        let destination = empty_tensor(client, stage, dimensions)?;
        let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count(dimensions))?;
        widen_bfloat16_bits_kernel::launch(
            client,
            geometry.cube_count(),
            geometry.cube_dimension(),
            source.clone().into_arg(),
            destination.clone().into_arg(),
        );
        flush(client, "bf16 widening flush")?;
        Ok(destination)
    }

    pub(super) fn read_as_binary32(
        self,
        client: &Client,
        source: &TensorHandle,
        dimensions: &[usize],
        stage: CubeClGraphStage,
    ) -> Result<Vec<f32>, CubeClGraphError> {
        let binary32 = self.widen_to_binary32(client, source, dimensions, stage)?;
        read_checked(client, binary32, stage, element_count(dimensions))
    }

    pub(super) fn read_as_binary32_with_completion(
        self,
        client: &Client,
        completion: &crate::engine::completion::CubeClCompletionSlot,
        source: &TensorHandle,
        dimensions: &[usize],
        stage: CubeClGraphStage,
    ) -> Result<Vec<f32>, CubeClGraphError> {
        let binary32 = self.widen_to_binary32(client, source, dimensions, stage)?;
        crate::graph_support::read_checked_with(stage, element_count(dimensions), || {
            completion.read_prediction(client, binary32.handle)
        })
    }

    pub(super) fn empty(
        self,
        client: &Client,
        dimensions: &[usize],
        stage: CubeClGraphStage,
    ) -> Result<TensorHandle, CubeClGraphError> {
        if self == Self::Binary32 {
            return empty_tensor(client, stage, dimensions);
        }
        let element_count = element_count(dimensions);
        let byte_count = element_count.checked_mul(size_of::<u16>()).ok_or(
            CubeClGraphError::AllocationByteCountOutOfRange {
                stage,
                element_count,
            },
        )?;
        Ok(TensorHandle::new_contiguous(
            dimensions.to_vec(),
            client.empty(byte_count),
            self.element_type(),
        ))
    }

    fn element_type(self) -> ElemType {
        match self {
            Self::Binary32 => f32::elem_type_native(),
            Self::BFloat16 => u16::elem_type_native(),
        }
    }
}

fn element_count(dimensions: &[usize]) -> usize {
    dimensions.iter().copied().product()
}

/// Rounds each finite binary32 value once to its nearest bfloat16 encoding, ties to even.
///
/// Adding `0x7FFF` plus the kept least-significant bit carries exactly when the discarded half is
/// above one half, or equal to one half with an odd kept bit. A finite value at or above the
/// largest bfloat16 plus one half unit carries into the infinity encoding, which the caller's
/// finite-status check then refuses.
#[cube(launch)]
fn round_to_bfloat16_bits_kernel(source: &Tensor<f32>, destination: &mut Tensor<u16>) {
    let index = ABSOLUTE_POS;
    if index >= destination.len() {
        terminate!();
    }
    let bits = u32::reinterpret(source[index]);
    let kept_lsb = (bits >> 16u32) & 1u32;
    destination[index] = u16::cast_from((bits + 0x7FFFu32 + kept_lsb) >> 16u32);
}

/// Widens each bfloat16 encoding exactly to binary32.
#[cube(launch)]
fn widen_bfloat16_bits_kernel(source: &Tensor<u16>, destination: &mut Tensor<f32>) {
    let index = ABSOLUTE_POS;
    if index >= destination.len() {
        terminate!();
    }
    destination[index] = f32::reinterpret(u32::cast_from(source[index]) << 16u32);
}

#[cfg(test)]
#[path = "graph_storage/when_bfloat16_encodings_are_stored_tests.rs"]
mod when_bfloat16_encodings_are_stored_tests;
