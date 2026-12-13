//! Consumer-owned reset execution boundary over raw resident views and fixed inputs.

use kamerton_configuration::ParameterShapeDescriptor;

use super::{OptimizerAgeTransitionReceipt, OptimizerResetError, ResetParameterMaterial};

pub(crate) struct ResetAgeRequest<'state, Allocation> {
    pub(crate) first: &'state Allocation,
    pub(crate) second: &'state Allocation,
    pub(crate) count: &'state Allocation,
    pub(crate) expected_count: u64,
}

pub(crate) struct ResetBinaryRequest<'state, Allocation> {
    pub(crate) parameter_index: usize,
    pub(crate) first: &'state Allocation,
    pub(crate) second: &'state Allocation,
}

pub(crate) struct ResetQ8Request<'state, Allocation> {
    pub(crate) parameter_index: usize,
    pub(crate) first_code: &'state Allocation,
    pub(crate) first_scale: &'state Allocation,
    pub(crate) second_code: &'state Allocation,
    pub(crate) second_scale: &'state Allocation,
}

pub(crate) struct ResetBinaryReceipt<Allocation, Parameter, Status> {
    pub(crate) parameter: Parameter,
    pub(crate) first: Allocation,
    pub(crate) second: Allocation,
    pub(crate) status: Status,
}

pub(crate) struct ResetQ8Receipt<Allocation, Parameter, Status> {
    pub(crate) parameter: Parameter,
    pub(crate) first_code: Allocation,
    pub(crate) first_scale: Allocation,
    pub(crate) second_code: Allocation,
    pub(crate) second_scale: Allocation,
    pub(crate) status: Status,
}

type ResetBinaryResult<Allocation, Parameter, Status> =
    Result<ResetBinaryReceipt<Allocation, Parameter, Status>, OptimizerResetError>;
type ResetQ8Result<Allocation, Parameter, Status> =
    Result<ResetQ8Receipt<Allocation, Parameter, Status>, OptimizerResetError>;

/// Raw buffer execution only; no whole state, variant, selection plan or artifact authority.
pub(crate) trait OptimizerResetDevicePort {
    type Allocation;
    type Parameter;
    type Registry;
    type Status;
    type Selection;
    type Material;
    type Codebooks;

    fn require_parameter(&self, index: usize) -> Result<(), OptimizerResetError>;

    fn upload_selection(&self, selected: Vec<u8>) -> Result<Self::Selection, OptimizerResetError>;
    fn reset_ages(
        &self,
        request: ResetAgeRequest<'_, Self::Allocation>,
        selected: Self::Selection,
    ) -> Result<OptimizerAgeTransitionReceipt<Self::Allocation, Self::Status>, OptimizerResetError>;
    fn codebooks(
        &self,
        signed: &[f32; 256],
        unsigned: &[f32; 256],
    ) -> Result<Self::Codebooks, OptimizerResetError>;
    fn upload_material(
        &self,
        dimensions: &[u64],
        material: ResetParameterMaterial,
    ) -> Result<Self::Material, OptimizerResetError>;
    fn reset_binary32(
        &self,
        request: ResetBinaryRequest<'_, Self::Allocation>,
        material: Self::Material,
    ) -> ResetBinaryResult<Self::Allocation, Self::Parameter, Self::Status>;
    fn reset_q8(
        &self,
        request: ResetQ8Request<'_, Self::Allocation>,
        material: Self::Material,
        codebooks: &Self::Codebooks,
    ) -> ResetQ8Result<Self::Allocation, Self::Parameter, Self::Status>;
    fn complete(
        &self,
        age_status: Self::Status,
        parameter_statuses: Vec<Self::Status>,
        update_count: &Self::Allocation,
        expected_count: u64,
        parameters: Box<[(ParameterShapeDescriptor, Self::Parameter)]>,
        generation: String,
    ) -> Result<Self::Registry, OptimizerResetError>;
    fn generation<'registry>(&self, registry: &'registry Self::Registry) -> &'registry str;
}
