//! Capability result rows and their locally closed invariants.

use crate::v1::capabilities::CapabilityAnswer;
use core::cmp::Ordering;

use super::facts::{CapabilityFactSlot, CapabilityTopology};
use super::identity::CapabilityDeviceKey;
use crate::v1::capabilities::scalar_validation::{
    CapabilityContractError, require_dtype, require_identity, require_positive_u64,
};

/// Complete independent predicate values for one denominator dtype.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DtypeCapabilityRow {
    dtype: Box<str>,
    type_present: CapabilityAnswer,
    library_accelerated: CapabilityAnswer,
    native_matrix_core_on_this_device: CapabilityAnswer,
}

impl DtypeCapabilityRow {
    /// Creates one complete dtype-capability row.
    pub fn new(
        dtype: impl Into<Box<str>>,
        type_present: impl Into<CapabilityAnswer>,
        library_accelerated: impl Into<CapabilityAnswer>,
        native_matrix_core_on_this_device: impl Into<CapabilityAnswer>,
    ) -> Result<Self, CapabilityContractError> {
        let dtype = dtype.into();
        require_dtype(&dtype)?;
        Ok(Self {
            dtype,
            type_present: type_present.into(),
            library_accelerated: library_accelerated.into(),
            native_matrix_core_on_this_device: native_matrix_core_on_this_device.into(),
        })
    }

    /// Returns the denominator dtype identity.
    #[must_use]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    /// Returns whether the dtype exists on this exact device route.
    #[must_use]
    pub const fn type_present(&self) -> CapabilityAnswer {
        self.type_present
    }

    /// Returns whether a library-accelerated route exists.
    #[must_use]
    pub const fn library_accelerated(&self) -> CapabilityAnswer {
        self.library_accelerated
    }

    /// Returns whether a native matrix route exists on this exact device.
    #[must_use]
    pub const fn native_matrix_core_on_this_device(&self) -> CapabilityAnswer {
        self.native_matrix_core_on_this_device
    }

    pub(crate) fn value_for_predicate_kind(
        &self,
        predicate_kind: &str,
    ) -> Result<CapabilityAnswer, CapabilityContractError> {
        match predicate_kind {
            "type_present" => Ok(self.type_present),
            "library_accelerated" => Ok(self.library_accelerated),
            "native_matrix_core_on_this_device" => Ok(self.native_matrix_core_on_this_device),
            _ => Err(error(
                "invalid_dtype_predicate_kind",
                "predicate kind is not a dtype capability field",
            )),
        }
    }
}

/// One canonical native matrix tile shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeMatrixTileShape {
    rows: Box<str>,
    columns: Box<str>,
    inner: Box<str>,
}

impl NativeMatrixTileShape {
    /// Creates one positive-u64 matrix tile shape.
    pub fn new(
        rows: impl Into<Box<str>>,
        columns: impl Into<Box<str>>,
        inner: impl Into<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        let rows = rows.into();
        let columns = columns.into();
        let inner = inner.into();
        require_positive_u64(&rows)?;
        require_positive_u64(&columns)?;
        require_positive_u64(&inner)?;
        Ok(Self {
            rows,
            columns,
            inner,
        })
    }

    /// Returns the output-row tile extent.
    #[must_use]
    pub fn rows(&self) -> &str {
        &self.rows
    }

    /// Returns the output-column tile extent.
    #[must_use]
    pub fn columns(&self) -> &str {
        &self.columns
    }

    /// Returns the shared-dimension tile extent.
    #[must_use]
    pub fn inner(&self) -> &str {
        &self.inner
    }
}

/// One declared dtype and instruction-mechanism capability route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstructionRoute {
    dtype: Box<str>,
    instruction_mechanism: Box<str>,
    mechanism_kind: Box<str>,
    claimed: bool,
    native_matrix_tile_shapes: CapabilityFactSlot<Vec<NativeMatrixTileShape>>,
}

impl InstructionRoute {
    /// Creates one closed instruction-route row.
    pub fn new(
        dtype: impl Into<Box<str>>,
        instruction_mechanism: impl Into<Box<str>>,
        mechanism_kind: impl Into<Box<str>>,
        claimed: bool,
        native_matrix_tile_shapes: CapabilityFactSlot<Vec<NativeMatrixTileShape>>,
    ) -> Result<Self, CapabilityContractError> {
        let dtype = dtype.into();
        let instruction_mechanism = instruction_mechanism.into();
        let mechanism_kind = mechanism_kind.into();
        require_dtype(&dtype)?;
        require_identity(&instruction_mechanism)?;
        if !matches!(mechanism_kind.as_ref(), "matrix" | "vector") {
            return Err(error(
                "invalid_mechanism_kind",
                "mechanism kind must be matrix or vector",
            ));
        }
        validate_tile_shapes(&native_matrix_tile_shapes)?;
        validate_instruction_shape(claimed, &mechanism_kind, &native_matrix_tile_shapes)?;
        Ok(Self {
            dtype,
            instruction_mechanism,
            mechanism_kind,
            claimed,
            native_matrix_tile_shapes,
        })
    }

    /// Returns the canonical dtype identity.
    #[must_use]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    /// Returns the registered instruction mechanism.
    #[must_use]
    pub fn instruction_mechanism(&self) -> &str {
        &self.instruction_mechanism
    }

    /// Returns the matrix or vector mechanism classification.
    #[must_use]
    pub fn mechanism_kind(&self) -> &str {
        &self.mechanism_kind
    }

    /// Returns whether this exact instruction route is claimed.
    #[must_use]
    pub const fn claimed(&self) -> bool {
        self.claimed
    }

    /// Returns the native matrix tile-shape fact.
    #[must_use]
    pub const fn native_matrix_tile_shapes(
        &self,
    ) -> &CapabilityFactSlot<Vec<NativeMatrixTileShape>> {
        &self.native_matrix_tile_shapes
    }
}

/// Complete capability facts for one exact executable device route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityDeviceRow {
    device_key: CapabilityDeviceKey,
    topology: CapabilityTopology,
    dtype_capabilities: Box<[DtypeCapabilityRow]>,
    instruction_routes: Box<[InstructionRoute]>,
}

impl CapabilityDeviceRow {
    /// Owns one exact device row and its complete denominators.
    #[must_use]
    pub fn new(
        device_key: CapabilityDeviceKey,
        topology: CapabilityTopology,
        dtype_capabilities: Vec<DtypeCapabilityRow>,
        instruction_routes: Vec<InstructionRoute>,
    ) -> Self {
        Self {
            device_key,
            topology,
            dtype_capabilities: dtype_capabilities.into_boxed_slice(),
            instruction_routes: instruction_routes.into_boxed_slice(),
        }
    }

    /// Returns the exact device route.
    #[must_use]
    pub const fn device_key(&self) -> &CapabilityDeviceKey {
        &self.device_key
    }

    /// Returns the exact nine-slot topology denominator.
    #[must_use]
    pub const fn topology(&self) -> &CapabilityTopology {
        &self.topology
    }

    /// Returns the complete canonical dtype rows.
    #[must_use]
    pub fn dtype_capabilities(&self) -> &[DtypeCapabilityRow] {
        &self.dtype_capabilities
    }

    /// Returns declared instruction routes in canonical order.
    #[must_use]
    pub fn instruction_routes(&self) -> &[InstructionRoute] {
        &self.instruction_routes
    }
}

fn validate_tile_shapes(
    slot: &CapabilityFactSlot<Vec<NativeMatrixTileShape>>,
) -> Result<(), CapabilityContractError> {
    let Some(shapes) = slot.value() else {
        return Ok(());
    };
    if shapes.is_empty() {
        return Err(error(
            "empty_matrix_tile_shapes",
            "reported matrix tile shapes must be nonempty",
        ));
    }
    if shapes
        .windows(2)
        .any(|pair| compare_tile_shapes(&pair[0], &pair[1]) != Ordering::Less)
    {
        return Err(error(
            "noncanonical_matrix_tile_order",
            "matrix tile shapes must be unique and in ascending numeric tuple order",
        ));
    }
    Ok(())
}

fn validate_instruction_shape(
    claimed: bool,
    mechanism_kind: &str,
    shapes: &CapabilityFactSlot<Vec<NativeMatrixTileShape>>,
) -> Result<(), CapabilityContractError> {
    let valid = matches!(
        (claimed, mechanism_kind, shapes.slot_state()),
        (true, "matrix", "reported")
            | (true, "vector", "not_applicable")
            | (false, _, "not_applicable" | "not_exposed")
    );
    if !valid {
        return Err(error(
            "instruction_route_shape_mismatch",
            "instruction-route claim and tile-shape state are inconsistent",
        ));
    }
    Ok(())
}

fn compare_tile_shapes(left: &NativeMatrixTileShape, right: &NativeMatrixTileShape) -> Ordering {
    compare_positive_u64(left.rows(), right.rows())
        .then_with(|| compare_positive_u64(left.columns(), right.columns()))
        .then_with(|| compare_positive_u64(left.inner(), right.inner()))
}

fn compare_positive_u64(left: &str, right: &str) -> Ordering {
    left.len().cmp(&right.len()).then_with(|| left.cmp(right))
}

fn error(code: &'static str, message: &'static str) -> CapabilityContractError {
    CapabilityContractError::new(code, message)
}
