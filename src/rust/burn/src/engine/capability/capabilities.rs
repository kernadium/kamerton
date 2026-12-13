//! rust_burn-owned capability facts observed through Burn's live backend dispatch.

use burn::tensor::DType;
use kamerton_contracts::v1::ElementDataType;

use super::InitializedBurnEngine;

/// One concrete runtime route retained by an initialized rust_burn owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BurnCapabilityRoute {
    /// Explicit Burn Flex CPU model route (and host storage in backend-free test builds).
    #[cfg(any(feature = "cpu", test))]
    HostFlex,
    /// Burn autodiff over the selected ROCm backend.
    Rocm,
}

impl BurnCapabilityRoute {
    /// Returns Burn's stable route label used by this source candidate.
    #[must_use]
    pub const fn route_name(self) -> &'static str {
        match self {
            #[cfg(any(feature = "cpu", test))]
            Self::HostFlex => "flex",
            Self::Rocm => "rocm",
        }
    }
}

/// One dtype's live Burn backend facts and rust_burn's distinct implemented-route facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BurnDataTypeCapability {
    data_type: ElementDataType,
    general_computation_present: bool,
    complete_graph_path_present: bool,
    library_matmul_route_used: bool,
    native_matrix_core_route_used: Option<bool>,
}

impl BurnDataTypeCapability {
    /// Returns the semantic dtype identity.
    #[must_use]
    pub const fn data_type(self) -> ElementDataType {
        self.data_type
    }

    /// Returns Burn's general-computation support predicate for this live device and dtype.
    ///
    /// This is exactly Burn's public `supports_dtype` fact. It is not a complete-training claim
    /// and deliberately does not reinterpret storage-only or accelerated-only backend support.
    #[must_use]
    pub const fn general_computation_present(self) -> bool {
        self.general_computation_present
    }

    /// Returns whether rust_burn implements its complete forward/reverse graph for this dtype and route.
    ///
    /// This source-path fact is not optimizer numerical acceptance, registration, or attestation.
    #[must_use]
    pub const fn complete_graph_path_present(self) -> bool {
        self.complete_graph_path_present
    }

    /// Returns whether rust_burn's implemented graph selects its Burn backend's library matmul route.
    #[must_use]
    pub const fn library_matmul_route_used(self) -> bool {
        self.library_matmul_route_used
    }

    /// Returns whether rust_burn claims a native matrix-core route for the selected graph.
    ///
    /// The requested matrix route is not an executed-ISA attestation; unknown stays `None`.
    /// Exact wiring witnesses select non-matrix SimpleUnit explicitly, without hardware claims.
    #[must_use]
    pub const fn native_matrix_core_route_used(self) -> Option<bool> {
        self.native_matrix_core_route_used
    }
}

/// Immutable source-capability facts for one already-initialized rust_burn engine/device owner.
///
/// This value is not a protocol result, registry entry, provider admission, or attestation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BurnCapabilitySnapshot {
    route: BurnCapabilityRoute,
    autodiff_enabled: bool,
    data_type_capabilities: [BurnDataTypeCapability; 2],
}

impl BurnCapabilitySnapshot {
    /// Returns the engine-owned route on which the live device was initialized.
    #[must_use]
    pub const fn route(&self) -> BurnCapabilityRoute {
        self.route
    }

    /// Returns whether Burn reports autodiff enabled on the live device.
    #[must_use]
    pub const fn autodiff_enabled(&self) -> bool {
        self.autodiff_enabled
    }

    /// Returns the complete fixed-order bf16 and fp32 denominator.
    #[must_use]
    pub const fn data_type_capabilities(&self) -> &[BurnDataTypeCapability; 2] {
        &self.data_type_capabilities
    }
}

pub(super) fn query_burn_capabilities(engine: &InitializedBurnEngine) -> BurnCapabilitySnapshot {
    let device = engine.device();
    #[cfg(feature = "rocm")]
    let route = match engine.runtime_route {
        #[cfg(any(feature = "cpu", test))]
        super::BurnRuntimeRoute::HostFlex => BurnCapabilityRoute::HostFlex,
        super::BurnRuntimeRoute::Rocm => BurnCapabilityRoute::Rocm,
    };
    #[cfg(not(feature = "rocm"))]
    let route = BurnCapabilityRoute::HostFlex;

    BurnCapabilitySnapshot {
        route,
        autodiff_enabled: device.is_autodiff(),
        data_type_capabilities: [
            capability(engine, ElementDataType::BFloat16, DType::BF16),
            capability(engine, ElementDataType::Binary32, DType::F32),
        ],
    }
}

fn capability(
    engine: &InitializedBurnEngine,
    data_type: ElementDataType,
    burn_data_type: DType,
) -> BurnDataTypeCapability {
    let general_computation_present = engine.device().supports_dtype(burn_data_type);
    let complete_graph_path_present = engine.uses_selected_runtime()
        && match data_type {
            ElementDataType::BFloat16 => true,
            ElementDataType::Binary32 => !engine.uses_rocm_runtime(),
            _ => false,
        };

    BurnDataTypeCapability {
        data_type,
        general_computation_present,
        complete_graph_path_present,
        library_matmul_route_used: complete_graph_path_present,
        // Matrix qualification and emitted-route attestation are separate obligations.
        native_matrix_core_route_used: None,
    }
}
