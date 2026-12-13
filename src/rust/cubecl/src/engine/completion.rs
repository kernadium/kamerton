//! Completion primitive synchronizing CubeCL client readbacks on one shared wait path.

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::sync::Arc;

/// Completion primitive awaited by shipping CubeCL `train` status sync and `forward` readback.
///
/// Production installs [`DirectCubeClCompletion`] (`Client::read` / `Client::read_one`).
/// Delayed-completion controls inject a wrapped completion primitive into the same shipping
/// `InitializedCubeClEngine` so shipping and test builds execute the exact same wait/ack path.
pub(crate) trait CubeClCompletionPrimitive: Send + Sync {
    fn read_handles(&self, client: &Client, handles: Vec<Handle>) -> Result<Vec<Bytes>, String>;
    fn read_prediction(&self, client: &Client, handle: Handle) -> Result<Bytes, String>;
}

struct DirectCubeClCompletion;

impl CubeClCompletionPrimitive for DirectCubeClCompletion {
    fn read_handles(&self, client: &Client, handles: Vec<Handle>) -> Result<Vec<Bytes>, String> {
        client.read(handles).map_err(|error| error.to_string())
    }

    fn read_prediction(&self, client: &Client, handle: Handle) -> Result<Bytes, String> {
        client.read_one(handle).map_err(|error| error.to_string())
    }
}

/// Engine-owned slot holding the completion primitive consumed by shipping CubeCL wait sites.
#[derive(Clone)]
pub(crate) struct CubeClCompletionSlot(Arc<dyn CubeClCompletionPrimitive>);

impl Default for CubeClCompletionSlot {
    fn default() -> Self {
        Self(Arc::new(DirectCubeClCompletion))
    }
}

impl CubeClCompletionSlot {
    pub(crate) fn read_handles(
        &self,
        client: &Client,
        handles: Vec<Handle>,
    ) -> Result<Vec<Bytes>, String> {
        self.0.read_handles(client, handles)
    }

    pub(crate) fn read_prediction(&self, client: &Client, handle: Handle) -> Result<Bytes, String> {
        self.0.read_prediction(client, handle)
    }

    #[cfg(test)]
    pub(crate) fn from_primitive(primitive: Arc<dyn CubeClCompletionPrimitive>) -> Self {
        Self(primitive)
    }
}
