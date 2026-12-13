//! One-dimensional geometry derived only from the selected client's hardware query.

use cubecl::prelude::*;

#[cfg(test)]
#[path = "launch_geometry/when_launch_geometry_is_exercised_tests.rs"]
mod when_launch_geometry_is_exercised_tests;

/// Queried capacity and resolved geometry, retained together for the actual launch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LaunchGeometry {
    queried_capacity: u32,
    resolved_width: u32,
    cube_count: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GeometryError {
    InvalidRuntimeLimits,
    ExtentUnrepresentable,
}

impl LaunchGeometry {
    pub(crate) fn query(client: &Client, element_count: u64) -> Result<Self, GeometryError> {
        let hardware = &client.properties().hardware;
        Self::from_limits(
            hardware.max_units_per_cube,
            hardware.max_cube_dim.0,
            hardware.max_cube_count.0,
            element_count,
        )
    }

    pub(crate) fn from_limits(
        maximum_units: u32,
        maximum_dimension: u32,
        maximum_cube_count: u32,
        element_count: u64,
    ) -> Result<Self, GeometryError> {
        if maximum_units == 0 || maximum_dimension == 0 || maximum_cube_count == 0 {
            return Err(GeometryError::InvalidRuntimeLimits);
        }
        if element_count == 0 {
            return Err(GeometryError::ExtentUnrepresentable);
        }
        // runtime_query: use the smaller queried one-dimensional limit, capped
        // by real work. Changing the device limits changes launch partitioning,
        // never the per-result ordered arithmetic or a kernel's bounds guard.
        let queried_capacity = maximum_units.min(maximum_dimension);
        let resolved_width = u64::from(queried_capacity).min(element_count) as u32;
        let cube_count = element_count.div_ceil(u64::from(resolved_width));
        let cube_count =
            u32::try_from(cube_count).map_err(|_error| GeometryError::ExtentUnrepresentable)?;
        if cube_count > maximum_cube_count {
            return Err(GeometryError::ExtentUnrepresentable);
        }
        Ok(Self {
            queried_capacity,
            resolved_width,
            cube_count,
        })
    }

    pub(crate) const fn queried_capacity(self) -> u32 {
        self.queried_capacity
    }

    pub(crate) const fn resolved_width(self) -> u32 {
        self.resolved_width
    }

    pub(crate) const fn cube_count(self) -> u32 {
        self.cube_count
    }
}
