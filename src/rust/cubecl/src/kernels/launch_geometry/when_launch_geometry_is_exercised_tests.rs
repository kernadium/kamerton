//! Focused positive-limit, tail, and refusal controls for queried launch geometry.

use super::{GeometryError, LaunchGeometry};

#[test]
fn should_cap_width_and_cover_tail_when_positive_runtime_limits_are_resolved() {
    // Given: independently queried unit, dimension, and grid limits with tail work.
    let cases = [(16, 7, 85, 7, 13), (7, 16, 85, 7, 13), (16, 7, 3, 3, 1)];

    // When: one-dimensional geometry is resolved from each query.
    for (units, dimension, work, width, count) in cases {
        let observed = LaunchGeometry::from_limits(units, dimension, 100, work);

        // Then: capacity provenance stays separate from the work-capped width and tail grid.
        assert_eq!(
            observed.map(|geometry| (
                geometry.queried_capacity(),
                geometry.resolved_width(),
                geometry.cube_count()
            )),
            Ok((7, width, count))
        );
    }
}

#[test]
fn should_refuse_geometry_when_any_queried_one_dimensional_limit_is_zero() {
    // Given: each required runtime limit is independently missing.
    let cases = [(0, 7, 100), (7, 0, 100), (7, 7, 0)];

    // When: geometry is resolved before allocation or launch.
    let observed = cases
        .map(|(units, dimension, grid)| LaunchGeometry::from_limits(units, dimension, grid, 85));

    // Then: no invented fallback capacity is admitted.
    assert_eq!(observed, [Err(GeometryError::InvalidRuntimeLimits); 3]);
}

#[test]
fn should_refuse_extent_when_real_work_exceeds_queried_grid_capacity() {
    // Given: valid positive limits but an insufficient grid, and a missing work extent.

    // When: geometry is resolved at both boundaries.
    let overflow = LaunchGeometry::from_limits(7, 7, 12, 85);
    let empty = LaunchGeometry::from_limits(7, 7, 100, 0);

    // Then: both requests refuse without a zero-width or truncated launch.
    assert_eq!(overflow, Err(GeometryError::ExtentUnrepresentable));
    assert_eq!(empty, Err(GeometryError::ExtentUnrepresentable));
}
