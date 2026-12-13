//! Coalesced status scan and cube-local reduction kernels plus queried launch geometry.

use cubecl::prelude::*;

use crate::{CubeClGraphError, CubeClGraphStage};

/// Maximum power-of-two lanes per status cube (`256 * 8 = 2 KiB` shared memory for `u64`).
const MAXIMUM_STATUS_CUBE_WIDTH: usize = 256;
/// Coalesced elements scanned per lane in each SIMT tile (`256 * 8 = 2,048` consecutive elements/cube).
const COALESCED_ITEMS_PER_UNIT: usize = 8;
/// Contiguous elements scanned per single-lane cube on scalar runtimes (`plane_size_max <= 1`).
const SCALAR_ITEMS_PER_UNIT: usize = 256;

/// Evaluates whether one widened element fails the selected status predicate.
#[cube]
fn element_fails<Element: Numeric>(
    element: Element,
    #[comptime] bfloat16_bits: bool,
    #[comptime] fails_unless_positive: bool,
) -> bool {
    let value = if comptime!(bfloat16_bits) {
        f32::reinterpret(u32::cast_from(element) << 16u32)
    } else {
        f32::cast_from(element)
    };
    if comptime!(fails_unless_positive) {
        value <= 0.0_f32
    } else {
        IsNan::is_nan(value) || IsInf::is_inf(value)
    }
}

/// Reduces `local_first` across all `cube_width` lanes (a power of two) with uniform barriers.
#[cube]
fn reduce_min_in_cube(local_first: u64, unit: usize, #[comptime] cube_width: usize) -> u64 {
    if comptime!(cube_width <= 1_usize) {
        local_first
    } else {
        let mut shared = Shared::<[u64]>::new_slice(cube_width);
        shared[unit] = local_first;
        sync_cube();
        let mut stride = (CUBE_DIM_X as usize) / 2_usize;
        while stride > 0_usize {
            if unit < stride {
                let current = shared[unit];
                let other = shared[unit + stride];
                if other < current {
                    shared[unit] = other;
                }
            }
            sync_cube();
            stride /= 2_usize;
        }
        shared[0_usize]
    }
}

/// Scans `input` with coalesced unit-stride tile loads and records each cube's smallest failing
/// index (or `u64::MAX`). Every lane participates uniformly in every loop iteration and barrier.
#[cube(launch)]
pub(super) fn first_failure_per_cube_kernel<Element: Numeric>(
    input: &Tensor<Element>,
    entries: &mut Tensor<u64>,
    #[comptime] cube_width: usize,
    #[comptime] items_per_unit: usize,
    #[comptime] bfloat16_bits: bool,
    #[comptime] fails_unless_positive: bool,
) {
    let unit = UNIT_POS_X as usize;
    let cube = CUBE_POS_X as usize;
    let grid_stride = CUBE_COUNT_X as usize;
    let span = cube_width * items_per_unit;
    let length = input.len();
    let total_tiles = if length == 0_usize {
        0_usize
    } else {
        (length - 1_usize) / span + 1_usize
    };
    let mut local_first = 18_446_744_073_709_551_615_u64;
    let mut tile = cube;
    while tile < total_tiles {
        let base = tile * span;
        for step in 0..items_per_unit {
            let index = base + step * cube_width + unit;
            if index < length
                && element_fails::<Element>(input[index], bfloat16_bits, fails_unless_positive)
            {
                let candidate = u64::cast_from(index);
                if candidate < local_first {
                    local_first = candidate;
                }
            }
        }
        tile += grid_stride;
    }
    let smallest = reduce_min_in_cube(local_first, unit, cube_width);
    if unit == 0_usize && cube < entries.len() {
        entries[cube] = smallest;
    }
}

/// Reduces `entries` with coalesced unit-stride tile loads into each cube's smallest entry.
#[cube(launch)]
pub(super) fn smallest_per_cube_kernel(
    entries: &Tensor<u64>,
    smallest: &mut Tensor<u64>,
    #[comptime] cube_width: usize,
    #[comptime] items_per_unit: usize,
) {
    let unit = UNIT_POS_X as usize;
    let cube = CUBE_POS_X as usize;
    let grid_stride = CUBE_COUNT_X as usize;
    let span = cube_width * items_per_unit;
    let length = entries.len();
    let total_tiles = if length == 0_usize {
        0_usize
    } else {
        (length - 1_usize) / span + 1_usize
    };
    let mut local_min = 18_446_744_073_709_551_615_u64;
    let mut tile = cube;
    while tile < total_tiles {
        let base = tile * span;
        for step in 0..items_per_unit {
            let index = base + step * cube_width + unit;
            if index < length {
                let candidate = entries[index];
                if candidate < local_min {
                    local_min = candidate;
                }
            }
        }
        tile += grid_stride;
    }
    let cube_min = reduce_min_in_cube(local_min, unit, cube_width);
    if unit == 0_usize && cube < smallest.len() {
        smallest[cube] = cube_min;
    }
}

/// Power-of-two cube width, per-unit scan width, and grid-bounded cube count from device limits.
#[derive(Clone, Copy)]
pub(super) struct StatusLaunchGeometry {
    pub(super) cube_width: usize,
    pub(super) items_per_unit: usize,
    pub(super) cube_count: u32,
}

impl StatusLaunchGeometry {
    pub(super) fn resolve(
        client: &Client,
        stage: CubeClGraphStage,
        element_count: usize,
        max_cubes_cap: Option<usize>,
    ) -> Result<Self, CubeClGraphError> {
        let hardware = &client.properties().hardware;
        let max_cubes = usize::try_from(hardware.max_cube_count.0).unwrap_or(0);
        let max_cubes = max_cubes_cap.map_or(max_cubes, |cap| max_cubes.min(cap));
        let (cube_width, items_per_unit) = select_tile_shape(hardware)?;
        if max_cubes == 0 {
            return Err(insufficient_limits_error());
        }
        let span = cube_width.checked_mul(items_per_unit).ok_or(
            CubeClGraphError::DispatchGridOutOfRange {
                stage,
                element_count,
            },
        )?;
        let total_tiles = element_count.div_ceil(span);
        let launched_cubes = total_tiles.min(max_cubes).max(1);
        let cube_count = u32::try_from(launched_cubes).map_err(|_| {
            CubeClGraphError::DispatchGridOutOfRange {
                stage,
                element_count,
            }
        })?;
        Ok(Self {
            cube_width,
            items_per_unit,
            cube_count,
        })
    }

    pub(super) fn cube_count(self) -> CubeCount {
        CubeCount::Static(self.cube_count, 1, 1)
    }

    pub(super) fn cube_dimension(self) -> CubeDim {
        CubeDim::new_1d(self.cube_width as u32)
    }

    pub(super) const fn entry_count(self) -> usize {
        self.cube_count as usize
    }
}

fn select_tile_shape(
    hardware: &cubecl::ir::HardwareProperties,
) -> Result<(usize, usize), CubeClGraphError> {
    if hardware.plane_size_max <= 1 {
        return Ok((1, SCALAR_ITEMS_PER_UNIT));
    }
    let max_units =
        usize::try_from(hardware.max_units_per_cube.min(hardware.max_cube_dim.0)).unwrap_or(0);
    let max_shared_units = hardware.max_shared_memory_size / size_of::<u64>();
    let unit_limit = max_units
        .min(max_shared_units)
        .min(MAXIMUM_STATUS_CUBE_WIDTH);
    if unit_limit == 0 {
        return Err(insufficient_limits_error());
    }
    Ok((previous_power_of_two(unit_limit), COALESCED_ITEMS_PER_UNIT))
}

fn insufficient_limits_error() -> CubeClGraphError {
    CubeClGraphError::Runtime {
        operation: "status launch geometry query",
        detail: "selected client reports insufficient cube, shared-memory, or grid limits"
            .to_owned(),
    }
}

const fn previous_power_of_two(limit: usize) -> usize {
    1_usize << (usize::BITS - 1 - limit.leading_zeros())
}
