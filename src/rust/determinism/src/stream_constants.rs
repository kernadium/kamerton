//! Frozen PRNG-001 and SCEN-001 numeric stream values.

/// First stream reserved for uniform parameter initialization.
pub const PARAMETER_UNIFORM_STREAM_BASE: u64 = 0x1000_0000_0000_0000;
/// Last stream reserved for uniform parameter initialization.
pub const PARAMETER_UNIFORM_STREAM_MAXIMUM: u64 = PARAMETER_UNIFORM_STREAM_BASE + 300_000_001;
/// First stream reserved for indexed normal parameter initialization.
pub const NORMAL_STREAM_BASE: u64 = 0x1800_0000_0000_0000;
/// Last stream reserved for indexed normal parameter initialization.
pub const NORMAL_STREAM_MAXIMUM: u64 = 0x1800_0008_F0D1_80FF;
/// Base of the sparse immutable input-data stream assignments.
pub const INPUT_STREAM_BASE: u64 = 0x2000_0000_0000_0000;
/// Complete sparse immutable input-data stream assignments.
pub const INPUT_STREAMS: [u64; 4] = [
    INPUT_STREAM_BASE,
    INPUT_STREAM_BASE + 3,
    INPUT_STREAM_BASE + 4,
    INPUT_STREAM_BASE + 6,
];
/// Base of the sparse immutable target stream assignments.
pub const TARGET_STREAM_BASE: u64 = 0x3000_0000_0000_0000;
/// Complete sparse immutable target stream assignments.
pub const TARGET_STREAMS: [u64; 5] = [
    TARGET_STREAM_BASE,
    TARGET_STREAM_BASE + 1,
    TARGET_STREAM_BASE + 3,
    TARGET_STREAM_BASE + 4,
    TARGET_STREAM_BASE + 6,
];
/// First stream reserved for explicit neuron reset.
pub const NEURON_RESET_STREAM_BASE: u64 = 0x4000_0000_0000_0000;
/// Last stream reserved for explicit neuron reset.
pub const NEURON_RESET_STREAM_MAXIMUM: u64 = 0x4FFF_FFFD_2D8C_BCFF;
/// First stream reserved for plan-owned case generation.
pub const CASE_GENERATION_STREAM_BASE: u64 = 0x5000_0000_0000_0000;
/// Last stream reserved for the current plan-owned case generation set.
pub const CASE_GENERATION_STREAM_MAXIMUM: u64 = CASE_GENERATION_STREAM_BASE + 6;
/// Largest valid lane in one four-word Philox block.
pub const MAXIMUM_LANE: u8 = 3;
