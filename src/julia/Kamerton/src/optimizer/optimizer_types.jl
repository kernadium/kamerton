const _OPTIMIZER_STATE_CONTRACT_ID = "kamerton:optimizer_state:1.0"
const _NEURON_RESET_LEDGER_SCHEMA = "kamerton.neuron-reset-generation-ledger/v1"
const _NEURON_RESET_EVENT_SCHEMA = "kamerton.neuron-reset-event/v1"
const _MAXIMUM_NEURON_RESET_GENERATION = UInt32(30_023_997)
# contract: OPT-STATE-001 block_layout.block_size, a versioned optimizer-state constant
# (one q8 scale per 256 elements), not a hardware tuning value.
const _OPTIMIZER_Q8_BLOCK_SIZE = 256
const _OPTIMIZER_Q8_ELEMENT_THRESHOLD = UInt64(4096)
const _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT = UInt64(16 * 1024 * 1024)

include("host/optimizer_host_state_types.jl")
include("reset/optimizer_reset_ledger_types.jl")
include("checkpoint/optimizer_checkpoint_types.jl")
include("step/optimizer_step_request_types.jl")
include("state/optimizer_payload_bytes.jl")
