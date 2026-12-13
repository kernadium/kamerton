"""Closed neuron reset bounds, arithmetic constants and event identities."""

from kamerton_mojo.optimizer.state_support.state_factory import _Q8_BLOCK_SIZE


comptime _MAXIMUM_NEURON_RESET_GENERATION = UInt32(30023997)


comptime _MAXIMUM_MEMBER_BYTE_COUNT = UInt64(16 * 1024 * 1024)


comptime _FP32_EXPONENT_MASK = UInt32(0x7F800000)


comptime _FP32_POSITIVE_ONE_BITS = UInt32(0x3F800000)


# Contract: OPT-STATE-001 /normative_value/codec_format_layer_all_producers_and_consumers/block_layout.
# Reset parameter writes follow the same 256-element moment-storage blocks as
# the q8 scales; derived so the two cannot diverge.
comptime _RESET_BLOCK_SIZE = _Q8_BLOCK_SIZE


comptime _RESET_EVENT_SCHEMA = "kamerton.neuron-reset-event/v1"


comptime _RESET_SLICE_DOMAIN = "kamerton.neuron-reset-slice/v1"
