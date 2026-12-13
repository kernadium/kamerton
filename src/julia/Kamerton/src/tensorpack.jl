include("tensorpack/tensorpack_types.jl")
include("tensorpack/tensorpack_wire.jl")
include("tensorpack/tensorpack_codec.jl")

"""Serialization extension point for engine and optimizer owners' TensorPack state dumps."""
function dump_state end
