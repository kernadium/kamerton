# Contract data: OPT-STATE-001 deliberately differs from bitsandbytes at unsigned code 0.
# The consuming codec authenticates all 1024 little-endian bytes of each immutable table.
# These words are retained format constants, not a rational or runtime regeneration.

# Signed zero is code 127; unsigned code 0 is positive, with all-zero blocks at scale +0.
include("optimizer_q8_signed_codebook.jl")
include("optimizer_q8_unsigned_codebook.jl")
include("optimizer_q8_codebook_authentication.jl")
include("optimizer_q8_block_codec.jl")
