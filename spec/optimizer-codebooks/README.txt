Unsigned second-moment codebook

second-moment-positive-f32-le-u32.hex is the selected zero-free unsigned map.
It deliberately differs from the bitsandbytes 0.49.1 unsigned dynamic map only
at code 0: binary32 0x336c3924 replaces 0x00000000. The other 255 words are exact.
bitsandbytes-0.49.1-signed-f32-le-u32.hex contains the signed first-moment map.

bitsandbytes-0.49.1-unsigned-f32-le-u32.hex contains the unmodified upstream
unsigned table. The optimizer uses second-moment-positive-f32-le-u32.hex.

Each file has 256 lowercase eight-digit binary32 words, one per line with LF.
Encode words as little-endian uint32 values to obtain the 1024-byte payload.
Active unsigned text SHA256: e4be7d5847ba0803396a6f0223d5c7a126fc33aeee94bd389f8595d5d670b5ef
Active unsigned payload SHA256: 284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821
Upstream unsigned text SHA256: 6fd5ed0b6f8938f35b2c3b177a5dff6a55315857718dbd149b9feb5911f5a98b
Upstream unsigned payload SHA256: 305f002cc11278fb769d13b25b9fd0c7c83c8402c40a878fe086f4039fde6398

Encoding uses generic nearest-code quantization with the lower-code tie rule.
A zero block is identified only by its exact positive-zero scale, never by a
table entry. An all-zero block still decodes to zero. Within a positive-scale
block a logical zero reads back as R32(scale * 0x336c3924), except when that
multiplication underflows to zero. Even the smallest normal scale can underflow:
scale 0x00800000 with codes 0 and 1 gives words 0x00000000 and 0x00000003.

Reset coordinates in a positive-scale block inherit this decoded second-moment
prior. Their first adaptive update can be damped by a block-dependent amount;
no percentage bound is promised. Zero-gradient coordinates can stay unchanged,
and weight decay is separate. The hybrid_blockwise_adamw8bit state codec
identifier is dynamic_blockwise_q8_moment_tensors_v1; any other codec
identifier is refused before decoding rather than converted or reinterpreted.
AdamW32 stores FP32 moments directly without this codebook, and
muon_hybrid_blockwise8bit uses its own linear momentum codebook and codec.

Changing a table invalidates dependent optimizer known answers, checkpoints,
phase snapshots and goldens. Each stored artifact binds its own codec identity;
readers refuse mismatched codec identities rather than reinterpreting stored
bytes under another table.
