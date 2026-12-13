# Numerics and stored state

:::guided
Every run spells out its compute, sum, and storage types along with its device and library. Naming a build `fp32` never changes those checked fields.

## BF16 is not an FP32 label

A path cannot claim BF16 storage while keeping FP32 values under a BF16 tag. Live storage checks inspect the real byte size and runtime type, not just the config file. Every path must also disclose how it sums, fuses, widens, or flushes tiny numbers.

```sh
./kamerton bench check-route-attestation --record OBSERVATION --execution REQUESTED --json
```

This checker checks saved logs; it does not run chips. Test files check the checker itself, not what an engine stored on real hardware.

## BF16 arithmetic can discard tiny values

Storing a tiny number in 16 bits does not prove the math keeps it. A BF16 subnormal is smaller than the smallest normal BF16 tick. Flush-to-zero math turns those tiny values straight into zero.

Tiny values behave differently by route on our AMD Radeon 8060S (`gfx1151`) and x86-64 CPU. On the GPU, our JAX route (seen on JAX 0.12.1, ROCm 10.2.0) turns tiny BF16 matrix inputs and results into zero. Our Triton {{fact:tool.triton}} (PyTorch {{fact:tool.pytorch}}, ROCm {{fact:tool.rocm}}) and IREE {{fact:tool.iree}} (ROCm {{fact:tool.rocm}}) routes do the same, while normal values stay intact. Both keep tiny FP32 values. On the same GPU, Julia Reactant kept those tiny products (seen on Julia 1.13.3 with Reactant 0.2.290); that route widens BF16 inputs to FP32 first.

On the CPU, our JAX {{fact:tool.jax}} and IREE {{fact:tool.iree}} routes turn tiny FP32 and BF16 values into zero. Our Julia {{fact:tool.julia}} OpenBLAS BF16 matrix math does the same on this chip, while its FP32 math keeps them. Our Mojo {{fact:tool.mojo}} engine's MAX CPU matrix worker turns tiny FP32 and BF16 products into zero. The rest of our Mojo engine's CPU path keeps them. Routes not named here were not tested for tiny values.

<details>
<summary>Check dates and tool versions.</summary>

- GPU JAX check: 2026-12-08 on JAX 0.12.1 and ROCm 10.2.0.
- GPU Julia check: Julia 1.13.4 with Reactant 0.2.312 also kept tiny values.
- CPU Julia check: OpenBLAS 0.3.30 turned BF16 to zero on this chip. Three other OpenBLAS kernel sets (Haswell, SkylakeX, Zen) kept them. Separately, FP32 adds with beta = 1 kept them too.
- CPU Mojo check: MAX 26.7.0.

</details>

These route disclosures do not prove which matrix instruction runs, prove repeat bits, or clear a full BF16 or 8-bit route. Passing source checks does not verify the math. BF16 graph tests still need their own real math and storage proof on each setup.

## Exact versus numerical checks

Codec tests check exact stored bytes bit for bit. Training 8-bit memories are unpacked and judged by their math rules, not by matching every raw byte. Any missing test stays `no_evidence`. No average, other number type, or vote among engines rescues a failed check.

## Persistence formats

Saved files use the v1 contract. Each header pins its byte count, digests, settings match, and weight version tag. Readers accept only that contract and refuse unrecognized formats. See [optimizers](optimizers.html) for the optional Muon layouts.
:::

:::expert
Requested and resolved execution fields identify compute, accumulation and storage dtypes,
provider, target and device. An engine or profile name containing `fp32` does not override
those authenticated fields.

## BF16 is not an FP32 label

A route cannot earn native BF16 credit by storing FP32 values under a BF16 declaration.
Live storage observations need actual element width and runtime type, not configuration echoes.
Accumulation, contraction, upcasts and FTZ/DAZ behavior must be disclosed for the route.

```sh
./kamerton bench check-route-attestation --record OBSERVATION --execution REQUESTED --json
```

The neutral checker is not a hardware producer. Synthetic controls test the checker;
they do not prove what an engine stored on a real device.

## BF16 arithmetic can discard tiny values

Keeping a value in a 16-bit buffer does not prove that arithmetic preserves it. A BF16
subnormal is a nonzero value smaller than the smallest normal BF16 number; flush-to-zero
arithmetic replaces such a value or result with zero.

Subnormal behavior is disclosed per executed route, with the versions it was seen on, for gfx1151
(AMD Radeon 8060S Graphics) and x86-64 CPU (`spec/decisions/NUMERICS-001.json`,
`observed_route_behavior_disclosure`). On our Triton {{fact:tool.triton}} (PyTorch
{{fact:tool.pytorch}}) route on ROCm {{fact:tool.rocm}}, live GPU probes using raw device-word
uploads and explicit discriminators (`0x0001*0x4300` -> `0x0000`, whose exact product is normal
`0x0080`, alongside `0x0080*0x3F00` -> `0x0000` and `0x0080*0x3F80` -> `0x0080`) observe both
input and result subnormal flushing to positive zero on that tested BF16 `matrix_multiplication`
path while the tested FP32 path preserves subnormals bit-exact
(`test_bfloat16_subnormal_flush_triton.py`). On our JAX {{fact:tool.jax}} route on ROCm
{{fact:tool.rocm}}, the committed forward-projection bitcast check observes
`0x0001*0x3F80` -> `0x0000` and `0x3F80*0x3F80` -> `0x3F80`
(`test_bfloat16_performance_characterization.py`); a separate 2026-12-08 live ROCm probe (seen on
JAX 0.12.1 and jaxlib 0.12.1 with jax-rocm10-plugin 0.12.1.post1, jax-rocm10-pjrt 0.12.1.post1 and
ROCm 10.2.0) across forward, input-gradient and FP32 weight-gradient contractions also observed
`0x0001*0x4300`, `0x8001*0x4300` and `0x0080*0x3F00` flushing to positive zero while preserving
`0x0080*0x3F80` on those tested paths. By contrast, Julia Reactant on the same gfx1151 device
preserved tested subnormal products across forward, input-gradient and FP32 weight-gradient
contractions (seen on Julia 1.13.3 with Reactant 0.2.290); that route widens BF16 operands to FP32
before calling FP32 `dot_general`. Its compiled conversion, arithmetic and `dot_general` probes
preserved the tested FP32 and BF16 subnormals (seen on Julia 1.13.4 with Reactant 0.2.312, ROCm
10.2.0). On our IREE {{fact:tool.iree}} route (`requirements/python_iree-runtime.lock.txt`), live
StableHLO probes asserting the host array's operand bits before the call observe both input and
result subnormal flushing on the tested `rocm_hip` (ROCm {{fact:tool.rocm}}) BF16 `dot_general`
path (to positive zero, while tested FP32 `multiply` and `dot_general` paths preserve subnormals
bit-exact) and on the tested `llvm_cpu` (`--iree-opt-data-tiling`) BF16 `dot_general` and FP32
`multiply`/`dot_general` paths (preserving signed zero on negative FP32 elementwise `multiply` and
returning positive zero on `dot_general`;
`src/python/iree/src/kamerton_iree/kernels/execution_target.py`,
`src/python/iree/tests/runtime/test_subnormal_routes.py`). On x86-64 CPU: our JAX
{{fact:tool.jax}} (XLA CPU) route's tested compiled arithmetic paths exhibit both input and result
subnormal flushing for FP32 and BF16 (treating signed minimum subnormals as equal to zero,
preserving signed zero on negative elementwise `mul`/`div`/`sub`/`a+a`, returning positive zero on
16x16 matrix products, and preserving signed subnormals on copy and FP32-to-BF16 conversion;
`src/python/jax/tests/engine/test_cpu_subnormal_flush.py`); our Julia {{fact:tool.julia}} OpenBLAS
CPU route (`julia / cpu_blas` BF16 `sbgemm_64_`, not Reactant) flushes tested BF16 subnormal inputs
and products to `+0.0f0` where OpenBLAS selects its `Cooperlake` kernel set (as seen on OpenBLAS
0.3.30 on the measured processor, with x86 `MXCSR=0x00001fbb`, FTZ and DAZ off; OpenBLAS source
`sbgemm_kernel_COOPERLAKE` attributes this to AVX-512 BF16 `vdpbf16ps`, read from source rather
than observed at the instruction level) while preserving subnormals in `beta = 1` FP32 accumulator
additions, FP32 `sgemm_`, widened BF16 (`CpuBlasBackend(false)`), and the three tested preserving
kernel sets (`Haswell`, `SkylakeX`, `Zen`; other kernel sets not checked;
`src/julia/Kamerton/test/calibrated/cpu_blas_backend_host_tests.jl`); and on our Mojo
{{fact:tool.mojo}} (`{{fact:tool.mojo_build}}`) route with Modular MAX {{fact:tool.max}},
`cpu_project_biased` through MAX's CPU matrix worker flushes tested FP32 and BF16 subnormal
products (`0x00000001*1.0` and `0x0001*0x3F80` -> `+0`), while bias addition and scalar bias
reduction preserve exact bits and the engine's own parallel CPU dispatch clears worker MXCSR
FTZ/DAZ and preserves subnormals
(`src/mojo/kamerton_mojo/kernels/native_cpu_matrix_storage.mojo`,
`src/mojo/kamerton_mojo/kernels/core/cpu_dispatch.mojo`,
`src/mojo/tests/core/core_conversion_and_projection_edge_tests.mojo`,
`src/mojo/tests/core/core_elementwise_edge_tests.mojo`). These observations are evidence for the
named tested paths, not a claim about a specific hardware instruction or every operation on the
device. Routes not named here were not tested for subnormal flushing.

These route disclosures do not identify an executed matrix instruction, establish repeatability,
or qualify a full graph or Q8 role. Source precision admission is not numerical qualification;
BF16 graph tests still need their own applicable numerical, storage and route evidence. A
source or target change needs evidence for that actual execution, not inherited credit.

## Exact versus numerical checks

Codec known-answer tests check exact stored bits. Training q8 moments are decoded and judged
through their selected numerical law, not by demanding identical training codes.
Missing calibration, elementary-route or other prerequisite evidence remains `no_evidence`.
No global average, another dtype, or agreement among engines rescues a failed role.

## Persistence formats

Public persistence uses the v1 contracts. Descriptors bind payload byte counts, digests,
configuration compatibility and generation lineage. Readers accept only the declared v1
contracts and refuse unrecognized format versions. See [optimizers](optimizers.html) for the
optional Muon state representations.
:::
