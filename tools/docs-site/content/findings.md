{"title":"Findings","summary":"What building the same network in many engines showed about chips, runtimes and tools, each with where it applies and where to check it."}
---
# Findings

Building one network many times, in different languages and frameworks, and checking every result
against the same reference, shows behavior that a single implementation would hide. This page
lists what we found that is worth knowing beyond this project. Each finding says where it applies
and where you can check it. A finding describes what we observed with the versions pinned in this
repository; it is not a verdict on a tool.

## Chips

### The gfx1151 matrix instructions do not round like a multiply followed by an add

On the gfx1151 GPU (AMD Radeon 8060S), the matrix instructions (WMMA) that multiply BF16 values
and accumulate in FP32 follow AMD's published RDNA3 model: eight chained steps, each a dot product
of two pairs of values, each rounded once to FP32, to nearest with ties to even. That is not IEEE
multiplication and addition one value at a time, so a reference that rounds after every operation
can differ from the chip in the last bits. In a known cancellation case the chip gives -2^-27 in
FP32, as the model predicts. One prediction of the model, for operand pairs split across steps,
does not match the chip; the cause is not known.

Where to check: `spec/decisions/NUMERICS-001.json`, `hardware_characteristic_disclosure`, which
also names the public sources of the model.

### Exact halfway BF16 matrix-multiply ties on gfx1151 can pass a whole-matrix check but fail a row check

With three scalar reference profiles, the BF16 tests for `rust_cubecl` and `rust_burn`
passed every whole-matrix check on `gfx1151`. All CPU BF16 checks passed too. On the GPU,
both engines failed the same two below-head weight-gradient row checks: scenario `1b` (`phase01`)
`blocks.00000001.gate_projection.weight` row 38 and scenario `2b` (`apply04`)
`blocks.00000001.up_projection.weight` row 110. Both failures trace to an exact halfway BF16
rounding tie produced by a strongly cancelled forward BF16 matrix multiply (`up_projection[3, 38]`
at `0xba3e8000` in FP32 and `gate_projection[1, 110]` at `0x39ab8000` in FP32). All three
scalar FP32 reference profiles (`A`, `P` and `F`) landed on the exact midpoint and broke
ties to even, so a single FP32 ULP of hardware matrix-unit accumulation difference tipped the stored
BF16 activation across the midpoint by one BF16 ULP and exceeded the floor-governed row limit.

`TOL-001` includes a fourth preregistered reference profile, `T`, derived purely from
reference arithmetic with zero engine input. Profile `T` follows the canonical binary64 path
(bit-identical to `H2` on the calibrated cases) and applies ties-to-odd strictly at exact binary64
halfway ties on BF16 matrix-multiply output stores (`matrix_multiplication`, `matrix_backward`
input gradient and `dense_forward`); non-GEMM BF16 stores, all FP32-mode computations, canonical
goldens and engine rounding stay unchanged. Regenerating the calibration widens 5 of 14,696
below-head gradient rows (`1a/phase01` gate row 38, `1b/phase01` gate row 38, `2a/apply03` down
row 25 and gate row 148, and `2b/apply04` up row 110) and zero whole-tensor limits or BF16
mismatch-count budgets. On `2a/apply03` down-projection row 25, a pre-existing non-rejected
single-element stress control (`min_nonzero_1.05x`) shifts from `0.3454x` to `0.3255x`, while 6 of
7 controls on that row continue to reject and zero control verdicts flip across all 14,696 rows.

Where to check: `spec/decisions/TOL-001.json` (`legal_variants.T` and
`below_head_gradient_rows.known_limitations`), `canonical-reference/src/kamerton_canonical/diagnostics/gradient_row_calibration.json`,
and `canonical-reference/src/kamerton_canonical/kernels/operators.py`.

## Runtimes

### XLA's CPU runtime flushes subnormal numbers (Julia, Reactant)

On Julia {{fact:tool.julia}}, the Reactant CPU route runs through XLA's CPU runtime, which switches on flush-to-zero and
denormals-are-zero while it computes. The smallest FP32 subnormal, multiplied or divided, gives a
signed zero. Moving and storing values stays exact. This is a property of the runtime,
disclosed for this route; it changes no tolerance and no stored optimizer byte.

Where to check: `spec/decisions/NUMERICS-001.json`, `dtype_route_disclosure`.

### MAX's CPU matrix worker flushes subnormal numbers (Mojo)

Our Mojo engine's CPU route multiplies matrices through MAX's CPU matrix worker, which flushes
subnormal products to zero. The rest of our Mojo engine's CPU path keeps subnormals.

Where to check: `src/mojo/kamerton_mojo/kernels/native_cpu_matrix_storage.mojo`,
`src/mojo/kamerton_mojo/kernels/core/cpu_dispatch.mojo`,
`src/mojo/tests/core/core_conversion_and_projection_edge_tests.mojo`
(`test_should_match_disclosed_ftz_on_matmul_and_preserve_bias_subnormal_when_cpu_runs`), and
`src/mojo/tests/core/core_elementwise_edge_tests.mojo`
(`test_should_preserve_subnormals_when_parallel_cpu_dispatch_executes`).

### Reactant reads its GPU memory settings once, when it is imported (Julia)

Reactant {{fact:tool.reactant}} reads both `XLA_REACTANT_GPU_PREALLOCATE` (upstream default `true`)
and `XLA_REACTANT_GPU_MEM_FRACTION` (upstream default `0.75`, reserving 75% of GPU memory upfront)
when the package is imported and keeps those cached values; changing either variable later has no
effect on XLA. The engine's launch paths (`kamerton-engine-julia`, `bin/reactant.jl`, and
`_reactant_probe_command`) therefore set `XLA_REACTANT_GPU_PREALLOCATE=false` and
`XLA_REACTANT_GPU_MEM_FRACTION=0.25` when unset, before Reactant imports. Exporting either variable
explicitly before launch overrides the default. Before selecting a ROCm client, the engine
validates both cached settings and refuses to proceed if either current environment value differs
from what Reactant read at import.

Where to check: the pinned Reactant {{fact:tool.reactant}}, whose `src/xla/XLA.jl` reads both
variables in the module's `__init__`; `src/julia/Kamerton/bin/kamerton-engine-julia.in`,
`src/julia/Kamerton/bin/reactant.jl`, and `src/julia/Kamerton/src/reactant_backend.jl`
(`_apply_default_reactant_gpu_allocator_environment!` and
`_require_reactant_gpu_allocator_configuration`); and the tests in
`src/julia/Kamerton/test/reactant_host/reactant_backend_tests.jl` and
`src/julia/Kamerton/test/reactant_host/reactant_environment_tests.jl`.

### MAX AsyncRT reserves most of GTT upfront unless its memory-manager percentage is zero (Mojo)

Modular MAX {{fact:tool.max}}'s `AsyncRT` memory manager defaults to reserving 90% of free GPU
memory upfront, which holds most of available GTT on the gfx1151 unified-memory GPU before a model
runs. Setting `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` disables upfront reservation so
allocations happen on demand. Mojo's launch paths (`kamerton-engine-mojo` CLI/session startup and
every engine `DeviceContext` creation through `open_max_gpu_device_context`) set
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` only when unset. Exporting
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` before launch (or setting
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` together with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_CHUNK_PERCENT`) overrides that default.

Where to check: `src/mojo/native/posix_artifacts.c`,
`src/mojo/kamerton_mojo/runner/native/native_paths.mojo`,
`src/mojo/kamerton_mojo/runner/native/native_process.mojo`,
`src/mojo/native/max_gpu_query_transport.c`,
`src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_capability_query.mojo`, and the tests in
`src/mojo/tests/ordinary/ordinary_native_process_tests.mojo`,
`src/mojo/tests/max_gpu/max_gpu_capability_query_tests.mojo`, and
`src/mojo/tests/max_gpu/query/max_gpu_query_transport_tests.c`.

### XLA preallocates GPU memory at client creation and rejects conflicting fraction variables (Python, JAX)

JAX {{fact:tool.jax}}'s XLA PJRT GPU runtime defaults to preallocating 75% of GPU memory when the
device client is created, and `jaxlib` raises a configuration error if both
`XLA_PYTHON_CLIENT_MEM_FRACTION` and `XLA_CLIENT_MEM_FRACTION` are set simultaneously. Importing
`kamerton_jax` calls `apply_default_gpu_memory_environment` before any submodule imports `jax`,
setting `XLA_PYTHON_CLIENT_PREALLOCATE=false` when unset and setting
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` only when neither `XLA_PYTHON_CLIENT_MEM_FRACTION` nor
`XLA_CLIENT_MEM_FRACTION` is set. Exporting any of those three variables explicitly before launch
overrides the default without triggering a dual-key conflict.

Where to check: `src/python/jax/src/kamerton_jax/__init__.py`
(`apply_default_gpu_memory_environment`) and
`src/python/jax/tests/runner/test_gpu_memory_defaults.py`.

### IREE's `DeviceArray.to_host()` raced on host-memory registration on ROCm (Python, IREE)

On the `python_iree` GPU route (observed on IREE 3.13.0, ROCm 10.1.0, gfx1151), IREE's
own device-to-host read, `DeviceArray.to_host()`, raced on its host-memory registration. A process
that read results of device calls could abort with `Memobj map does not have ptr: 0x...` (clr
`device.cpp:362`, `SIGABRT` in `hipHostUnregister`) or fail with
`hipErrorHostMemoryAlreadyRegistered (712)` from IREE's `hip_allocator.c:767`. The engine reads
device results through `read_device_array_to_host` instead: host-mappable buffers map directly, and
device-resident buffers queue a HAL copy into a host-local, device-visible staging buffer, wait on
its fence, and map the staging buffer without calling `DeviceArray.to_host()` or
`import_host_allocation`. On IREE 3.14.0 and ROCm 10.2.0 (re-checked on 8 December 2026: 3,900
direct reads in four separate processes), neither failure reproduced; the engine keeps the staging
readback.

Where to check: `src/python/iree/src/kamerton_iree/_internal/iree_hal_api.py`
(`staging_read_runtime_api`, `_read_via_staging_buffer`, `read_device_array_to_host`),
`src/python/iree/tests/runtime/test_staging_host_read.py`, and `src/python/iree/README.md`.

## Tools

### HIP's headers and the C++ standard library must be included in a fixed order (C++)

In a C++ file compiled without HIP's language mode, HIP's host headers define `__noinline__` as an
empty macro. The GNU C++ standard library (libstdc++ 16 on our machine) spells one of its
attributes `[[__gnu__::__noinline__]]` in `<format>`, so when a HIP header comes first, the
attribute becomes `[[__gnu__::]]` and the file does not compile. `<iostream>` brings in `<format>`
under C++26, so it is affected too. The C++ HIP engine therefore includes `<format>` and
`<iostream>` before any HIP header in the files that use hipBLASLt. Files compiled as HIP are not
affected, because there `__noinline__` is not a macro.

Where to check: the first lines of
`src/cpp/hip/source/backend/matrix_multiplication/hipblaslt_matrix_route.cpp` and
`src/cpp/hip/source/backend/matrix_multiplication/hipblaslt_prepared_product.cpp`, and
`src/cpp/hip/tests/backend/bf16/hip_bf16_provider_tests.cpp`.
