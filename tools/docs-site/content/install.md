{"title":"Install the tools","summary":"What each language family needs before setup, where its exact versions are pinned, and how to check them."}
---
# Install the tools

Kamerton runs on Linux x86-64. You install a language's own toolchain yourself; the project then
downloads everything else it needs in one explicit step. Nothing is downloaded during a build or
a test.

## Only the packages

`pip install kamerton` installs the readable reference in Python (`import kamerton_canonical`,
Python 3.14). `cargo add kamerton` adds reproducible random numbers in Rust
(`kamerton::determinism`). They need nothing else from this page. The engines are built from the
repository, as described below.

## The three steps

On a CPU-only machine without ROCm, jump straight to
[CPU-only commands by engine](#cpu-only-commands-by-engine) so you select only CPU engines
and `--route cpu` (the family-wide Rust example below includes GPU engines that require ROCm and
Tracel LLVM).

```sh
./kamerton doctor --family rust     # what is missing or has the wrong version; installs nothing
./kamerton setup --family rust      # downloads the locked project dependencies
./kamerton build --family rust      # offline from here on
./kamerton test --family rust
```

Replace `rust` with the family you want. `doctor` names every missing or mismatched tool. Install
it, run `doctor` again, then `setup`. Before `build`, download the
[stored answers](#stored-answers) and set `KAMERTON_ANSWERS_ROOT`; without them the tests fail.

## What every family needs

Python, at the version in `.python-version` ({{fact:tool.python}}), with `git`, `java`, `node` and `npm`.
They run the shared checks: source identity, the duplicate-code scanner and the JavaScript tests.

## What each family needs

| Family | Install yourself | Version requirement pinned in |
|---|---|---|
| .NET | .NET SDK {{fact:tool.dotnet_sdk}} (`setup` downloads the pinned CSharpier package when absent from the offline folder and verifies its size and SHA-256 against `spec/dependency-obligations.json` `dotnet_tools`). If you unpacked the SDK from a tarball outside `/usr/share/dotnet`, put that folder's path in the file `/etc/dotnet/install_location`; otherwise the built .NET engines cannot find the .NET runtime (`./kamerton` does not pass `DOTNET_ROOT` on) | `global.json`, `.config/dotnet-tools.json`, `spec/dependency-obligations.json` |
| Rust | `rustup`; it installs Rust {{fact:tool.rust}} with `clippy`, `rustfmt` and the WebAssembly target. Ordinary `setup` uses `$HOME/.cargo` and `$HOME/.rustup` when `CARGO_HOME` and `RUSTUP_HOME` are unset (release coverage still requires explicit paths). Also `node` {{fact:tool.node}} and a working headless Chromium or Chrome satisfying {{fact:tool.chromium}} for WebAssembly checks (`doctor` requires a browser for `rust_educational` and `rust_optimized`, searching `chromium-browser`, `chromium`, `chrome-headless-shell` and `google-chrome`, or the explicit `KAMERTON_CHROMIUM_BIN` path) | `src/rust/rust-toolchain.toml`, `spec/quality-gates.json` |
| Python | nothing beyond the shared tools; `setup` installs JAX, IREE and Triton | `.python-version` and the lock files in `requirements/` |
| Julia | Julia {{fact:tool.julia}} | `src/julia/Kamerton/Project.toml` |
| C++ | CMake {{fact:tool.cmake_minimum}} or newer, Ninja, the ROCm compiler, host `clang-format` and `clang-tidy` {{fact:tool.clang_tidy_host}}, and ROCm's own `clang-tidy` {{fact:tool.clang_tidy_rocm}}; for Kokkos, install Kokkos {{fact:tool.kokkos}} and Kokkos Kernels {{fact:tool.kokkos_kernels}} as described below | `src/cpp/hip/CMakeLists.txt`, `src/cpp/kokkos/CMakeLists.txt`, `spec/quality-gates.json` |
| Mojo | Mojo {{fact:tool.mojo}} (`{{fact:tool.mojo_build}}`) and Modular MAX {{fact:tool.max}}, `make`, a C compiler, `rustup` (to build the canonical JSON FFI shim in `src/rust/ryu-js-ffi`) and the `mblack` formatter | `src/mojo/Makefile`, `spec/quality-gates.json` |

For a clean standalone Triton setup, install CPython 3.14.10 and ROCm 10.2.0, set `ROCM_PATH`
to that ROCm installation, then run from the checkout:

```sh
./kamerton setup --engine python_triton
```

Setup creates the package folder, builds and authenticates the ROCm meta-wheel, then installs the
locked Triton runtime from that folder without using a package index.

`./kamerton doctor --json` prints, per family, the required version, the explicit requirement predicate, the observed version, the file that pins it, any missing tool and the telemetry setting. `./kamerton list --json` prints each engine's exact build and test commands.

### Native tool locations

Use the same settings for setup, build and test. These settings select existing installations;
they do not install the tools or change their pinned versions.

| Tool | Default or standard install prefix | Setting for another location |
|---|---|---|
| ROCm SDK | `/opt/rocm` | Set `ROCM_PATH` to the absolute SDK directory. C++ uses the SDK's compiler and tools from this directory; use a fresh CMake build directory when switching SDKs. |
| HIP Kokkos and Kokkos Kernels | `/opt/kokkos-{{fact:tool.kokkos}}-hip` (holding both Kokkos {{fact:tool.kokkos}} and Kokkos Kernels {{fact:tool.kokkos_kernels}}) for the release verification install | For ordinary C++ builds, explicitly export one absolute install prefix each in `Kokkos_ROOT` and `KokkosKernels_ROOT` for the installed Kokkos {{fact:tool.kokkos}} and Kokkos Kernels {{fact:tool.kokkos_kernels}} pair (both may name the same prefix if installed together). |
| Tracel LLVM installed data | `/opt/tracel-llvm-data` | Set `KAMERTON_LLVM_DATA_HOME` to the absolute data root for ordinary native CubeCL/Burn builds. The build sets `XDG_DATA_HOME` for Cargo; an existing value must agree. |
| Tracel LLVM archive and checksum cache | `/opt/tracel-llvm-cache` | Set `KAMERTON_LLVM_BUNDLE_CACHE` to the absolute cache directory. The same pinned archive, checksum file and installed tree are still required. |

Release coverage uses its separately pinned SDK and package locations. A local override is not
a substitute for those inputs. For native CubeCL/Burn builds and GPU execution, put the selected
SDK's `bin` on `PATH` so Cargo and the runtime select its `hipconfig`. Standalone GPU execution
also requires an explicit `ROCM_PATH`. JAX and PyTorch load the GPU libraries provided by their
configured runtime packages; changing the SDK path alone does not replace those libraries.

#### Where CMake finds Kokkos

For the default C++ Kokkos build, install a matching **HIP-enabled Kokkos {{fact:tool.kokkos}} and
Kokkos Kernels {{fact:tool.kokkos_kernels}} pair**: Kokkos {{fact:tool.kokkos}} built for `gfx1151`
and Kokkos Kernels {{fact:tool.kokkos_kernels}} built against that Kokkos. Before building, export
one absolute install prefix for each (replace these examples with your actual folders):

```sh
export Kokkos_ROOT=/path/to/kokkos-hip
export KokkosKernels_ROOT=/path/to/kokkos-kernels-hip
```

For a separate native CMake build with `KAMERTON_KOKKOS_EXECUTION_SPACE=OpenMP`, install a
matching **OpenMP Kokkos {{fact:tool.kokkos}} and Kokkos Kernels {{fact:tool.kokkos_kernels}} pair**
without HIP (Kokkos {{fact:tool.kokkos}} with OpenMP enabled and Kokkos Kernels
{{fact:tool.kokkos_kernels}} built against it) and give CMake these prefixes instead:

```sh
export KAMERTON_KOKKOS_OPENMP_ROOT=/path/to/kokkos-openmp
export KAMERTON_KOKKOS_KERNELS_OPENMP_ROOT=/path/to/kokkos-kernels-openmp
```

The OpenMP settings take precedence for that configuration. If unset, CMake uses its normal
package search; a HIP-enabled Kokkos is not a substitute. Use a separate build folder for
each execution space.

## Using another tool version (non-release)

By default, `./kamerton` stops whenever an installed tool does not match its required version.
Release verification (`./kamerton check --full`) always enforces exact tool versions and refuses
any mismatch override.

For local non-release testing on another installed version, pass `--allow-tool-version-mismatch` to
`doctor`, `setup`, `build`, `test` or non-release `check`. The switch warns clearly, records the
exact observed tool versions in every result, marks the results explicitly as not release evidence
(`release_evidence: false`) and continues. Recording exact versions never restores release
eligibility, and missing tools or missing environment variables still stop the run.

Every run records exact observed tool versions; switching between two versions that both satisfy a
range or series requirement (for example, another Python {{fact:tool.python}} patch or another
Chromium release satisfying {{fact:tool.chromium}}) still invalidates and reruns the affected
checks.

Four language-own pin files also stop their native tools independently of `./kamerton`. To test a
different local version of those languages (non-release only; revert any local file edits before
committing or running release verification):

- **.NET (`global.json`):** `global.json` pins `"version": "{{fact:tool.dotnet_sdk}}"` with `"rollForward": "disable"` and `"allowPrerelease": false`. The `dotnet` CLI has no environment variable to bypass `global.json`; edit `global.json` locally to set `"version"` to your SDK version (or change `"rollForward"`, e.g. to `"latestFeature"`, and `"allowPrerelease": true` for previews).
- **Julia (`Project.toml`):** `[compat]` pins `julia = "={{fact:tool.julia}}"` in `src/julia/Kamerton/Project.toml`, `src/julia/Kamerton/environments/reactant/Project.toml` and `src/julia/Kamerton/environments/quality/Project.toml`. Update the `[compat] julia` entries locally to match your installed Julia version (or widen them to your target minor series).
- **Rust (`src/rust/rust-toolchain.toml`):** For standalone Cargo/rustc commands inside `src/rust`, override `channel = "{{fact:tool.rust}}"` without editing the file by passing `cargo +<toolchain>` or setting `RUSTUP_TOOLCHAIN=<toolchain>`. Because registered `./kamerton` commands invoke `cargo +{{fact:tool.rust}}` explicitly and check alignment against `src/rust/rust-toolchain.toml`, running `./kamerton` itself on another toolchain requires locally updating `channel` in `src/rust/rust-toolchain.toml` and the matching `+version` arguments in `spec/quality-gates.json`.
- **Mojo (`src/mojo/Makefile`):** `EXPECTED_MOJO_VERSION := Mojo {{fact:tool.mojo}} ({{fact:tool.mojo_build}})` and `EXPECTED_MAX_VERSION := {{fact:tool.max}}` guard the `verify-toolchain` and `verify-max-toolchain` targets. For standalone Make invocations, override both `:=` variables on the command line without editing the file: `make -f src/mojo/Makefile EXPECTED_MOJO_VERSION="$(mojo --version)" EXPECTED_MAX_VERSION="<version>" <target>`. For `./kamerton`, update those two assignments locally in `src/mojo/Makefile`.

### Container definitions (CPU only)

To prepare a clean CPU-only host environment with pinned native toolchains and telemetry opt-out
switches set (without baking any repository files or caches into the image), see the container
definition files in `containers/`: `containers/fedora-45-cpu.Containerfile` (Fedora 45, using
Fedora's native `chromium` package) and `containers/ubuntu-24.04-cpu.Containerfile` (Ubuntu 24.04).
Building containers/ubuntu-24.04-cpu.Containerfile downloads Google Chrome stable from Google's
signed apt repository under Google's Chrome Terms of Service. Automated checks verify the
Containerfile toolchain pins, Rust components and targets, Chromium/Chrome floor and policy,
telemetry switches, download integrity rules, and absence of repository files against the repository
pin files above; distro compiler packages follow the base OS image.

## CPU-only commands by engine

On a CPU-only machine without ROCm, select each engine explicitly and pass `--route cpu` for mixed
engines (`rust_burn`, `python_jax`, `python_iree`, `julia`, `mojo`). The four GPU-only engines
(`python_triton`, `rust_cubecl`, `cpp_hip`, `cpp_kokkos`) require an AMD GPU and ROCm and are
omitted from CPU-only runs.

Run this preparation block first in your shell (and re-export the environment variables in any new
shell before running later engine blocks). It sets the toolchain telemetry opt-out switches before
the first setup command, downloads and verifies the [stored answers](#stored-answers) archive, and
exports the canonical `KAMERTON_ANSWERS_ROOT` path (`cd -P` resolves symlinked `$HOME` paths,
which Kamerton refuses):

```sh
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true
export DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true
export DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
export ORT_DISABLE_TELEMETRY=1
export JULIA_PKG_SERVER=""
export MODULAR_TELEMETRY_ENABLED=false
export MAX_SERVE_DISABLE_TELEMETRY=1
(
  set -eu
  answers_dl=$(mktemp -d)
  trap 'rm -rf "$answers_dl"' EXIT
  curl -fsSL https://github.com/kernadium/kamerton/releases/download/v0.1.0/answers-v1.tar.gz -o "$answers_dl/answers-v1.tar.gz"
  curl -fsSL https://github.com/kernadium/kamerton/releases/download/v0.1.0/answers-v1.tar.gz.sha256 -o "$answers_dl/answers-v1.tar.gz.sha256"
  (cd "$answers_dl" && sha256sum --check answers-v1.tar.gz.sha256)
  mkdir -p "$HOME/kamerton-answers"
  tar -xzf "$answers_dl/answers-v1.tar.gz" -C "$HOME/kamerton-answers"
)
export KAMERTON_ANSWERS_ROOT="$(cd -P "$HOME/kamerton-answers" && pwd)"
```

For `rust_burn`, `julia`, and `mojo`, pass `--standalone-cpu-build` to the small CPU benchmark
command so the benchmark harness uses the standalone CPU recipe rather than demanding a ROCm SDK.

### `dotnet_educational`

```sh
./kamerton doctor --engine dotnet_educational
./kamerton setup --engine dotnet_educational
./kamerton build --engine dotnet_educational
./kamerton test --engine dotnet_educational
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-dotnet_educational.XXXXXX)
  ./kamerton bench run-routes \
    --route dotnet-educational \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `dotnet_optimized`

```sh
./kamerton doctor --engine dotnet_optimized
./kamerton setup --engine dotnet_optimized
./kamerton build --engine dotnet_optimized
./kamerton test --engine dotnet_optimized
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-dotnet_optimized.XXXXXX)
  ./kamerton bench run-routes \
    --route dotnet-optimized \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `rust_educational`

```sh
./kamerton doctor --engine rust_educational
./kamerton setup --engine rust_educational
./kamerton build --engine rust_educational
./kamerton test --engine rust_educational
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-rust_educational.XXXXXX)
  ./kamerton bench run-routes \
    --route rust-educational \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `rust_optimized`

```sh
./kamerton doctor --engine rust_optimized
./kamerton setup --engine rust_optimized
./kamerton build --engine rust_optimized
./kamerton test --engine rust_optimized
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-rust_optimized.XXXXXX)
  ./kamerton bench run-routes \
    --route rust-optimized-portable \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `rust_burn`

```sh
./kamerton doctor --engine rust_burn --route cpu
./kamerton setup --engine rust_burn --route cpu
./kamerton build --engine rust_burn --route cpu
./kamerton test --engine rust_burn --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-rust_burn.XXXXXX)
  ./kamerton bench run-routes \
    --route rust-burn-cpu \
    --standalone-cpu-build \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `python_jax`

```sh
./kamerton doctor --engine python_jax --route cpu
./kamerton setup --engine python_jax --route cpu
./kamerton build --engine python_jax --route cpu
./kamerton test --engine python_jax --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-python_jax.XXXXXX)
  ./kamerton bench run-routes \
    --route python-jax-cpu \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `python_iree`

```sh
./kamerton doctor --engine python_iree --route cpu
./kamerton setup --engine python_iree --route cpu
./kamerton build --engine python_iree --route cpu
./kamerton test --engine python_iree --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-python_iree.XXXXXX)
  ./kamerton bench run-routes \
    --route python-iree-cpu \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `julia`

```sh
./kamerton doctor --engine julia --route cpu
./kamerton setup --engine julia --route cpu
./kamerton build --engine julia --route cpu
./kamerton test --engine julia --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-julia.XXXXXX)
  ./kamerton bench run-routes \
    --route julia-cpu \
    --route julia-reactant-cpu \
    --standalone-cpu-build \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `mojo`

For `--route cpu`, `spec/quality-gates.json` accepts host `cc` satisfying
`{{fact:tool.mojo_cc_cpu}}`; the mixed (GPU + CPU) route requires `{{fact:tool.mojo_cc}}`.

```sh
./kamerton doctor --engine mojo --route cpu
./kamerton setup --engine mojo --route cpu
./kamerton build --engine mojo --route cpu
./kamerton test --engine mojo --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-mojo.XXXXXX)
  ./kamerton bench run-routes \
    --route mojo-cpu \
    --standalone-cpu-build \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

### `python_pytorch` (unranked comparison)

The unranked PyTorch eager comparison shares the locked `python_triton` runtime environment. Its
setup builds a small ROCm helper wheel, also on a CPU-only machine, and that build requires exactly
CPython 3.14.10 with pip 26.3; the container definition files above show one way to install it.

```sh
./kamerton doctor --engine python_triton --route cpu
./kamerton setup --engine python_triton --route cpu
```

```sh
(
  set -eu
  mkdir -p build/benchmark
  workspace=$(mktemp -d build/benchmark/cpu-smoke-pytorch.XXXXXX)
  ./kamerton bench run-routes \
    --route pytorch_cpu_bf16 \
    --workload-profile benchmarks/profiles/network-1-batch16.json \
    --lock "$(pwd -P)/build/benchmark/cpu-smoke.lock" \
    --tuning-store "$(pwd -P)/$workspace/tuning" \
    --state-root "$workspace/state" \
    --json
)
```

## GPU engines

The GPU routes need an AMD GPU and ROCm. See [native tool locations](#native-tool-locations) to
select your SDK. Running a CPU route needs no GPU. Neither C++ engine
(`cpp_hip`, `cpp_kokkos`) has a CPU execution route, and C++ host builds and unit tests
compile with the ROCm compiler. Which engines have which routes is listed in
[what is verified, and known limits](limitations.html).

On `gfx1151`, the Reactant ROCm route of `julia` (pinned to `Reactant.jl` {{fact:tool.reactant}} with prebuilt
`Reactant_jll` {{fact:tool.reactant_jll}} in `src/julia/Kamerton/environments/reactant/Manifest.toml`)
runs XLA with autotuning switched off because the prebuilt `Reactant_jll` library carries no device
code objects for that chip (see `src/julia/Kamerton/src/reactant_backend.jl` and
[known limits](limitations.html#routes-and-devices)). On chips supported by the prebuilt library,
XLA autotuning stays on.

### GPU memory defaults

Several GPU runtimes reserve most of free GPU memory upfront when a process initializes a device
client. On unified-memory GPUs and shared workstations, upfront reservation inflates reported
resident GPU memory and can block other GPU processes from starting. In standalone runs, each
engine's launch path therefore disables upfront preallocation (and caps XLA's memory fraction) only
when the caller has not already set the corresponding environment variable, so every engine
allocates on demand by default while honoring explicit user overrides. In measured benchmark runs,
the neutral harness unconditionally sets and enforces `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
`XLA_REACTANT_GPU_PREALLOCATE=false` and refuses an XLA GPU cell without both. CPU-only engines
({{fact:kp.cpu_only_engine_list}}) allocate host memory only.

| Engine | Default GPU memory setting | Why | How to override |
|---|---|---|---|
| `mojo` | `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` (set when unset on CLI/session startup and engine `DeviceContext` creation) | Modular MAX {{fact:tool.max}} `AsyncRT` otherwise reserves 90% of free GPU memory upfront. | Export `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` before launch, or set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_CHUNK_PERCENT`. |
| `python_jax` | `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` (set on `kamerton_jax` import when unset; the fraction default is skipped if `XLA_CLIENT_MEM_FRACTION` is set) | JAX {{fact:tool.jax}} XLA PJRT otherwise preallocates 75% of GPU memory at client creation, and setting both fraction variables triggers a `jaxlib` configuration conflict. | Export `XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_PYTHON_CLIENT_MEM_FRACTION`, or `XLA_CLIENT_MEM_FRACTION` before launch (optional `XLA_PYTHON_CLIENT_ALLOCATOR=platform`). |
| `julia` (Reactant ROCm) | `XLA_REACTANT_GPU_PREALLOCATE=false` and `XLA_REACTANT_GPU_MEM_FRACTION=0.25` (set when unset by `kamerton-engine-julia`, `bin/reactant.jl`, and `_reactant_probe_command` before Reactant imports) | Reactant {{fact:tool.reactant}} XLA otherwise preallocates 75% of GPU memory upfront and caches both settings once at package import, so later changes have no effect. | Export `XLA_REACTANT_GPU_PREALLOCATE` or `XLA_REACTANT_GPU_MEM_FRACTION` before launch. |
| `cpp_hip` | None (direct on-demand `hipMalloc` and `hipFree`, with on-demand `hipBLASLt` workspace) | No upfront runtime pool exists to reserve unused device memory. | No environment override needed. |
| `cpp_kokkos` | None (Kokkos `HIPSpace` direct on-demand `hipMalloc` and `hipFree` with small per-instance scratch) | No upfront runtime pool exists to reserve unused device memory. | No environment override needed. |
| `python_iree` | None (IREE HIP HAL on-demand allocation through its HIP async memory pool; JAX export uses `XLA_PYTHON_CLIENT_PREALLOCATE=false`) | Buffers are allocated on demand rather than preallocated upfront at startup. | Pass `--hip_async_allocations=false` to disable HIP memory-pool retention if needed. |
| `python_triton` | None (PyTorch {{fact:tool.pytorch}} `HIPCachingAllocator` allocates on demand and caches freed blocks until process exit) | PyTorch does not preallocate GPU memory upfront. | Export `PYTORCH_HIP_ALLOC_CONF` (for example `expandable_segments:True,max_split_size_mb:128`) before launch for standalone runs. It does not apply in benchmark runs because the benchmark environment unsets allocator environment variables. |
| `rust_burn`, `rust_cubecl` | None (CubeCL HIP synchronous on-demand `hipMalloc` with `MemoryConfiguration::Adaptive` pages) | No upfront runtime pool is reserved at startup. | No environment variable is provided; `MemoryConfiguration::ExclusivePages` is selectable through the Rust API. |

See [memory measurement](measuring-speed.html#memory-measurement) for how steady-step memory is
measured during benchmarks and [runtime findings](findings.html#runtimes) for the underlying
runtime behaviors and source locations.

## Stored answers

The reference answers the checks compare against are a separate download with a checksum. Download
and verify the archive, unpack it into a new folder outside the repository, and export its canonical
path (`cd -P` avoids symlinked `$HOME` paths):

```sh
(
  set -eu
  answers_dl=$(mktemp -d)
  trap 'rm -rf "$answers_dl"' EXIT
  curl -fsSL https://github.com/kernadium/kamerton/releases/download/v0.1.0/answers-v1.tar.gz -o "$answers_dl/answers-v1.tar.gz"
  curl -fsSL https://github.com/kernadium/kamerton/releases/download/v0.1.0/answers-v1.tar.gz.sha256 -o "$answers_dl/answers-v1.tar.gz.sha256"
  (cd "$answers_dl" && sha256sum --check answers-v1.tar.gz.sha256)
  mkdir -p "$HOME/kamerton-answers"
  tar -xzf "$answers_dl/answers-v1.tar.gz" -C "$HOME/kamerton-answers"
)
export KAMERTON_ANSWERS_ROOT="$(cd -P "$HOME/kamerton-answers" && pwd)"
```

A missing or changed answer file is refused. It is never regenerated or replaced silently.

## Telemetry

`doctor` reports each family's telemetry switch. Set `DOTNET_CLI_TELEMETRY_OPTOUT=1`,
`DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true` and `ORT_DISABLE_TELEMETRY=1` in your shell:
`./kamerton` does not set those .NET and ONNX Runtime switches itself and only passes your shell's
values through (`tools/quality/src/kamerton_build/process_environment.py`). For native commands run
under `./kamerton`, `./kamerton` sets `DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true` itself (set
it in your shell too for standalone `dotnet` invocations) and unconditionally forces both Modular
switches (`MODULAR_TELEMETRY_ENABLED=false` and `MAX_SERVE_DISABLE_TELEMETRY=1`); for standalone
Mojo and MAX invocations outside `./kamerton` (and in container definitions), set those same
switches (`MODULAR_TELEMETRY_ENABLED=false` and `MAX_SERVE_DISABLE_TELEMETRY=1`). Builds
and tests of the Julia family run with `JULIA_PKG_OFFLINE=true`. During `setup`, Julia's package
manager tells the package server its Julia version, platform and whether it runs under a CI service;
set `JULIA_PKG_SERVER=""` in your shell (`./kamerton` passes it through) to download from the
original sources instead, without a package server.
