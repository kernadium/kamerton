# Kamerton

Kamerton implements the same neural-network recipe in several independent engines, so their
correctness and execution costs can be compared on the same work. A readable Python reference
defines the expected computation.

Documentation: [kamerton.kernadium.dev](https://kamerton.kernadium.dev/).
Published by Kernadium.

The model is a residual SwiGLU network. Each block expands its input, uses a learned gate to
control that expanded signal, and adds the result back to the running state. Training uses
RMS normalization and explicit optimizer updates. The source uses descriptive names for these
operations; the mathematical notation appears alongside them where useful.

This is a preview. Results are preliminary, and interfaces may change.
An engine being listed or successfully built does not establish numerical, device, training or
performance qualification. Results apply only to the exact tested route, source, configuration
and machine. Missing evidence is never a passing result.

See [Results](https://kamerton.kernadium.dev/results.html) for the status of the launch preview:
three fixed benchmark points per route on one machine. The full benchmark matrix follows after
the remaining workloads are measured and verified.

## Start with one engine

Run from the repository root. First install the selected native toolchain and the shared
build/test tools: the [install page](tools/docs-site/content/install.md) lists them per family,
with the file that pins each version, and [Tool prerequisites](CONTRIBUTING.md#tool-prerequisites)
says what each is for. `doctor` reports missing or mismatched prerequisites without installing
anything.

```sh
./kamerton list --json
./kamerton doctor --engine rust_educational
./kamerton setup --engine rust_educational
./kamerton build --engine rust_educational
./kamerton test --engine rust_educational
```

`setup` is the explicit dependency-download step. Builds and tests run offline and refuse
missing dependencies. Tests also need the stored answers, a separate download described
below: set `KAMERTON_ANSWERS_ROOT` before `build`. Replace `--engine` with `--family` to select a language family.
For discovery, `./kamerton list --json` lists engine identities, checkout locations and
registered commands. Its `route_scope` describes the checks' CPU/GPU scope, not a complete
backend capability or qualification matrix. Build the [local documentation](tools/docs-site/README.md)
and open `engines.html` in its rendered site for the engine roster and individual command pages;
the Markdown page sources are templates, not the rendered guide.
The [component registry](spec/quality-gates.json) contains the exact native check commands.

After setup and build, the [first-inference walkthrough](tools/docs-site/content/start.md#run-your-first-inference)
runs a small BF16 network through the Rust engine's real `init` and `forward` commands,
then reads its output. It uses untrained weights, not a downloaded model or a qualification test.

Shared tools use an authenticated install outside the checkout. New installs default to
`$XDG_CACHE_HOME/kamerton/tools` (or `$HOME/.cache/kamerton/tools`); set
`KAMERTON_SHARED_TOOLS_ROOT` to an absolute external directory to override placement.
Existing installs made from the current lock files are found again and reused.

What the checks verify, scenario by scenario, and the limits we already know about are listed on
[What is verified, and known limits](tools/docs-site/content/limitations.md). Read it before
reading any result. The benchmark compares forward outputs with the reference after the timing;
training outputs are not compared.

## Install a package

Two parts of the project can be installed without the repository:

- **Python:** `pip install kamerton` installs the readable reference, `import kamerton_canonical`.
  It needs Python 3.14.
- **Rust:** `cargo add kamerton` adds reproducible random numbers, `kamerton::determinism`.

The engines, the benchmarks and the stored answers are only in the repository.

## Run the benchmark

`./kamerton bench run-benchmark` is the primary benchmark command. It runs the library references
and GPU memory pre-check for the selected devices, followed by forward batch 1, forward
batch 16,384, and training under the retry and skip rules recorded in `MEAS-001`.

The benchmark first measures the library references for the selected devices, then runs the engine
points. When it continues an interrupted run, it reuses the verified references from that run.

```sh
# One route:
./kamerton bench run-benchmark \
  --lock /tmp/kamerton-benchmark.lock \
  --state-root build/benchmark/run1 \
  --route dotnet-optimized

# One device group (cpu or gpu, including PyTorch anchors):
./kamerton bench run-benchmark \
  --lock /tmp/kamerton-benchmark.lock \
  --state-root build/benchmark/run1 \
  --device cpu

# All 21 routes, exporting closed public results outside the checkout. The GPU routes need the GPU
# to themselves, so the command runs under a lock on a second file:
export KAMERTON_GPU_AUTHORITY=/tmp/kamerton-gpu.lock
flock --exclusive "$KAMERTON_GPU_AUTHORITY" ./kamerton bench run-benchmark \
  --lock /tmp/kamerton-benchmark.lock \
  --state-root build/benchmark/run1 \
  --output-directory /path/outside/checkout/results-export \
  --machine-class laptop \
  --power-mode performance
```

- **Continue after a stop:** Stop with `Ctrl-C` (`SIGINT`) or `SIGTERM`, then run the same command
  again with the same `--state-root`. Verified library references and completed engine points are
  reused without rerunning them. An attempt that the stop cut off has no result and runs again from
  its start, and the records say so.
  Running again against a different source commit or modified workload plans refuses instead of
  mixing results.
- **Additional flags:** `--route ROUTE` (repeatable), `--device {cpu,gpu}`, `--gpu-device-path`,
  `--gpu-lock`, `--hardware-device`, `--blas-library`, `--output-directory`, `--machine-class`,
  `--power-mode`, `--known-defects-reviewed` (opt-in declaration that curated known defects were
  reviewed; defaults to `not_reviewed`), `--known-defect` (repeatable; requires
  `--known-defects-reviewed`), `--results-commit` (40-character Git SHA-1 commit ID to emit
  portable `hardware-probe-evidence.json` after committing exported results), and `--state-root`.
- **Watch live progress:** Run `./kamerton bench watch --state-root build/benchmark/run1 --jsonl --follow`
  in another terminal, or open the [terminal UI](tools/benchmark-tui/README.md) with
  `PYTHONPATH=tools/benchmark-tui/src .venv/bin/python -m kamerton_benchmark_tui --state-root build/benchmark/run1`.

## Engines

Each engine has a short README covering its setup, build and test commands; see
[spec/engines.json](spec/engines.json) and `./kamerton list --json` for registry status and exact
check commands.

| Family | Engines |
|---|---|
| C++ | [`cpp_hip`](src/cpp/hip/README.md), [`cpp_kokkos`](src/cpp/kokkos/README.md) |
| .NET | [`dotnet_educational`](src/dotnet/Kamerton.Educational/README.md), [`dotnet_optimized`](src/dotnet/Kamerton.Optimized/README.md) |
| Julia | [`julia`](src/julia/Kamerton/README.md) |
| Mojo | [`mojo`](src/mojo/README.md) |
| Python | [`python_iree`](src/python/iree/README.md), [`python_jax`](src/python/jax/README.md), [`python_triton`](src/python/triton/README.md) |
| Rust | [`rust_burn`](src/rust/burn/README.md), [`rust_cubecl`](src/rust/cubecl/README.md), [`rust_educational`](src/rust/educational/README.md), [`rust_optimized`](src/rust/optimized/README.md) |

## Read the documentation

The [local documentation instructions](tools/docs-site/README.md) describe building and previewing
the offline site. It covers the network, number formats, optimizers, learning checks, result
interpretation and engine commands. Interactive examples are explicitly labeled fictional
teaching examples or actual captured reference values, never engine qualification. Key reference
pages in `tools/docs-site/content/` include:

- [Install the tools](tools/docs-site/content/install.md) — per-family prerequisites, pinned versions, and GPU memory defaults
- [Decisions](tools/docs-site/content/decisions.md) — fixed rules for numerics, tolerances, protocol, measurement, and engine structure
- [Findings](tools/docs-site/content/findings.md) — hardware, runtime, and tool observations with exact pinned versions and where to check each one
- [How speed is measured](tools/docs-site/content/measuring-speed.md) — completed-work timing sessions, memory measurement, and energy rules
- [What is verified, and known limits](tools/docs-site/content/limitations.md) — scenario-by-scenario verification scope and known limits
- [Benchmark results](tools/docs-site/content/results.md) — current publication status and how to read diagnostics

Stored conformance answers are distributed separately from source with an archive checksum.
Download `answers-v1.tar.gz` and `answers-v1.tar.gz.sha256` from this repository's release page.
Verify the archive with `sha256sum --check answers-v1.tar.gz.sha256`, then
extract it into a new directory outside the checkout. Set `KAMERTON_ANSWERS_ROOT` to that
directory's absolute path before builds or tests. The archive retains its `docs/evidence/goldens/`
subdirectories; point to the extracted top-level directory, not directly to `v1`.

Without this variable, readers use answers under the source checkout. An explicit empty,
relative, missing or symlinked location refuses; it never silently falls back to another answer
set. Source-owned manifests and calibration registries stay in the checkout. Readers still check
the declared answer sizes, hashes and membership, and .NET builds embed that same selected current
closure. Missing or mismatched answers must refuse rather than invent or regenerate them.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks, naming and test conventions.
`./kamerton bench run-benchmark --help` shows the complete benchmark command, and
`./kamerton bench --help` also lists the standalone diagnostic, export, and learning subcommands.
Optional dataset downloads and training require explicit commands; ordinary builds do neither.

[LICENSE](LICENSE) is the project license, Apache-2.0.
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) lists the code included from other projects and where
each of their license texts is, and [NOTICE](NOTICE) holds the notices those licenses require.
