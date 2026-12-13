# Pinned LLVM build prerequisite

rust_cubecl's dev-only CPU runtime and the normal rust_cubecl/rust_burn HIP compiler closure use
`tracel-llvm-bundler` **23.1.0-4** through `cubecl-llvm` 0.11.4.
The pinned HIP runtime's library default is LLVM AMDGPU. Read: stable
`cubecl-llvm` 0.11.4 maps `BFloat16Type` to LLVM `BF16Type`.
This source inspection does not qualify an alternate LLVM execution route.
rust_cubecl `hip` and rust_burn `rocm` independently retain
the documented upstream `cpp` feature: explicit HIP C++/HIPRTC,
not a dtype/storage/fusion workaround or runtime fallback. Route records bind
requested compiler and the actual public `HipBackend::default()` used by JIT.
Both upstream compiler implementations always compile, so LLVM remains this
normal shipping build prerequisite. rust_cubecl CPU is development/test-only; rust_burn CPU is Flex.
C++ compiler selection alone does not qualify BF16: SDK operand types and rocWMMA
`PackTraits` compatibility must hold for the actual selected versions. In particular,
`__hip_bfloat16` and `hip_bfloat16` are distinct types;
no compatibility result for one version establishes another version's behavior.
rust_cubecl needs its own selected-route evidence. The separate manual-MMA experiment
retains three failed exact gradient witnesses and is not the selected strategy. That
scoped failure is not a stable-stack verdict; no qualification of that alternative is implied.
Pinned CPP also runs InstCombine and emits explicit `fma`/`__hfma`; HIPRTC uses
`-O3` with no explicit no-contraction/denormal-mode option. Source disclosure is
not executed contraction/subnormal/two-run qualification or a no-FMA claim.
Frontend multiply/add operations or absent frontend `AllowContraction` cannot
certify the executed no-contraction form. rust_cubecl requires same-route exact
repeatability and its registered numerical and subnormal obligations, not
canonical no-FMA instruction bits. Source disclosure is not executed-IR proof.
Cargo's `--offline` flag alone does not govern the bundler's independent HTTP
client. Both rust_cubecl and rust_burn enable the upstream `xtask` feature in the
**host build-dependency** graph: its installation build script
returns before fetching, extracting, or trusting an installation sentinel.
The ordinary `cubecl-llvm` build still compiles its wrappers and links the local
LLVM libraries through the upstream `llvm_sys::link()` implementation.

The retained prerequisite is Linux x86-64 only. A different host
requires separately retained and reviewed bundle identities, not an inferred
substitution. Missing or modified prerequisites fail the build; there is no
network fallback. Wasm's empty rust_cubecl library does not require LLVM installation.

The stable lowering inspection uses the upstream
[`cubecl-llvm` crate archive](https://static.crates.io/crates/cubecl-llvm/cubecl-llvm-0.11.4.crate),
version 0.11.4: 142,584 bytes, SHA-256
`b90d4056b3b4829f4c4830b35a4deb045728535ab5c757a2d7c77fa195f322b9`,
retained in the Cargo cache and authenticated by `src/rust/Cargo.lock`.
Its `src/shared/to_llvm/ty.rs` is 6,024 bytes, SHA-256
`c3a6eb8a8a10c038a3f9cf7f963106b8ec58a39b992e9e0e262fabf6f0b0a913`.
This is dependency-source evidence, not governing authority or runtime qualification.

## Exact retained identities

Upstream archive: Tracel LLVM release `v23.1.0-4`. The sidecar records creation at 2026-10-19T16:10:06Z, platform
`linux-x64`, LLVM `23.1.0`, release number `4`.

| Artifact | SHA-256 |
| --- | --- |
| [`linux-x64.tar.xz`](https://github.com/tracel-ai/tracel-llvm/releases/download/v23.1.0-4/linux-x64.tar.xz), 45,439,652 bytes | `c394bb1b10ac785f16d3d92d688a9343ba869f720e9cf9ca3f1abf2f401f165f` |
| [`linux-x64.checksums.json`](https://github.com/tracel-ai/tracel-llvm/releases/download/v23.1.0-4/linux-x64.checksums.json), 297 bytes | `57780b96c702d2ac595c52da61961549450648b8d18f5b81b7a1d06afa83682d` |
| Upstream defined extracted regular-file content set | `d1b44f818d17fd882d938a625017b31234fc8b726c190b2a5c324e2be3551bbf` |
| Same content plus upstream's empty `.tracel-llvm-installed` file | `88ce4c85783ee1e0e7e27ecdde0d6487f875ccff3922717ad081ef4d928ed383` |

The build uses upstream's `sha256_file_hex` and `sha256_tree_content_hex`, not a
replacement digest implementation. Upstream checks the extracted content
**before** creating its empty sentinel. Both exact tree identities are pinned;
an existing sentinel must be empty and is included in the second identity.
No sentinel, asserted sidecar value, or successful `llvm-config` query alone
authenticates the prefix. The archive and sidecar are also independently checked.

## Bootstrap without network access

Provision the two exact retained files from an approved local artifact store to
an explicit absolute `KAMERTON_LLVM_BUNDLE_CACHE` directory, under these names:

- `tracel-llvm-23.1.0-4-linux-x64.tar.xz`
- `tracel-llvm-23.1.0-4-linux-x64.checksums.json`

Check both file hashes against the table **before** extracting. Extract the
archive using `tar -xJf <exact-local-archive> -C <new-empty-prefix>`; do not
overwrite an existing prefix. The upstream prefix is
`<XDG_DATA_HOME>/tracel/tracel-llvm-23.1.0-4`; `XDG_DATA_HOME` must also be
explicit and absolute. Ambient HOME and upstream fallback locations are refused.
No sentinel needs to be created. Both native rust_cubecl and HIP-enabled rust_burn build scripts
use the single Rust-family verifier in `runner_support/build_support/llvm_bundle.rs`.
They verify the whole installed content before building engine source. Existing upstream installations
are accepted only with the separately pinned empty-sentinel closure above.

Run Cargo with `--locked --offline` as usual. Upstream libraries are build
prerequisites, not numerical attestation or permission to activate rust_cubecl commands.
The acceptance image must contain these exact files and tree. A local acquisition
or an installed LLVM of a different version does not establish that image prerequisite.

The Linux acceptance image sets `KAMERTON_LLVM_DATA_HOME` and
`KAMERTON_LLVM_BUNDLE_CACHE` to its retained LLVM data root and bundle cache. Release coverage
authenticates the image locations and requires its explicit data root. Ordinary registered Cargo
gates use these variables to select existing absolute directories, defaulting to the image
locations, then map the data root to `XDG_DATA_HOME` in the Cargo child. Relative roots, mismatched
`XDG_DATA_HOME`, and missing directories fail without HOME fallback. Artifact hashes are independent
of location and modified bytes fail the same verifier. A different local path is not acceptance proof.
Changing these source settings does not itself install or modify the image bundle.

The retained archive contains `bin/ld64.lld -> lld` without that target. This
dangling symlink is retained and disclosed; the Linux static LLVM-wrapper build
does not use the macOS linker. It is not advertised as a functioning linker.

## Stable Rust dependency inventory and offline closure

`src/rust/Cargo.lock` is the machine record for every selected version and archive
checksum. The selected stack uses Burn 0.22.1, CubeCL 0.11.4 and CubeK 0.3.1.
Its transitive dependencies include:

| Package/version | Relation | Upstream declared license | Exact archive |
| --- | --- | --- | --- |
| cubecl-monitoring 0.11.4 | CubeCL runtime/card utilization | MIT OR Apache-2.0 | [crate](https://static.crates.io/crates/cubecl-monitoring/cubecl-monitoring-0.11.4.crate) |
| nvml-wrapper 0.13.0 | cubecl-monitoring's Linux NVML feature | MIT OR Apache-2.0 | [crate](https://static.crates.io/crates/nvml-wrapper/nvml-wrapper-0.13.0.crate) |
| nvml-wrapper-sys 0.10.0 | dynamically loaded NVML bindings | MIT OR Apache-2.0 | [crate](https://static.crates.io/crates/nvml-wrapper-sys/nvml-wrapper-sys-0.10.0.crate) |
| wrapcenum-derive 0.4.1 | nvml-wrapper's enum procedural macro | MIT/Apache-2.0 | [crate](https://static.crates.io/crates/wrapcenum-derive/wrapcenum-derive-0.4.1.crate) |

The license declarations above come from the package manifests in the archives
identified by Cargo.lock. They describe those dependencies, not the project's
license or permission to redistribute other software. See LICENSE and NOTICE
for the project's terms. No NVIDIA driver or library is redistributed.

Read: `cubecl-monitoring/src/gpu_utilization/source.rs` selects NVML for a
reported NVIDIA PCI vendor, AMD's busy-percent file for a reported AMD vendor,
or an explicit unavailable reason when a counter/address is absent. In
`opened.rs`, only the NVML source constructs `NvmlUtilizationCounter`; its
`nvml.rs` calls `Nvml::init()` at runtime. A missing/unloadable driver library maps
to `UtilizationUnavailable::DriverLibraryNotFound`, retained as an unavailable
counter, not a build-time link requirement. Other NVML failures map to
`QueryFailed`. This source-derived path analysis is not an executed telemetry
probe or a blanket claim that NVML does nothing on this AMD host. The existing
HIP runtime exposes it through `device_utilization`; numerical qualification and
machine-fitness observations remain separate obligations.

The lock can select concurrent versions of a package, including rand, safetensors
and syn. Check each package's version and checksum rather than infer an upgrade or
downgrade from its name alone. Installing the dependencies does not establish their
numerical correctness: registered builds, tests, GPU suites and full acceptance remain
required for the current source.

The selected Cargo home must contain the entire locked archive closure, with every
archive matching its checksum. Verify complete resolution using
`cargo metadata --locked --offline --all-features`, then run the registered builds.
Provisioning LLVM alone does not populate that Cargo cache. Never fetch missing
dependencies during an offline acceptance run or silently substitute another Cargo
home. A successful setup on one host does not establish another host's cache or image
contents, runtime behavior, or numerical qualification.
