# cubecl-hip-sys with strict run-time HIP loading and HIP 26434 bindings

This copy of cubecl-hip-sys 7.14.6085002 replaces the upstream dynamic loader's ambient fallback
with Kamerton's strict explicit-`ROCM_PATH` loader and SDK ABI-major preflight, adds bindings for
three HIP patch levels that the release lacks (`26333`, `26385`, `26434`), and updates `libloading`
to `0.9`. Its version is raised to 7.14.6085003 so that it cannot be mistaken for any registry
release; no upstream release has this version.

## Upstream identity

The crates.io release 7.14.6085002 (repository `https://github.com/tracel-ai/cubecl-hip`, path
`crates/cubecl-hip-sys`) was packaged from upstream revision
`3c8b79fbd2a1c22e095e38ea43fd2d705381cd4a`. Its archive `cubecl-hip-sys-7.14.6085002.crate` has
SHA-256 `0c7a11dd1459e758d6d9fe29e0d414b404b309b9582f08b5d8d03b541cc45e65`. Upstream 7.14.6085002
already loads HIP at run time via `libloading 0.8`, so this patch stays vendored specifically
because upstream still lacks HIP 26434 bindings, allows ambient dynamic-linker fallback and
unversioned `.so` names, permits ambient `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE`/`DEFAULT`
substitution, does not enforce `ROCM_PATH == HIP_PATH` / symlink containment / `REQUIRED_HIP_APIS`
/ `hipRuntimeGetVersion` ABI-major validation, and omits `loaded_library_paths` and
`runtime_version`. The release's 11 binding sets, `src/hipconfig.rs`, `wrapper.h`, and
`.cargo_vcs_info.json` are byte-identical to the release.

## Complete deviations

Changed files, with the release's SHA-256 and then this copy's:

- `Cargo.toml`: version 7.14.6085003; `rust-version = "1.88"`; features `hip_26333`, `hip_26385`,
  and `hip_26434`; dependency `libloading` 0.9.
  `c1fac110128c536e733581b63d0f33d368eede70f1ceabd2f4b4069fb08a7ac2`,
  `861d95b9468ac0e3aac37f09c3e09063aa64c32cb20ad9cc5d6a5a777cccbe39`.
- `Cargo.toml.orig`: the same changes in the original manifest.
  `6051aaa5be99a0ac22922e21c917c3175035f87a2a65bfbbc7e0a1bf4413b3ec`,
  `3f01cb4de4ee86d21af17f2babd9cee345f0c1fbc05103ab0269a4ee4722cbf0`.
- `Cargo.lock`: updates `libloading` to 0.9.1 and dependencies under Cargo 1.100.1.
  `a37e5d5711500cc618b9644e454b7c732f2027158e5e21725a6dd8d370fc41b7`,
  `a92a10830552e74c0f9757c8149eae9243f781c525a0a2afa3d54159ba06dd88`.
- `build.rs`: refuses ambient `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE` and
  `CUBECL_HIP_SYS_HIP_VERSION_DEFAULT` overrides; refuses a selected HIP patch level without
  retained bindings rather than compiling without bindings or substituting an older binding; records
  the SDK's ABI major from `hipconfig --version` as `KAMERTON_HIP_SDK_ABI_MAJOR`.
  `89445a9ec58468d54fd3b3320876c49becb0c21c7ead797b1826c2378d489508`,
  `9e633b0ff4531aafbe321e20ba037ddfee68fddcbd08aa37fd3cf83041d11497`.
- `src/dynamic.rs`: requires explicit canonical `ROCM_PATH`, refuses a differing `HIP_PATH`,
  refuses symlink escapes outside `ROCM_PATH` and ambient loader fallback, requests SDK-ABI
  `lib{name}.so.{sdk_major}`, verifies `REQUIRED_HIP_APIS` and `REQUIRED_HIPRTC_APIS` for
  `cubecl-hip 0.11.4`, checks that `hipRuntimeGetVersion` major matches `KAMERTON_HIP_SDK_ABI_MAJOR`
  before any device call, exports `loaded_library_paths` and `runtime_version`, and adopts
  `libloading 0.9`'s `AsSymbolName` slice API. Its test module `when_runtime_abi_is_selected_tests`
  is the CubeCL engine's registered cubecl-hip-sys test command.
  `537ec6d702681450304c502e07d48a978045bfe834a058d5ef8db33b7b58488a`,
  `e82c81c3912759e06084b7e0009cedbb199faae152ba06bbdb976e60b5a0c940`.
- `src/lib.rs`: exports `is_available`, `loaded_library_paths`, and `runtime_version`.
  `d3e9ee4b17422cc35f5d58bf8a2af9638e3987fcbff2026b0b8d84687aba8e9f`,
  `9dcc9ceab4eed0f8b8df47f0ff2ce5e047d0739b5071835d7503c92b643cf5ad`.
- `src/bindings/mod.rs`: selects the three added binding sets (`hip_26333`, `hip_26385`,
  `hip_26434`) alongside the 11 upstream sets and allows the lints triggered by multi-version
  generated bindings.
  `794224423fef99675b0bb8762cdba1e9506a565c6bed73dbeae7dacc5979dfc7`,
  `ee4cbc5177d1c4cbf1ef5910f52d62ff0496c74b53278e9db04813b2c611e14c`.

Added files:

- `src/bindings/bindings_26333.rs`
  (`68fd141b056db476d6cd13036417cfadce6959576fee8625a4ec0370c3114346`) and
  `src/bindings/bindings_26385.rs`
  (`8d7029686a3554a441abd1f1b16bf402618e38af78720578e02475f023dd182a`): rust-bindgen 0.72.1
  declarations for HIP patch levels 26333 and 26385.
- `src/bindings/bindings_26434.rs`
  (`2ce0e40cc996bca90163f61ccba6d832ffa14f45a5b2d13f7dacab2cb54dd7e3`): rust-bindgen 0.73.2
  declarations (Rust 1.81 / edition 2021 target, `--no-layout-tests`, `-D__HIP_PLATFORM_AMD__`)
  generated from ROCm 10.2.0 (`/opt/rocm/include/hip/`, HIP 7.17.26434).
- `LICENSE-APACHE` (`9de6d29b1bb38ed295d2a80c188dd3a0aad1fe51867ec5acb358d9336636bdff`) and
  `LICENSE-MIT` (`15a917297ea4a65d8531e444e9a912d3da01c21a828d0516dd55d91862f2928a`): the upstream
  project's license texts for the crate's `MIT OR Apache-2.0` license.
- This document.

Removed file: `README.md` (`5ea7b0e3d52aa38f612efeb700305e85570ec05d6ecb253ed42e30a3da6d54f2`).

## Binding and scope

No published crate holds these bytes: upstream 7.14.6085002 lacks HIP 26434 bindings, allows
ambient dynamic-linker fallback and env version overrides, omits `KAMERTON_HIP_SDK_ABI_MAJOR` /
`REQUIRED_HIP_APIS` / `hipRuntimeGetVersion` preflight, and omits `loaded_library_paths` and
`runtime_version`. The workspace selects this copy through `[patch.crates-io]` in
`src/rust/Cargo.toml`. The CubeCL engine's format, lint, and test commands cover `build.rs`,
`src/dynamic.rs`, `src/lib.rs`, and `src/bindings/mod.rs`.
