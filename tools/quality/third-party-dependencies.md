# Third-party dependencies (generated)

Generated from the lock files by `kamerton_quality third-party-inventory`; do not edit by hand.

These packages are downloaded by `./kamerton setup` from their own sources; the repository does
not redistribute them. Code that the repository does include from other projects is listed in
[THIRD-PARTY-LICENSES](../../THIRD-PARTY-LICENSES), and the notices their licences require are in
[NOTICE](../../NOTICE).

Each licence below is the one the package declares in its own metadata: Cargo.toml for crates, the
nuspec for .NET packages, the lock entry for npm, the wheel's METADATA for Python. Julia packages
and tool archives declare none, so their licence is read from their licence file, and only a file
that is exactly one standard licence text is named. A row marked "review" has no such
declaration, or names several licences, and is checked by hand.

Read: every Cargo.lock, .NET packages.lock.json and Julia Manifest.toml under src/, the npm and
tool-archive locks and every *.lock.txt under requirements/, every *.lock.txt under src/python/,
the standard Python lock pylock.toml at the root, and the Mojo and MAX versions in
src/mojo/Makefile. Committed files that look like locks but are not read:
- `requirements/python_triton-rocm-wheel-build.txt`: a recipe, not a lock: it builds the `rocm` wheel that python_triton-rocm-runtime.lock.txt pins, and setup never downloads its inputs.
- `requirements/python_triton-rocm-wheel-sources.txt`: download URL list for the wheels already pinned in python_triton-rocm-runtime.lock.txt and quality.lock.txt; it pins no extra packages.
- `vendor/*/Cargo.lock`: a vendored crate's own lock; Cargo builds the crate from src/rust/Cargo.lock, which pins its dependencies.
- `tools/quality/tests/fixtures/**`: test inputs, not dependencies.

## Licences

| Licence | Packages |
|---|---|
| (MIT OR Apache-2.0) AND NCSA | 1 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | 1 |
| 0BSD OR MIT OR Apache-2.0 | 1 |
| Apache Software License | 3 |
| Apache-2.0 | 39 |
| Apache-2.0 / MIT | 1 |
| Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | 2 |
| Apache-2.0 AND ISC | 1 |
| Apache-2.0 OR BSD-2-Clause | 1 |
| Apache-2.0 OR BSL-1.0 | 2 |
| Apache-2.0 OR ISC OR MIT | 1 |
| Apache-2.0 OR MIT | 33 |
| Apache-2.0 OR MIT OR Unlicense | 1 |
| Apache-2.0 WITH LLVM-exception | 1 |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 7 |
| Apache-2.0/MIT | 3 |
| BSD License | 4 |
| BSD-2-Clause | 4 |
| BSD-2-Clause OR Apache-2.0 OR MIT | 2 |
| BSD-3-Clause | 12 |
| BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | 1 |
| BSD-3-Clause AND BSD-2-Clause | 1 |
| BSD-3-Clause OR Apache-2.0 | 2 |
| BSL-1.0 | 1 |
| CC0-1.0 | 2 |
| CC0-1.0 OR Apache-2.0 | 1 |
| CC0-1.0 OR MIT-0 OR Apache-2.0 | 1 |
| CDLA-Permissive-2.0 | 2 |
| ISC | 37 |
| ISC AND (Apache-2.0 OR ISC) | 1 |
| ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0) | 1 |
| LicenseRef-MAX-Platform-Software-License | 2 |
| MIT | 319 |
| MIT / Apache-2.0 | 1 |
| MIT License | 7 |
| MIT OR Apache-2.0 | 368 |
| MIT OR Apache-2.0 OR LGPL-2.1-or-later | 2 |
| MIT OR Apache-2.0 OR Zlib | 5 |
| MIT OR Zlib OR Apache-2.0 | 2 |
| MIT/Apache-2.0 | 30 |
| MPL-2.0 | 3 |
| Mozilla Public License 2.0 (MPL 2.0) | 1 |
| OFL-1.1 | 2 |
| PSF-2.0 | 1 |
| Unicode-3.0 | 24 |
| Unlicense | 1 |
| Unlicense OR MIT | 6 |
| Unlicense/MIT | 2 |
| Zlib | 4 |
| Zlib OR Apache-2.0 OR MIT | 13 |
| as distributed with Julia | 14 |
| review | 11 |

## To review by hand (11)

- julia `CommonMark` 1.0.4: LICENSE is not exactly one standard licence text
- python `amd-torch-device-gfx1151` 2.15.0+rocm10.2.0: wheel METADATA declares no short licence
- python `amd-torch-device-gfx115x` 2.15.0+rocm10.2.0: wheel METADATA declares no short licence
- python `amd-torch-device-gfx12-0` 2.15.0+rocm10.2.0: wheel METADATA declares no short licence
- python `amd-torch-device-gfx1201` 2.15.0+rocm10.2.0: wheel METADATA declares no short licence
- python `rocm` 10.2.0: wheel METADATA declares no short licence
- python `rocm-sdk-core` 10.2.0: wheel METADATA declares no short licence
- python `rocm-sdk-device-gfx1151` 10.2.0: wheel METADATA declares no short licence
- python `rocm-sdk-device-gfx1201` 10.2.0: wheel METADATA declares no short licence
- python `rocm-sdk-libraries` 10.2.0: wheel METADATA declares no short licence
- tool `pmd` 7.30.0: LICENSE is not exactly one standard licence text

## .NET packages (NuGet) (18)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `Microsoft.Bcl.AsyncInterfaces` | 6.0.0 | transitive | MIT | nuspec license expression |
| `Microsoft.CodeCoverage` | 18.12.0 | transitive | MIT | nuspec license expression |
| `Microsoft.NET.Test.Sdk` | 18.12.0 | direct | MIT | nuspec license expression |
| `Microsoft.TestPlatform.ObjectModel` | 18.12.0 | transitive | MIT | nuspec license expression |
| `Microsoft.TestPlatform.TestHost` | 18.12.0 | transitive | MIT | nuspec license expression |
| `Microsoft.Win32.Registry` | 5.0.0 | transitive | MIT | nuspec license expression |
| `System.Numerics.Tensors` | 11.0.0 | direct | MIT | nuspec license expression |
| `System.Security.AccessControl` | 6.0.1 | transitive | MIT | nuspec license expression |
| `coverlet.msbuild` | 10.1.1 | direct | MIT | nuspec license expression |
| `xunit.analyzers` | 2.4.0 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.runner.visualstudio` | 4.0.2 | direct | Apache-2.0 | nuspec license expression |
| `xunit.v3.assert` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.v3.common` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.v3.core.mtp-off` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.v3.extensibility.core` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.v3.mtp-off` | 4.0.4 | direct | Apache-2.0 | nuspec license expression |
| `xunit.v3.runner.common` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |
| `xunit.v3.runner.inproc.console` | 4.0.4 | transitive | Apache-2.0 | nuspec license expression |

## Julia packages (115)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `Adapt` | 4.8.1 | transitive | MIT | LICENSE.md text |
| `Aqua` | 0.8.19 | direct | MIT | LICENSE text |
| `ArgTools` | 1.1.2 | standard library | MIT | part of Julia |
| `Artifacts` | 1.11.0 | standard library | MIT | part of Julia |
| `BFloat16s` | 0.6.5 | transitive | MIT | LICENSE.md text |
| `Base64` | 1.11.0 | standard library | MIT | part of Julia |
| `BufferedStreams` | 1.2.2 | transitive | MIT | LICENSE text |
| `CEnum` | 0.5.0 | transitive | MIT | LICENSE text |
| `CRC32c` | 1.11.0 | standard library | MIT | part of Julia |
| `CodeTracking` | 3.0.2 | transitive | MIT | LICENSE text |
| `CommonMark` | 1.0.4 | transitive | review | LICENSE is not exactly one standard licence text |
| `Compat` | 4.18.1 | transitive | MIT | LICENSE.md text |
| `Compiler` | 0.1.1 | transitive | MIT | LICENCE.md text |
| `CompilerCaching` | 0.5.4 | transitive | MIT | LICENSE.md text |
| `CompilerSupportLibraries_jll` | 1.5.5+2 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `ConstructionBase` | 1.6.1 | transitive | MIT | LICENSE text |
| `CoverageTools` | 1.4.2 | direct | MIT | LICENSE text |
| `Crayons` | 4.2.0 | transitive | MIT | LICENSE.md text |
| `DataAPI` | 1.16.0 | transitive | MIT | LICENSE.md text |
| `DataValueInterfaces` | 1.0.0 | transitive | MIT | LICENSE.md text |
| `Dates` | 1.11.0 | standard library | MIT | part of Julia |
| `Downloads` | 1.7.0 | standard library | MIT | part of Julia |
| `EnumX` | 1.0.7 | transitive | MIT | LICENSE text |
| `Enzyme` | 0.13.220 | direct | MIT | LICENSE.md text |
| `EnzymeCore` | 0.8.29 | direct | MIT | LICENSE.md text |
| `Enzyme_jll` | 0.0.310+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `ExprTools` | 0.1.11 | transitive | MIT | LICENSE text |
| `ExpressionExplorer` | 1.1.6 | transitive | MIT | LICENSE text |
| `FileWatching` | 1.11.0 | standard library | MIT | part of Julia |
| `Functors` | 0.5.5 | transitive | MIT | LICENSE text |
| `Future` | 1.11.0 | standard library | MIT | part of Julia |
| `GPUArraysCore` | 0.2.2 | transitive | MIT | LICENSE.md text |
| `GPUCompiler` | 2.10.0 | transitive | MIT | LICENSE.md text |
| `Glob` | 1.5.0 | transitive | MIT | LICENSE.md text |
| `HashArrayMappedTries` | 0.2.0 | transitive | MIT | LICENSE text |
| `InteractiveUtils` | 1.11.0 | standard library | MIT | part of Julia |
| `IteratorInterfaceExtensions` | 1.0.0 | transitive | MIT | LICENSE.md text |
| `JET` | 0.13.6 | direct | MIT | LICENSE.md text |
| `JLLWrappers` | 1.8.0 | transitive | MIT | LICENSE text |
| `JSON` | 1.13.4 | transitive | MIT | LICENSE.md text |
| `JuliaFormatter` | 2.14.12 | direct | MIT | LICENSE text |
| `JuliaInterpreter` | 0.12.4 | transitive | MIT | LICENSE.md text |
| `JuliaSyntax` | 1.0.2 | transitive | MIT | LICENSE.md text |
| `JuliaSyntaxHighlighting` | 1.12.0 | standard library | MIT | part of Julia |
| `LLVM` | 9.13.2 | transitive | MIT | LICENSE.md text |
| `LLVMExtra_jll` | 0.0.47+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `LLVMOpenMP_jll` | 23.1.1+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `LMDB` | 3.0.1 | transitive | MIT | LICENSE.md text |
| `LMDB_jll` | 1.0.4+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `LaTeXStrings` | 1.4.1 | transitive | MIT | LICENSE.md text |
| `LazyArtifacts` | 1.11.0 | standard library | MIT | part of Julia |
| `LibCURL` | 1.0.0 | standard library | MIT | part of Julia |
| `LibCURL_jll` | 8.22.0+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `LibGit2` | 1.11.0 | standard library | MIT | part of Julia |
| `LibGit2_jll` | 1.9.7+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `LibSSH2_jll` | 1.11.104+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `LibTracyClient_jll` | 0.13.1+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `Libdl` | 1.11.0 | standard library | MIT | part of Julia |
| `LinearAlgebra` | 1.13.0 | standard library | MIT | part of Julia |
| `Logging` | 1.11.0 | standard library | MIT | part of Julia |
| `LoweredCodeUtils` | 3.10.3 | transitive | MIT | LICENSE text |
| `MacroTools` | 0.5.17 | transitive | MIT | LICENSE.md text |
| `Markdown` | 1.11.0 | standard library | MIT | part of Julia |
| `MozillaCACerts_jll` | 2026.11.5 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `NetworkOptions` | 1.3.0 | standard library | MIT | part of Julia |
| `ObjectFile` | 0.5.1 | transitive | MIT | LICENSE.md text |
| `OpenBLAS_jll` | 0.3.30+1 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `OpenSSL_jll` | 3.5.8+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `OrderedCollections` | 2.0.3 | transitive | MIT | License.md text |
| `PCRE2_jll` | 10.47.0+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `Parsers` | 3.0.6 | transitive | MIT | LICENSE text |
| `Pkg` | 1.13.0 | standard library | MIT | part of Julia |
| `PrecompileTools` | 1.4.0 | transitive | MIT | LICENSE text |
| `Preferences` | 1.6.1 | transitive | MIT | LICENSE.md text |
| `PrettyTables` | 3.5.1 | transitive | MIT | LICENSE.txt text |
| `Printf` | 1.11.0 | standard library | MIT | part of Julia |
| `ProtoBuf` | 1.3.0 | transitive | MIT | LICENSE.md text |
| `REPL` | 1.11.0 | standard library | MIT | part of Julia |
| `Random` | 1.11.0 | standard library | MIT | part of Julia |
| `Reactant` | 0.2.312 | direct | MIT | LICENSE text |
| `ReactantCore` | 0.1.28 | transitive | MIT | LICENSE text |
| `Reactant_jll` | 0.0.451+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `Reexport` | 1.2.2 | transitive | MIT | LICENSE.md text |
| `Revise` | 3.18.0 | transitive | MIT | LICENSE.md text |
| `SHA` | 1.0.0 | standard library | MIT | part of Julia |
| `ScopedValues` | 1.6.2 | transitive | MIT | LICENSE.md text |
| `Scratch` | 1.3.0 | transitive | MIT | LICENSE text |
| `Serialization` | 1.11.0 | standard library | MIT | part of Julia |
| `Setfield` | 1.2.0 | transitive | MIT | LICENSE.md text |
| `Sockets` | 1.11.0 | standard library | MIT | part of Julia |
| `SparseArrays` | 1.13.0 | standard library | MIT | part of Julia |
| `StableRNGs` | 1.1.0 | transitive | MIT | LICENSE text |
| `StaticArraysCore` | 1.4.5 | transitive | MIT | LICENSE text |
| `StringManipulation` | 0.6.1 | transitive | MIT | LICENSE.txt text |
| `StructIO` | 0.3.1 | transitive | MIT | LICENSE.md text |
| `StructUtils` | 2.12.1 | transitive | MIT | LICENSE.md text |
| `StyledStrings` | 1.11.0 | standard library | MIT | part of Julia |
| `SuiteSparse_jll` | 7.10.1+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `TOML` | 1.0.3 | standard library | MIT | part of Julia |
| `TableTraits` | 1.0.1 | transitive | MIT | LICENSE.md text |
| `Tables` | 1.14.0 | transitive | MIT | LICENSE text |
| `Tar` | 1.10.0 | standard library | MIT | part of Julia |
| `Test` | 1.11.0 | standard library | MIT | part of Julia |
| `Tracy` | 0.1.6 | transitive | MIT | LICENSE.md text |
| `UUIDs` | 1.11.0 | standard library | MIT | part of Julia |
| `Unicode` | 1.11.0 | standard library | MIT | part of Julia |
| `Zlib_jll` | 1.3.2+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `Zstd_jll` | 1.5.7+1 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `libblastrampoline_jll` | 5.15.0+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `nghttp2_jll` | 1.70.0+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `p7zip_jll` | 17.8.5+0 | standard library | as distributed with Julia | bundled library; Julia's third-party notices apply |
| `tree_sitter_gcn_jll` | 0.1.0+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `tree_sitter_llvm_jll` | 1.1.0+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `tree_sitter_ptx_jll` | 0.1.0+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |
| `tree_sitter_spirv_jll` | 0.1.0+0 | transitive | MIT | LICENSE text (binary wrapper: the bundled library's own licence also applies) |

## Python packages (62)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `amd-torch-device-gfx1151` | 2.15.0+rocm10.2.0 | direct | review | wheel METADATA declares no short licence |
| `amd-torch-device-gfx115x` | 2.15.0+rocm10.2.0 | direct | review | wheel METADATA declares no short licence |
| `amd-torch-device-gfx12-0` | 2.15.0+rocm10.2.0 | direct | review | wheel METADATA declares no short licence |
| `amd-torch-device-gfx1201` | 2.15.0+rocm10.2.0 | direct | review | wheel METADATA declares no short licence |
| `ast-serialize` | 0.13.1 | direct | MIT | wheel License-Expression |
| `attrs` | 26.1.0 | direct | MIT | wheel License-Expression |
| `coverage` | 7.18.0 | direct | Apache-2.0 | wheel License field |
| `execnet` | 2.1.2 | direct | MIT | wheel License-Expression |
| `filelock` | 4.3.3 | direct | MIT | wheel License-Expression |
| `fsspec` | 2026.9.0 | direct | BSD-3-Clause | wheel License-Expression |
| `iniconfig` | 2.3.1 | direct | MIT | wheel License-Expression |
| `iree-base-compiler` | 3.14.0 | direct | Apache Software License | wheel licence classifier |
| `iree-base-runtime` | 3.14.0 | direct | Apache Software License | wheel licence classifier |
| `jax` | 0.12.1 | direct | Apache-2.0 | wheel License field |
| `jax-rocm10-pjrt` | 0.12.1.post1 | direct | Apache-2.0 | wheel License field |
| `jax-rocm10-plugin` | 0.12.1.post1 | direct | Apache-2.0 | wheel License field |
| `jaxlib` | 0.12.1 | direct | Apache-2.0 | wheel License field |
| `jinja2` | 3.1.6 | direct | BSD License | wheel licence classifier |
| `jsonschema` | 4.26.0 | direct | MIT | wheel License-Expression |
| `jsonschema-specifications` | 2025.9.1 | direct | MIT | wheel License-Expression |
| `librt` | 0.17.0 | direct | MIT | wheel License-Expression |
| `linkify-it-py` | 2.2.0 | direct | MIT License | wheel licence classifier |
| `markdown-it-py` | 4.3.0 | direct | MIT License | wheel licence classifier |
| `markupsafe` | 3.0.4 | direct | BSD-3-Clause | wheel License-Expression |
| `max` | 26.7.0 | direct | LicenseRef-MAX-Platform-Software-License | wheel License field |
| `mdit-py-plugins` | 0.7.0 | direct | MIT License | wheel licence classifier |
| `mdurl` | 0.1.2 | direct | MIT License | wheel licence classifier |
| `ml-dtypes` | 0.7.0 | direct | Apache-2.0 | wheel License-Expression |
| `mojo` | 1.2.0 | direct | LicenseRef-MAX-Platform-Software-License | wheel License field |
| `mpmath` | 1.3.0 | direct | BSD License | wheel licence classifier |
| `mypy` | 2.4.1 | direct | MIT | wheel License-Expression |
| `mypy-extensions` | 1.2.0 | direct | MIT | wheel License-Expression |
| `networkx` | 3.7 | direct | BSD-3-Clause | wheel License-Expression |
| `numpy` | 2.5.5 | direct | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | wheel License-Expression |
| `opt-einsum` | 3.4.0 | direct | MIT | wheel License-Expression |
| `packaging` | 26.4 | direct | Apache-2.0 OR BSD-2-Clause | wheel License-Expression |
| `pathspec` | 1.1.1 | direct | Mozilla Public License 2.0 (MPL 2.0) | wheel licence classifier |
| `pip` | 26.3 | direct | MIT | wheel License-Expression |
| `platformdirs` | 4.14.9 | direct | MIT | wheel License-Expression |
| `pluggy` | 1.7.0 | direct | MIT License | wheel licence classifier |
| `pygments` | 2.21.0 | direct | BSD-2-Clause | wheel License-Expression |
| `pytest` | 9.2.0 | direct | MIT | wheel License-Expression |
| `pytest-xdist` | 3.8.0 | direct | MIT | wheel License-Expression |
| `referencing` | 0.37.0 | direct | MIT | wheel License-Expression |
| `rfc8785` | 0.1.4 | direct | Apache Software License | wheel licence classifier |
| `rich` | 15.0.0 | direct | MIT License | wheel licence classifier |
| `rocm` | 10.2.0 | direct | review | wheel METADATA declares no short licence |
| `rocm-bootstrap` | 0.3.0 | direct | MIT | wheel License field |
| `rocm-sdk-core` | 10.2.0 | direct | review | wheel METADATA declares no short licence |
| `rocm-sdk-device-gfx1151` | 10.2.0 | direct | review | wheel METADATA declares no short licence |
| `rocm-sdk-device-gfx1201` | 10.2.0 | direct | review | wheel METADATA declares no short licence |
| `rocm-sdk-libraries` | 10.2.0 | direct | review | wheel METADATA declares no short licence |
| `rpds-py` | 2026.9.1 | direct | MIT | wheel License-Expression |
| `ruff` | 0.17.6 | direct | MIT | wheel License-Expression |
| `scipy` | 1.18.1 | direct | BSD License | wheel licence classifier |
| `setuptools` | 84.2.1 | direct | MIT | wheel License-Expression |
| `sympy` | 1.14.0 | direct | BSD License | wheel licence classifier |
| `textual` | 8.2.8 | direct | MIT License | wheel licence classifier |
| `torch` | 2.15.0+cpu | direct | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | wheel License-Expression |
| `torch` | 2.15.0+rocm10.2.0 | direct | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | wheel License-Expression |
| `triton` | 3.9.0+git0a6e13e6.rocm10.2.0 | direct | MIT | wheel License field |
| `typing-extensions` | 4.16.0 | direct | PSF-2.0 | wheel License-Expression |

## Rust crates (Cargo) (696)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `addr2line` | 0.27.1 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `adler2` | 2.0.1 | transitive | 0BSD OR MIT OR Apache-2.0 | Cargo.toml license |
| `aead` | 0.5.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `aegis` | 0.9.22 | transitive | MIT | Cargo.toml license |
| `aes` | 0.8.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `aes-gcm` | 0.10.3 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `ahash` | 0.8.16 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `aho-corasick` | 1.1.5 | transitive | Unlicense OR MIT | Cargo.toml license |
| `aligned` | 0.4.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `aligned-vec` | 0.6.4 | transitive | MIT | Cargo.toml license |
| `allocator-api2` | 0.2.22 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `allocator-api2` | 0.4.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `android_system_properties` | 0.1.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `antithesis_sdk` | 0.3.0 | transitive | MIT | Cargo.toml license |
| `anyhow` | 1.0.105 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `arbitrary` | 1.5.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `arc-swap` | 1.9.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `arg_enum_proc_macro` | 0.3.4 | transitive | MIT | Cargo.toml license |
| `aristo` | 0.4.1 | transitive | MIT | Cargo.toml license |
| `aristo-macros` | 0.4.1 | transitive | MIT | Cargo.toml license |
| `arrayvec` | 0.7.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `as-slice` | 0.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ash` | 0.38.0+1.3.281 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `assoc` | 0.1.3 | transitive | MIT | Cargo.toml license |
| `async-channel` | 2.5.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `atomic_float` | 1.1.0 | transitive | Apache-2.0 OR MIT OR Unlicense | Cargo.toml license |
| `autocfg` | 1.5.1 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `av-scenechange` | 0.14.1 | transitive | MIT | Cargo.toml license |
| `av1-grain` | 0.2.5 | transitive | BSD-2-Clause | Cargo.toml license |
| `avif-serialize` | 0.8.9 | transitive | BSD-3-Clause | Cargo.toml license |
| `awint` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_core` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_dag` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_ext` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_internals` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_macro_internals` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `awint_macros` | 0.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `aws-lc-rs` | 1.19.0 | transitive | ISC AND (Apache-2.0 OR ISC) | Cargo.toml license |
| `aws-lc-sys` | 0.47.0 | transitive | ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0) | Cargo.toml license |
| `backtrace` | 0.3.77 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `base64` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `base64` | 0.23.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `base64ct` | 1.8.3 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `bigdecimal` | 0.4.11 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `bindgen` | 0.69.5 | transitive | BSD-3-Clause | Cargo.toml license |
| `bit-set` | 0.10.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `bit-vec` | 0.9.1 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `bit_field` | 0.10.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `bitflags` | 2.13.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `bitstream-io` | 4.10.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `bitvec` | 1.1.1 | transitive | MIT | Cargo.toml license |
| `block-buffer` | 0.10.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `block2` | 0.6.2 | transitive | MIT | Cargo.toml license |
| `bon` | 3.10.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `bon-macros` | 3.10.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `branches` | 0.4.6 | transitive | MIT | Cargo.toml license |
| `buildid` | 1.1.0 | transitive | MPL-2.0 | Cargo.toml license |
| `built` | 0.8.1 | transitive | MIT | Cargo.toml license |
| `bumpalo` | 3.20.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn` | 0.22.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-autodiff` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-backend` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-backend-extension` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-core` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-cpu` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-cubecl` | 0.22.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-cubecl-fusion` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-cuda` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-derive` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-dispatch` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-einsum` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-flex` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-fusion` | 0.22.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-ir` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-linalg` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-ndarray` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-nn` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-optim` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-pack` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-remote` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-rocm` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-router` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-signal` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-std` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-store` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-tch` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-tensor` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-vision` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `burn-wgpu` | 0.22.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `bytemuck` | 1.25.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `bytemuck_derive` | 1.12.1 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `byteorder` | 1.5.1 | transitive | Unlicense OR MIT | Cargo.toml license |
| `byteorder-lite` | 0.1.0 | transitive | Unlicense OR MIT | Cargo.toml license |
| `bytes` | 1.12.2 | transitive | MIT | Cargo.toml license |
| `bzip2` | 0.4.4 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `bzip2-sys` | 0.1.13+1.0.8 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `cc` | 1.13.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cexpr` | 0.6.0 | transitive | Apache-2.0/MIT | Cargo.toml license |
| `cfg-if` | 1.0.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cfg_aliases` | 0.2.2 | transitive | MIT | Cargo.toml license |
| `cfg_block` | 0.1.1 | transitive | Apache-2.0 | LICENSE text |
| `chacha20` | 0.10.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `chrono` | 0.4.45 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ciborium` | 0.2.2 | transitive | Apache-2.0 | Cargo.toml license |
| `ciborium-io` | 0.2.2 | transitive | Apache-2.0 | Cargo.toml license |
| `ciborium-ll` | 0.2.2 | transitive | Apache-2.0 | Cargo.toml license |
| `cipher` | 0.4.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `clang-sys` | 1.9.1 | transitive | Apache-2.0 | Cargo.toml license |
| `cmake` | 0.1.58 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `codespan-reporting` | 0.13.1 | transitive | Apache-2.0 | Cargo.toml license |
| `color_quant` | 1.1.0 | transitive | MIT | Cargo.toml license |
| `colored` | 3.1.1 | transitive | MPL-2.0 | Cargo.toml license |
| `combine` | 4.6.9 | transitive | MIT | Cargo.toml license |
| `concurrent-queue` | 2.5.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `const-random` | 0.1.20 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `const-random-macro` | 0.1.18 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `const_fn` | 0.4.12 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `constant_time_eq` | 0.1.5 | transitive | CC0-1.0 | Cargo.toml license |
| `constcat` | 0.6.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `convert_case` | 0.10.0 | transitive | MIT | Cargo.toml license |
| `convert_case` | 0.11.0 | transitive | MIT | Cargo.toml license |
| `core-foundation-sys` | 0.8.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cpufeatures` | 0.2.17 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cpufeatures` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crc32c` | 0.6.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crc32fast` | 1.5.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `critical-section` | 1.2.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crossbeam-channel` | 0.5.17 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crossbeam-deque` | 0.8.8 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crossbeam-epoch` | 0.9.21 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crossbeam-utils` | 0.8.23 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `crunchy` | 0.2.4 | transitive | MIT | Cargo.toml license |
| `crypto-common` | 0.1.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ctr` | 0.9.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl` | 0.11.4 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-common` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-core` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-cpp` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-cpu` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-cuda` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-environment` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-hip` | 0.11.4 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-ir` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-llvm` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-macros` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-macros-internal` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-metal` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-monitoring` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-opt` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-runtime` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-server` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-spirv` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-std` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-wgpu` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubecl-zspace` | 0.11.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek` | 0.3.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-attention` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-convolution` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-fft` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-interpolate` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-matmul` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-pool` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-quant` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-random` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-reduce` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-std` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cubek-tile` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `cudarc` | 0.19.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `darling` | 0.20.11 | transitive | MIT | Cargo.toml license |
| `darling` | 0.21.3 | transitive | MIT | Cargo.toml license |
| `darling` | 0.24.1 | transitive | MIT | Cargo.toml license |
| `darling_core` | 0.20.11 | transitive | MIT | Cargo.toml license |
| `darling_core` | 0.21.3 | transitive | MIT | Cargo.toml license |
| `darling_core` | 0.24.1 | transitive | MIT | Cargo.toml license |
| `darling_macro` | 0.20.11 | transitive | MIT | Cargo.toml license |
| `darling_macro` | 0.21.3 | transitive | MIT | Cargo.toml license |
| `darling_macro` | 0.24.1 | transitive | MIT | Cargo.toml license |
| `data-encoding` | 2.11.1 | transitive | MIT | Cargo.toml license |
| `deranged` | 0.5.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `derive-new` | 0.7.0 | transitive | MIT | Cargo.toml license |
| `derive_more` | 2.1.1 | transitive | MIT | Cargo.toml license |
| `derive_more-impl` | 2.1.1 | transitive | MIT | Cargo.toml license |
| `digest` | 0.10.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dirs` | 6.0.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dirs-sys` | 0.5.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dispatch2` | 0.3.1 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `displaydoc` | 0.2.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dlib` | 0.5.3 | transitive | MIT | Cargo.toml license |
| `document-features` | 0.2.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `downcast-rs` | 2.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dunce` | 1.0.5 | transitive | CC0-1.0 OR MIT-0 OR Apache-2.0 | Cargo.toml license |
| `dyn-clone` | 1.0.20 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `dyn-stack` | 0.13.2 | transitive | MIT | Cargo.toml license |
| `dyn-stack-macros` | 0.1.3 | transitive | MIT | Cargo.toml license |
| `either` | 1.19.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embassy-futures` | 0.1.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embassy-time` | 0.5.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embassy-time-driver` | 0.2.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embedded-hal` | 0.2.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embedded-hal` | 1.0.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `embedded-hal-async` | 1.0.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `enum-as-inner` | 0.6.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `enumset` | 1.1.15 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `enumset_derive` | 0.15.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `env_filter` | 2.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `env_logger` | 0.11.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `equator` | 0.4.2 | transitive | MIT | Cargo.toml license |
| `equator-macro` | 0.4.2 | transitive | MIT | Cargo.toml license |
| `equivalent` | 1.0.3 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `errno` | 0.3.15 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `etcetera` | 0.11.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `event-listener` | 5.4.2 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `event-listener-strategy` | 0.5.4 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `exr` | 1.74.3 | transitive | BSD-3-Clause | Cargo.toml license |
| `fallible-iterator` | 0.3.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `fastbloom` | 0.14.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `fastrand` | 2.5.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `fax` | 0.2.7 | transitive | MIT | Cargo.toml license |
| `fdeflate` | 0.3.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `filetime` | 0.2.30 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `find-msvc-tools` | 0.1.17 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `flate2` | 1.1.11 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `float-ord` | 0.3.2 | transitive | MIT / Apache-2.0 | Cargo.toml license |
| `float4` | 0.2.0 | transitive | MIT | Cargo.toml license |
| `float8` | 0.7.0 | transitive | MIT | Cargo.toml license |
| `fnv` | 1.0.7 | transitive | Apache-2.0 / MIT | Cargo.toml license |
| `foldhash` | 0.1.5 | transitive | Zlib | Cargo.toml license |
| `foldhash` | 0.2.0 | transitive | Zlib | Cargo.toml license |
| `form_urlencoded` | 1.2.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `fs_extra` | 1.3.0 | transitive | MIT | Cargo.toml license |
| `funty` | 2.0.0 | transitive | MIT | Cargo.toml license |
| `futures-channel` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `futures-core` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `futures-io` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `futures-lite` | 2.7.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `futures-macro` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `futures-task` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `futures-util` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `gemm` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-c32` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-c64` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-common` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-f16` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-f32` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `gemm-f64` | 0.19.0 | transitive | MIT | Cargo.toml license |
| `genawaiter` | 0.99.1 | transitive | MIT | Cargo.toml license |
| `genawaiter-macro` | 0.99.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `generator` | 0.8.13 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `generic-array` | 0.14.7 | transitive | MIT | Cargo.toml license |
| `getrandom` | 0.2.17 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `getrandom` | 0.3.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `getrandom` | 0.4.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ghash` | 0.5.1 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `gif` | 0.14.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `gimli` | 0.34.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `gl_generator` | 0.14.0 | transitive | Apache-2.0 | Cargo.toml license |
| `glob` | 0.3.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `gloo-timers` | 0.4.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `glow` | 0.17.0 | transitive | MIT OR Apache-2.0 OR Zlib | Cargo.toml license |
| `glutin_wgl_sys` | 0.6.1 | transitive | Apache-2.0 | Cargo.toml license |
| `gpu-allocator` | 0.28.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `half` | 2.7.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `hashbrown` | 0.13.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hashbrown` | 0.15.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hashbrown` | 0.16.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hashbrown` | 0.17.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `heck` | 0.5.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hermit-abi` | 0.5.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hex` | 0.4.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hi_sparse_bitset` | 0.10.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hi_sparse_bitset` | 0.9.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `hmac` | 0.12.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `home` | 0.5.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `http` | 1.6.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `httparse` | 1.10.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `iana-time-zone` | 0.1.65 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `iana-time-zone-haiku` | 0.1.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `icu_collator` | 2.4.1 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_collator_data` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_collections` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_locale` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_locale_core` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_locale_data` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_locale_fallback` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_locale_fallback_data` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_normalizer` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_normalizer_data` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_properties` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_properties_data` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `icu_provider` | 2.4.0 | transitive | Unicode-3.0 | Cargo.toml license |
| `ident_case` | 1.0.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `idna` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `idna_adapter` | 1.2.2 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `image` | 0.25.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `image-webp` | 0.2.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `imgref` | 1.12.3 | transitive | CC0-1.0 OR Apache-2.0 | Cargo.toml license |
| `indexmap` | 2.14.2 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `inflections` | 1.1.1 | transitive | MIT | Cargo.toml license |
| `inout` | 0.1.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `internment` | 0.8.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `interpolate_name` | 0.2.4 | transitive | MIT | Cargo.toml license |
| `intrusive-collections` | 0.9.7 | transitive | Apache-2.0/MIT | Cargo.toml license |
| `inventory` | 0.3.25 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `io-uring` | 0.7.17 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `itertools` | 0.12.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `itertools` | 0.14.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `itertools` | 0.15.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `itoa` | 1.0.19 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `jni-sys` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `jni-sys` | 0.4.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `jni-sys-macros` | 0.4.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `jobserver` | 0.1.35 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `js-sys` | 0.3.107 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `khronos-egl` | 6.0.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `khronos_api` | 3.1.0 | transitive | Apache-2.0 | Cargo.toml license |
| `lazy_static` | 1.5.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `lazycell` | 1.3.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `lebe` | 0.5.3 | transitive | BSD-3-Clause | Cargo.toml license |
| `libc` | 0.2.191 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `libfuzzer-sys` | 0.4.13 | transitive | (MIT OR Apache-2.0) AND NCSA | Cargo.toml license |
| `libloading` | 0.8.9 | direct | ISC | Cargo.toml license |
| `libloading` | 0.9.1 | direct | ISC | Cargo.toml license |
| `liblzma` | 0.4.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `liblzma-sys` | 0.4.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `libm` | 0.2.16 | transitive | MIT | Cargo.toml license |
| `libredox` | 0.1.25 | transitive | MIT | Cargo.toml license |
| `linkme` | 0.3.38 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `linkme-impl` | 0.3.38 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `linux-raw-sys` | 0.12.1 | transitive | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `linux-raw-sys` | 0.4.15 | transitive | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `litemap` | 0.8.3 | transitive | Unicode-3.0 | Cargo.toml license |
| `litrs` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `llvm-sys` | 231.0.4 | transitive | MIT | Cargo.toml license |
| `lock_api` | 0.4.14 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `log` | 0.4.35 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `loom` | 0.7.3 | transitive | MIT | Cargo.toml license |
| `loop9` | 0.1.5 | transitive | MIT | Cargo.toml license |
| `macerator` | 0.5.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `macerator-macros` | 0.3.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `matchers` | 0.2.0 | transitive | MIT | Cargo.toml license |
| `matrixmultiply` | 0.3.11 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `maybe-rayon` | 0.1.1 | transitive | MIT | Cargo.toml license |
| `memchr` | 2.8.4 | transitive | Unlicense OR MIT | Cargo.toml license |
| `memmap2` | 0.9.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `memoffset` | 0.9.1 | transitive | MIT | Cargo.toml license |
| `miette` | 7.6.0 | transitive | Apache-2.0 | Cargo.toml license |
| `miette-derive` | 7.6.0 | transitive | Apache-2.0 | Cargo.toml license |
| `minimal-lexical` | 0.2.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `miniz_oxide` | 0.8.9 | transitive | MIT OR Zlib OR Apache-2.0 | Cargo.toml license |
| `miniz_oxide` | 0.9.1 | transitive | MIT OR Zlib OR Apache-2.0 | Cargo.toml license |
| `mio` | 1.2.5 | transitive | MIT | Cargo.toml license |
| `moddef` | 0.3.0 | transitive | MIT | Cargo.toml license |
| `moxcms` | 0.8.1 | transitive | BSD-3-Clause OR Apache-2.0 | Cargo.toml license |
| `multiversion` | 0.8.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `multiversion-macros` | 0.8.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `mutants` | 0.0.3 | transitive | MIT | Cargo.toml license |
| `naga` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `naga-types` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `nb` | 0.1.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `nb` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ndarray` | 0.16.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ndarray` | 0.17.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ndk-sys` | 0.6.0+11769913 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `new_debug_unreachable` | 1.0.6 | transitive | MIT | Cargo.toml license |
| `no_std_io2` | 0.9.4 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `nom` | 7.1.3 | transitive | MIT | Cargo.toml license |
| `nom` | 8.0.0 | transitive | MIT | Cargo.toml license |
| `noop_proc_macro` | 0.3.0 | transitive | MIT | Cargo.toml license |
| `ntapi` | 0.4.3 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `nu-ansi-term` | 0.50.3 | transitive | MIT | Cargo.toml license |
| `num-bigint` | 0.4.8 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-complex` | 0.4.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-conv` | 0.2.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-derive` | 0.4.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-integer` | 0.1.47 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-rational` | 0.4.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num-traits` | 0.2.19 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `num_cpus` | 1.17.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `nvml-wrapper` | 0.13.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `nvml-wrapper-sys` | 0.10.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `objc2` | 0.6.5 | transitive | MIT | Cargo.toml license |
| `objc2-core-foundation` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-core-graphics` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-encode` | 4.1.0 | transitive | MIT | Cargo.toml license |
| `objc2-foundation` | 0.3.2 | transitive | MIT | Cargo.toml license |
| `objc2-io-kit` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-io-surface` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-metal` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-open-directory` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `objc2-quartz-core` | 0.3.2 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `object` | 0.40.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `once_cell` | 1.21.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `once_vec` | 0.4.0 | transitive | Apache-2.0 | Cargo.toml license |
| `oneshot` | 0.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `opaque-debug` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `option-ext` | 0.2.0 | transitive | MPL-2.0 | Cargo.toml license |
| `ordered-float` | 5.5.1 | transitive | MIT | Cargo.toml license |
| `owo-colors` | 3.5.0 | transitive | MIT | Cargo.toml license |
| `pack1` | 1.1.0 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `parking` | 2.2.1 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `parking_lot` | 0.12.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `parking_lot_core` | 0.9.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `password-hash` | 0.4.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `paste` | 1.0.15 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `pastey` | 0.1.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `pastey` | 0.2.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `pbkdf2` | 0.11.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `percent-encoding` | 2.3.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `pin-project-lite` | 0.2.19 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `pkg-config` | 0.3.34 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `pliron` | 0.19.0 | transitive | Apache-2.0 | Cargo.toml license |
| `pliron-derive` | 0.19.0 | transitive | Apache-2.0 | Cargo.toml license |
| `pliron-llvm` | 0.19.0 | transitive | Apache-2.0 | Cargo.toml license |
| `pliron-spirv` | 0.16.1+sdk-1.4.357.0 | transitive | Apache-2.0 | Cargo.toml license |
| `png` | 0.18.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `polling` | 3.12.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `polyval` | 0.6.2 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `portable-atomic` | 1.15.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `portable-atomic-util` | 0.2.8 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `potential_utf` | 0.1.6 | transitive | Unicode-3.0 | Cargo.toml license |
| `powerfmt` | 0.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ppv-lite86` | 0.2.21 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `presser` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `prettyplease` | 0.2.37 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `prettyplease` | 0.3.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `proc-macro2` | 1.0.107 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `profiling` | 1.0.18 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `profiling-procmacros` | 1.0.18 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `prost` | 0.14.6 | transitive | Apache-2.0 | Cargo.toml license |
| `prost-derive` | 0.14.6 | transitive | Apache-2.0 | Cargo.toml license |
| `pulp` | 0.22.3 | direct | MIT | Cargo.toml license |
| `pulp-wasm-simd-flag` | 0.1.1 | transitive | MIT | Cargo.toml license |
| `pxfm` | 0.1.30 | transitive | BSD-3-Clause OR Apache-2.0 | Cargo.toml license |
| `qoi` | 0.4.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `quick-error` | 2.0.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `quote` | 1.0.47 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `r-efi` | 5.3.0 | transitive | MIT OR Apache-2.0 OR LGPL-2.1-or-later | Cargo.toml license |
| `r-efi` | 7.2.0 | transitive | MIT OR Apache-2.0 OR LGPL-2.1-or-later | Cargo.toml license |
| `radium` | 0.7.0 | transitive | MIT | Cargo.toml license |
| `rand` | 0.10.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand` | 0.8.8 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand` | 0.9.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_chacha` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_chacha` | 0.9.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_core` | 0.10.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_core` | 0.6.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_core` | 0.9.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_distr` | 0.6.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rand_pcg` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `range-alloc` | 0.1.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rapidhash` | 4.5.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rav1e` | 0.8.1 | transitive | BSD-2-Clause | Cargo.toml license |
| `ravif` | 0.13.0 | transitive | BSD-3-Clause | Cargo.toml license |
| `raw-cpuid` | 11.6.0 | transitive | MIT | Cargo.toml license |
| `raw-window-handle` | 0.6.2 | transitive | MIT OR Apache-2.0 OR Zlib | Cargo.toml license |
| `raw-window-metal` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rawpointer` | 0.2.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `rayon` | 1.12.0 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `rayon-core` | 1.13.0 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `reborrow` | 0.5.5 | transitive | MIT | Cargo.toml license |
| `recasting` | 0.2.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `redox_syscall` | 0.5.18 | transitive | MIT | Cargo.toml license |
| `redox_users` | 0.5.3 | transitive | MIT | Cargo.toml license |
| `regex` | 1.13.2 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `regex-automata` | 0.4.19 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `regex-lite` | 0.1.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `regex-syntax` | 0.8.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `relative-path` | 1.9.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `renderdoc-sys` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rgb` | 0.8.53 | transitive | MIT | Cargo.toml license |
| `ring` | 0.17.14 | transitive | Apache-2.0 AND ISC | Cargo.toml license |
| `rmp` | 0.8.15 | transitive | MIT | Cargo.toml license |
| `rmp-serde` | 1.3.1 | transitive | MIT | Cargo.toml license |
| `roaring` | 0.11.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rstest` | 0.29.1 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `rstest_macros` | 0.29.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rustc-demangle` | 0.1.28 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `rustc-hash` | 1.1.0 | transitive | Apache-2.0/MIT | Cargo.toml license |
| `rustc-hash` | 2.1.4 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `rustc_apfloat` | 0.2.3+llvm-462a31f5a5ab | transitive | Apache-2.0 WITH LLVM-exception | Cargo.toml license |
| `rustc_version` | 0.4.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rustc_version_runtime` | 0.3.0 | transitive | MIT | Cargo.toml license |
| `rustix` | 0.38.44 | direct | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `rustix` | 1.1.6 | direct | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `rustls` | 0.23.48 | transitive | Apache-2.0 OR ISC OR MIT | Cargo.toml license |
| `rustls-pki-types` | 1.16.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `rustls-webpki` | 0.103.17 | transitive | ISC | Cargo.toml license |
| `rustversion` | 1.0.23 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ryu` | 1.0.23 | transitive | Apache-2.0 OR BSL-1.0 | Cargo.toml license |
| `ryu-js` | 1.0.4 | direct | Apache-2.0 OR BSL-1.0 | Cargo.toml license |
| `safe_arch` | 1.2.0 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `safetensors` | 0.3.3 | transitive | Apache-2.0 | Cargo.toml license |
| `safetensors` | 0.8.0 | transitive | Apache-2.0 | Cargo.toml license |
| `same-file` | 1.0.6 | transitive | Unlicense/MIT | Cargo.toml license |
| `sanitize-filename` | 0.6.0 | transitive | MIT | Cargo.toml license |
| `scoped-tls` | 1.0.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `scopeguard` | 1.2.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `semver` | 1.0.28 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `seq-macro` | 0.3.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde` | 1.0.229 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde_bytes` | 0.11.19 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde_core` | 1.0.229 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde_derive` | 1.0.229 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde_json` | 1.0.157 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `serde_spanned` | 1.1.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `sha1` | 0.10.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `sha1_smol` | 1.0.1 | transitive | BSD-3-Clause | Cargo.toml license |
| `sha2` | 0.10.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `sharded-slab` | 0.1.7 | transitive | MIT | Cargo.toml license |
| `shlex` | 1.3.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `shlex` | 2.0.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `shuttle` | 0.8.1 | transitive | Apache-2.0 | Cargo.toml license |
| `signal-hook-registry` | 1.4.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `simd-adler32` | 0.3.10 | transitive | MIT | Cargo.toml license |
| `simd_helpers` | 0.1.1 | transitive | MIT | Cargo.toml license |
| `simdutf8` | 0.1.5 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `simsimd` | 6.5.16 | transitive | Apache-2.0 | Cargo.toml license |
| `siphasher` | 1.0.4 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `slab` | 0.4.12 | transitive | MIT | Cargo.toml license |
| `slotmap` | 1.1.1 | transitive | Zlib | Cargo.toml license |
| `smallvec` | 1.16.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `softaes` | 0.1.8 | transitive | MIT | Cargo.toml license |
| `spin` | 0.12.3 | transitive | MIT | Cargo.toml license |
| `spirv` | 0.4.0+sdk-1.4.341.0 | transitive | Apache-2.0 | Cargo.toml license |
| `stable_deref_trait` | 1.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `static_assertions` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `strsim` | 0.11.1 | transitive | MIT | Cargo.toml license |
| `strum` | 0.26.3 | transitive | MIT | Cargo.toml license |
| `strum_macros` | 0.26.4 | transitive | MIT | Cargo.toml license |
| `subtle` | 2.6.1 | transitive | BSD-3-Clause | Cargo.toml license |
| `symlink` | 0.1.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `syn` | 2.0.119 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `syn` | 3.0.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `synstructure` | 0.14.0 | transitive | MIT | Cargo.toml license |
| `sysctl` | 0.6.0 | transitive | MIT | Cargo.toml license |
| `sysinfo` | 0.39.6 | transitive | MIT | Cargo.toml license |
| `tap` | 1.0.1 | transitive | MIT | Cargo.toml license |
| `tar` | 0.4.46 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `target-features` | 0.1.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `tch` | 0.22.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `tempfile` | 3.27.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `termcolor` | 1.4.1 | transitive | Unlicense OR MIT | Cargo.toml license |
| `text_placeholder` | 0.5.1 | transitive | MIT | Cargo.toml license |
| `textdistance` | 1.1.2 | transitive | MIT | Cargo.toml license |
| `thiserror` | 1.0.69 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `thiserror` | 2.0.21 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `thiserror-impl` | 1.0.69 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `thiserror-impl` | 2.0.21 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `thread-tree` | 0.3.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `thread_local` | 1.1.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `tiff` | 0.11.3 | transitive | MIT | Cargo.toml license |
| `time` | 0.3.55 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `time-core` | 0.1.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `time-macros` | 0.2.32 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `tiny-keccak` | 2.0.2 | transitive | CC0-1.0 | Cargo.toml license |
| `tinystr` | 0.8.5 | transitive | Unicode-3.0 | Cargo.toml license |
| `tokio` | 1.54.1 | transitive | MIT | Cargo.toml license |
| `tokio-macros` | 2.7.2 | transitive | MIT | Cargo.toml license |
| `toml` | 1.2.3+spec-1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `toml_datetime` | 1.1.3+spec-1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `toml_parser` | 1.1.7+spec-1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `toml_writer` | 1.2.0+spec-1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `torch-sys` | 0.22.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `tracel-llvm-bundler` | 23.1.0-4 | direct | MIT OR Apache-2.0 | Cargo.toml license |
| `tracel-rspirv` | 0.16.1+sdk-1.4.357.0 | transitive | Apache-2.0 | Cargo.toml license |
| `tracing` | 0.1.44 | transitive | MIT | Cargo.toml license |
| `tracing-appender` | 0.2.5 | transitive | MIT | Cargo.toml license |
| `tracing-attributes` | 0.1.31 | transitive | MIT | Cargo.toml license |
| `tracing-core` | 0.1.36 | transitive | MIT | Cargo.toml license |
| `tracing-log` | 0.2.0 | transitive | MIT | Cargo.toml license |
| `tracing-subscriber` | 0.3.23 | transitive | MIT | Cargo.toml license |
| `triple_arena` | 0.15.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `turso` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_core` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_ext` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_macros` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_parser` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_sdk_kit` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_sdk_kit_macros` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_sync_engine` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `turso_sync_sdk_kit` | 0.8.4 | transitive | MIT | Cargo.toml license |
| `twox-hash` | 2.1.5 | transitive | MIT | Cargo.toml license |
| `tynm` | 0.2.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `typenum` | 1.20.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `uncased` | 0.9.10 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `unicode-ident` | 1.0.27 | transitive | (MIT OR Apache-2.0) AND Unicode-3.0 | Cargo.toml license |
| `unicode-segmentation` | 1.13.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `unicode-width` | 0.1.14 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `unicode-width` | 0.2.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `unicode-xid` | 0.2.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `universal-hash` | 0.5.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `unsynn` | 0.3.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `untrusted` | 0.9.0 | transitive | ISC | Cargo.toml license |
| `ureq` | 2.12.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ureq` | 3.6.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `ureq-proto` | 0.7.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `url` | 2.5.9 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `utf16_iter` | 1.1.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `utf8-chars` | 3.0.7 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `utf8-zero` | 0.8.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `utf8_iter` | 1.1.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `utf_types` | 1.0.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `uuid` | 1.29.3 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `v_frame` | 0.3.9 | transitive | BSD-2-Clause | Cargo.toml license |
| `valuable` | 0.1.1 | transitive | MIT | Cargo.toml license |
| `variadics_please` | 2.0.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `version_check` | 0.9.5 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `void` | 1.0.2 | transitive | MIT | Cargo.toml license |
| `walkdir` | 2.5.1 | transitive | Unlicense/MIT | Cargo.toml license |
| `wasi` | 0.11.1+wasi-snapshot-preview1 | transitive | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `wasip2` | 1.0.4+wasi-0.2.12 | transitive | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `wasm-bindgen` | 0.2.130 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wasm-bindgen-futures` | 0.4.80 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wasm-bindgen-macro` | 0.2.130 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wasm-bindgen-macro-support` | 0.2.130 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wasm-bindgen-shared` | 0.2.130 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wayland-sys` | 0.31.11 | transitive | MIT | Cargo.toml license |
| `web-sys` | 0.3.107 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `web-time` | 1.1.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `webpki-roots` | 0.26.11 | transitive | CDLA-Permissive-2.0 | Cargo.toml license |
| `webpki-roots` | 1.0.12 | transitive | CDLA-Permissive-2.0 | Cargo.toml license |
| `weezl` | 0.1.12 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-core` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-core-deps-apple` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-core-deps-emscripten` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-core-deps-windows-linux-android` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-hal` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-naga-bridge` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `wgpu-types` | 30.0.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `which` | 4.4.2 | transitive | MIT | Cargo.toml license |
| `wide` | 1.7.1 | transitive | Zlib OR Apache-2.0 OR MIT | Cargo.toml license |
| `winapi` | 0.3.9 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `winapi-i686-pc-windows-gnu` | 0.4.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `winapi-util` | 0.1.11 | transitive | Unlicense OR MIT | Cargo.toml license |
| `winapi-x86_64-pc-windows-gnu` | 0.4.0 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `windows` | 0.62.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-collections` | 0.3.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-core` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-core` | 0.62.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-future` | 0.3.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-implement` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-implement` | 0.60.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-interface` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-interface` | 0.59.3 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-link` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-link` | 0.101.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-link` | 0.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-numerics` | 0.3.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-result` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-result` | 0.4.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-strings` | 0.100.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-strings` | 0.5.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-sys` | 0.101.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-sys` | 0.52.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-sys` | 0.59.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-sys` | 0.61.2 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-targets` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows-threading` | 0.2.1 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_aarch64_gnullvm` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_aarch64_msvc` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_i686_gnu` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_i686_gnullvm` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_i686_msvc` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_x86_64_gnu` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_x86_64_gnullvm` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `windows_x86_64_msvc` | 0.52.6 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `winnow` | 1.0.5 | transitive | MIT | Cargo.toml license |
| `wit-bindgen` | 0.57.1 | transitive | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | Cargo.toml license |
| `wrapcenum-derive` | 0.4.1 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `write16` | 1.0.0 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `writeable` | 0.6.4 | transitive | Unicode-3.0 | Cargo.toml license |
| `wyz` | 0.5.1 | transitive | MIT | Cargo.toml license |
| `xattr` | 1.7.0 | transitive | MIT OR Apache-2.0 | Cargo.toml license |
| `xml-rs` | 0.8.29 | transitive | MIT | Cargo.toml license |
| `xxhash-rust` | 0.8.21 | transitive | BSL-1.0 | Cargo.toml license |
| `y4m` | 0.8.0 | transitive | MIT | Cargo.toml license |
| `yoke` | 0.8.4 | transitive | Unicode-3.0 | Cargo.toml license |
| `yoke-derive` | 0.8.4 | transitive | Unicode-3.0 | Cargo.toml license |
| `zerocopy` | 0.8.66 | transitive | BSD-2-Clause OR Apache-2.0 OR MIT | Cargo.toml license |
| `zerocopy-derive` | 0.8.66 | transitive | BSD-2-Clause OR Apache-2.0 OR MIT | Cargo.toml license |
| `zerofrom` | 0.1.8 | transitive | Unicode-3.0 | Cargo.toml license |
| `zerofrom-derive` | 0.1.8 | transitive | Unicode-3.0 | Cargo.toml license |
| `zeroize` | 1.9.2 | transitive | Apache-2.0 OR MIT | Cargo.toml license |
| `zerotrie` | 0.2.5 | transitive | Unicode-3.0 | Cargo.toml license |
| `zerovec` | 0.11.9 | transitive | Unicode-3.0 | Cargo.toml license |
| `zerovec-derive` | 0.11.7 | transitive | Unicode-3.0 | Cargo.toml license |
| `zip` | 0.6.6 | transitive | MIT | Cargo.toml license |
| `zlib-rs` | 0.6.9 | transitive | Zlib | Cargo.toml license |
| `zmij` | 1.0.23 | transitive | MIT | Cargo.toml license |
| `zstd` | 0.11.2+zstd.1.5.2 | transitive | MIT | Cargo.toml license |
| `zstd-safe` | 5.0.2+zstd.1.5.2 | transitive | MIT/Apache-2.0 | Cargo.toml license |
| `zstd-sys` | 2.2.0+zstd.1.6.0 | transitive | BSD-3-Clause AND BSD-2-Clause | Cargo.toml license |
| `zune-core` | 0.5.4 | transitive | MIT OR Apache-2.0 OR Zlib | Cargo.toml license |
| `zune-inflate` | 0.2.54 | transitive | MIT OR Apache-2.0 OR Zlib | Cargo.toml license |
| `zune-jpeg` | 0.5.15 | transitive | MIT OR Apache-2.0 OR Zlib | Cargo.toml license |

## Tool archives (1)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `pmd` | 7.30.0 | direct | review | LICENSE is not exactly one standard licence text |

## npm packages (96)

| Package | Version | Relation | Licence | Read from |
|---|---|---|---|---|
| `@fontsource-variable/inter` | 5.3.1 | direct | OFL-1.1 | package-lock.json license |
| `@fontsource/jetbrains-mono` | 5.3.1 | direct | OFL-1.1 | package-lock.json license |
| `@shikijs/core` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/engine-javascript` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/engine-oniguruma` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/langs` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/primitive` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/themes` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/types` | 4.6.1 | transitive | MIT | package-lock.json license |
| `@shikijs/vscode-textmate` | 10.1.0 | transitive | MIT | package-lock.json license |
| `@types/hast` | 3.0.5 | transitive | MIT | package-lock.json license |
| `@types/mdast` | 4.0.4 | transitive | MIT | package-lock.json license |
| `@types/unist` | 3.0.3 | transitive | MIT | package-lock.json license |
| `@ungap/structured-clone` | 1.4.0 | transitive | ISC | package-lock.json license |
| `animejs` | 5.0.0 | direct | MIT | package-lock.json license |
| `ccount` | 2.0.1 | transitive | MIT | package-lock.json license |
| `character-entities-html4` | 2.1.0 | transitive | MIT | package-lock.json license |
| `character-entities-legacy` | 3.0.0 | transitive | MIT | package-lock.json license |
| `comma-separated-tokens` | 2.0.3 | transitive | MIT | package-lock.json license |
| `commander` | 7.2.0 | transitive | MIT | package-lock.json license |
| `d3` | 7.9.2 | direct | ISC | package-lock.json license |
| `d3-array` | 3.2.5 | transitive | ISC | package-lock.json license |
| `d3-axis` | 3.0.1 | transitive | ISC | package-lock.json license |
| `d3-brush` | 3.0.1 | transitive | ISC | package-lock.json license |
| `d3-chord` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-color` | 3.1.1 | transitive | ISC | package-lock.json license |
| `d3-contour` | 4.0.3 | transitive | ISC | package-lock.json license |
| `d3-delaunay` | 6.0.6 | transitive | ISC | package-lock.json license |
| `d3-dispatch` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-drag` | 3.0.1 | transitive | ISC | package-lock.json license |
| `d3-dsv` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-ease` | 3.0.2 | transitive | BSD-3-Clause | package-lock.json license |
| `d3-fetch` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-force` | 3.0.1 | transitive | ISC | package-lock.json license |
| `d3-format` | 3.1.3 | transitive | ISC | package-lock.json license |
| `d3-geo` | 3.1.2 | transitive | ISC | package-lock.json license |
| `d3-hierarchy` | 3.1.3 | transitive | ISC | package-lock.json license |
| `d3-interpolate` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-path` | 3.1.1 | transitive | ISC | package-lock.json license |
| `d3-polygon` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-quadtree` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-random` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-scale` | 4.0.3 | transitive | ISC | package-lock.json license |
| `d3-scale-chromatic` | 3.1.1 | transitive | ISC | package-lock.json license |
| `d3-selection` | 3.0.1 | transitive | ISC | package-lock.json license |
| `d3-shape` | 3.2.1 | transitive | ISC | package-lock.json license |
| `d3-time` | 3.1.1 | transitive | ISC | package-lock.json license |
| `d3-time-format` | 4.1.1 | transitive | ISC | package-lock.json license |
| `d3-timer` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-transition` | 3.0.2 | transitive | ISC | package-lock.json license |
| `d3-zoom` | 3.0.1 | transitive | ISC | package-lock.json license |
| `delaunator` | 5.1.0 | transitive | ISC | package-lock.json license |
| `dequal` | 2.0.3 | transitive | MIT | package-lock.json license |
| `devlop` | 1.1.0 | transitive | MIT | package-lock.json license |
| `hast-util-to-html` | 9.0.7 | transitive | MIT | package-lock.json license |
| `hast-util-whitespace` | 3.0.0 | transitive | MIT | package-lock.json license |
| `html-void-elements` | 3.0.0 | transitive | MIT | package-lock.json license |
| `iconv-lite` | 0.6.3 | transitive | MIT | package-lock.json license |
| `internmap` | 2.0.3 | transitive | ISC | package-lock.json license |
| `jscpd` | 5.4.3 | direct | MIT | package-lock.json license |
| `jscpd-darwin-arm64` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-darwin-x64` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-linux-arm64-gnu` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-linux-arm64-musl` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-linux-x64-gnu` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-linux-x64-musl` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-windows-arm64-msvc` | 5.4.3 | transitive | MIT | package-lock.json license |
| `jscpd-windows-x64-msvc` | 5.4.3 | transitive | MIT | package-lock.json license |
| `mdast-util-to-hast` | 13.2.2 | transitive | MIT | package-lock.json license |
| `micromark-util-character` | 2.1.1 | transitive | MIT | package-lock.json license |
| `micromark-util-encode` | 2.0.1 | transitive | MIT | package-lock.json license |
| `micromark-util-sanitize-uri` | 2.0.1 | transitive | MIT | package-lock.json license |
| `micromark-util-symbol` | 2.0.1 | transitive | MIT | package-lock.json license |
| `micromark-util-types` | 2.0.3 | transitive | MIT | package-lock.json license |
| `oniguruma-parser` | 0.12.2 | transitive | MIT | package-lock.json license |
| `oniguruma-to-es` | 4.3.6 | transitive | MIT | package-lock.json license |
| `property-information` | 7.2.0 | transitive | MIT | package-lock.json license |
| `regex` | 6.1.0 | transitive | MIT | package-lock.json license |
| `regex-recursion` | 6.0.2 | transitive | MIT | package-lock.json license |
| `regex-utilities` | 2.3.0 | transitive | MIT | package-lock.json license |
| `robust-predicates` | 3.0.3 | transitive | Unlicense | package-lock.json license |
| `rw` | 1.3.3 | transitive | BSD-3-Clause | package-lock.json license |
| `safer-buffer` | 2.1.2 | transitive | MIT | package-lock.json license |
| `shiki` | 4.6.1 | direct | MIT | package-lock.json license |
| `space-separated-tokens` | 2.0.2 | transitive | MIT | package-lock.json license |
| `stringify-entities` | 4.0.5 | transitive | MIT | package-lock.json license |
| `temml` | 0.14.0 | direct | MIT | package-lock.json license |
| `trim-lines` | 3.0.1 | transitive | MIT | package-lock.json license |
| `unist-util-is` | 6.0.1 | transitive | MIT | package-lock.json license |
| `unist-util-position` | 5.0.0 | transitive | MIT | package-lock.json license |
| `unist-util-stringify-position` | 4.0.0 | transitive | MIT | package-lock.json license |
| `unist-util-visit` | 5.2.0 | transitive | MIT | package-lock.json license |
| `unist-util-visit-parents` | 6.1.0 | transitive | MIT | package-lock.json license |
| `vfile` | 6.0.3 | transitive | MIT | package-lock.json license |
| `vfile-message` | 4.0.4 | transitive | MIT | package-lock.json license |
| `zwitch` | 2.0.4 | transitive | MIT | package-lock.json license |
