# Native command reference

Generated from the component registry. Run commands from the repository root.
These fixed commands, not a language tool's default invocation, define scoped checks.
A scoped check is not release validation.
C++ builds request 16 build jobs by default, separately from CPU affinity,
concurrent check commands and each target tool's own parallelism.
Local native builds may use CMake's explicit --parallel JOBS override;
registered checks retain the exact commands listed below.
Ordinary HIP/Kokkos builds and GPU presets accept ROCM_PATH as an absolute SDK directory;
when unset, the standard ROCm installation is used. Invalid explicit locations refuse without
fallback; SDK/tool pins stay unchanged.
Use --fresh when changing an existing CMake tree's SDK/compiler. Kokkos is found through
the standard Kokkos_ROOT package variable. Integrated coverage still authenticates
its fixed ROCm root separately. Ordinary relocation is not coverage qualification
or device qualification.
Export COMPARISON_REF as the actual change base before running duplication checks.
The command refuses a missing base; it never assumes HEAD^ covers the entire change.

## cpp_hip

build:

```sh
cmake --fresh -S src/cpp/hip -B build/cpp-hip/gate-device-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DKAMERTON_ENABLE_HIP_HARD_SEAM=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/cpp-hip/gate-device-release --parallel 10
cmake --fresh -S src/cpp/hip -B build/cpp-hip/gate-host-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/cpp-hip/gate-host-release --parallel 10
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
cmake -S src/cpp/hip -B build/cpp-hip/gate-host -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-hip/gate-host --target cpp_format_check --parallel 10
```

lint:

```sh
cmake -S src/cpp/hip -B build/cpp-hip/gate-host -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-hip/gate-host --target cpp_tidy_check --parallel 10
cmake -S src/cpp/hip -B build/cpp-hip/gate-device -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DKAMERTON_ENABLE_HIP_HARD_SEAM=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-hip/gate-device --target cpp_tidy_check --parallel 10
```

test:

```sh
ctest --test-dir build/cpp-hip/gate-host-release --output-on-failure
ctest --test-dir build/cpp-hip/gate-device-release --output-on-failure
```

typecheck:

```sh
cmake -S src/cpp/hip -B build/cpp-hip/gate-host -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-hip/gate-host --parallel 10
```

## cpp_kokkos

build:

```sh
cmake --fresh -S src/cpp/kokkos -B build/cpp-kokkos/gate-device-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=OFF
cmake --build build/cpp-kokkos/gate-device-release --parallel 10
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
cmake -S src/cpp/kokkos -B build/cpp-kokkos/gate-device -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-kokkos/gate-device --target cpp_kokkos_format_check --parallel 10
```

lint:

```sh
cmake -S src/cpp/kokkos -B build/cpp-kokkos/gate-device -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-kokkos/gate-device --target cpp_kokkos_tidy_check --parallel 10
```

test:

```sh
ctest --test-dir build/cpp-kokkos/gate-device-release --output-on-failure
```

typecheck:

```sh
cmake -S src/cpp/kokkos -B build/cpp-kokkos/gate-device -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_TOOLCHAIN_FILE=../configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CLANG_TIDY=ON
cmake --build build/cpp-kokkos/gate-device --parallel 10
```

## dotnet_educational

build:

```sh
dotnet build src/dotnet/Kamerton.slnx --configuration Release --nologo -p:ContinuousIntegrationBuild=true -p:Deterministic=true -p:RunAnalyzers=true -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false --no-restore
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
dotnet csharpier check src/dotnet
dotnet format style src/dotnet/Kamerton.Educational.slnx --verify-no-changes --no-restore
dotnet format analyzers src/dotnet/Kamerton.Educational.slnx --verify-no-changes --no-restore
```

lint:

```sh
dotnet build src/dotnet/Kamerton.slnx --no-restore --nologo -p:RunAnalyzers=true -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

test:

```sh
dotnet test src/dotnet/Kamerton.Educational.Tests/Kamerton.Educational.Tests.csproj --configuration Release --no-build --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
dotnet test src/dotnet/Kamerton.DataTypes.Tests/Kamerton.DataTypes.Tests.csproj --configuration Release --no-build --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
dotnet test src/dotnet/Kamerton.RandomNumberGeneration.Tests/Kamerton.RandomNumberGeneration.Tests.csproj --configuration Release --no-build --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
dotnet test src/dotnet/Kamerton.TensorPack.Tests/Kamerton.TensorPack.Tests.csproj --configuration Release --no-build --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

typecheck:

```sh
dotnet build src/dotnet/Kamerton.slnx --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

## dotnet_optimized

build:

```sh
dotnet build src/dotnet/Kamerton.slnx --configuration Release --nologo -p:ContinuousIntegrationBuild=true -p:Deterministic=true -p:RunAnalyzers=true -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false --no-restore
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
dotnet csharpier check src/dotnet
dotnet format style src/dotnet/Kamerton.Optimized.slnx --verify-no-changes --no-restore
dotnet format analyzers src/dotnet/Kamerton.Optimized.slnx --verify-no-changes --no-restore
```

lint:

```sh
dotnet build src/dotnet/Kamerton.slnx --no-restore --nologo -p:RunAnalyzers=true -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

test:

```sh
dotnet test src/dotnet/Kamerton.Optimized.Tests/Kamerton.Optimized.Tests.csproj --configuration Release --no-build --no-restore --nologo --filter 'Category!=Allocation' -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
dotnet test src/dotnet/Kamerton.Optimized.Tests/Kamerton.Optimized.Tests.csproj --configuration Release --no-build --no-restore --nologo --filter Category=Allocation -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

typecheck:

```sh
dotnet build src/dotnet/Kamerton.slnx --no-restore --nologo -p:TreatWarningsAsErrors=true -p:UseSharedCompilation=false -nodeReuse:false
```

## julia

build:

```sh
cmake -S src/julia/Kamerton/deps/reactant_hip_target -B build/reactant-hip-target -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../../../../cpp/configuration/cmake/rocm_toolchain.cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKAMERTON_ENABLE_CXX_COVERAGE=OFF
cmake --build build/reactant-hip-target --parallel 1
env REACTANT_GPU=none REACTANT_GPU_VERSION=none JULIA_LOAD_PATH=@:src/julia/Kamerton/environments/reactant:src/julia/Kamerton:@stdlib JULIA_PKG_OFFLINE=true JULIA_NUM_THREADS=1 julia --optimize=2 --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/quality src/julia/Kamerton/quality.jl build
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
clang-format --dry-run --Werror src/julia/Kamerton/deps/reactant_hip_target/target.cpp
env REACTANT_GPU=none REACTANT_GPU_VERSION=none JULIA_LOAD_PATH=@:src/julia/Kamerton/environments/reactant:src/julia/Kamerton:@stdlib JULIA_PKG_OFFLINE=true JULIA_NUM_THREADS=1 julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/quality src/julia/Kamerton/quality.jl format
```

lint:

```sh
cmake --build build/reactant-hip-target --target reactant_hip_target_tidy --parallel 10
env OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH=@:src/julia/Kamerton:@stdlib JULIA_PKG_OFFLINE=true JULIA_NUM_THREADS=1 julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/quality src/julia/Kamerton/quality.jl lint
```

test:

```sh
env JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_OFFLINE=true julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton src/julia/Kamerton/test/shared_runtests.jl
env JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_OFFLINE=true julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton src/julia/Kamerton/test/reactant_host_runtests.jl
env JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_OFFLINE=true HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= REACTANT_GPU=none REACTANT_GPU_VERSION=none julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/reactant src/julia/Kamerton/test/calibrated/cpu_enzyme_runtests.jl
env JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_OFFLINE=true HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= REACTANT_GPU=none REACTANT_GPU_VERSION=none KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=cpu julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/reactant src/julia/Kamerton/test/reactant/runtests.jl
env -u REACTANT_GPU -u REACTANT_GPU_VERSION JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_OFFLINE=true KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm XLA_REACTANT_GPU_PREALLOCATE=false julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/reactant src/julia/Kamerton/test/reactant/rocm_runtests.jl
```

typecheck:

```sh
env REACTANT_GPU=none REACTANT_GPU_VERSION=none JULIA_LOAD_PATH=@:src/julia/Kamerton/environments/reactant:src/julia/Kamerton:@stdlib JULIA_PKG_OFFLINE=true JULIA_NUM_THREADS=1 julia -L src/julia/Kamerton/reactant_deprecation_guard.jl --depwarn=yes --startup-file=no --history-file=no --threads=1 --compiled-modules=no --project=src/julia/Kamerton/environments/quality src/julia/Kamerton/quality.jl deprecations reactant_xla
env OPENBLAS_NUM_THREADS=1 REACTANT_GPU=none REACTANT_GPU_VERSION=none JULIA_LOAD_PATH=@:src/julia/Kamerton/environments/reactant:src/julia/Kamerton:@stdlib JULIA_PKG_OFFLINE=true JULIA_NUM_THREADS=1 julia --depwarn=error --startup-file=no --history-file=no --threads=1 --compiled-modules=existing --project=src/julia/Kamerton/environments/quality src/julia/Kamerton/quality.jl typecheck all
```

## mojo

build:

```sh
make -f src/mojo/Makefile Release
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
make -f src/mojo/Makefile format-mojo
```

lint:

```sh
make -f src/mojo/Makefile lint-mojo-native
```

test:

```sh
make -f src/mojo/Makefile test-mojo-cpu-gates
make -f src/mojo/Makefile test-mojo-gpu-gates
```

typecheck:

```sh
make -f src/mojo/Makefile typecheck-mojo-engine
```

## python_iree

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_iree/runtime/bin PYTHONPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/iree MYPYPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_iree/runtime/bin/python -m ruff format --check --no-cache src/python/iree/src src/python/iree/tests src/python/shared/src
```

lint:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_iree/runtime/bin PYTHONPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/iree MYPYPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_iree/runtime/bin/python -m ruff check --no-cache src/python/iree/src src/python/iree/tests src/python/shared/src
```

test:

```sh
env -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u MKL_NUM_THREADS -u VECLIB_MAXIMUM_THREADS OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/iree PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TZ=UTC JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false build/quality/python_iree/runtime/bin/python -m pytest -c src/python/iree/pyproject.toml -p no:cacheprovider --strict-config --strict-markers -W error -rA -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' src/python/iree/tests
```

typecheck:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_iree/runtime/bin PYTHONPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/iree MYPYPATH=src/python/iree/src:src/python/iree/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_iree/runtime/bin/python -m mypy --config-file src/python/iree/pyproject.toml --strict --warn-unreachable --cache-dir=/dev/null src/python/iree/src src/python/iree/tests src/python/shared/src
```

## python_jax

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_jax/runtime/bin PYTHONPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/jax MYPYPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_jax/runtime/bin/python -m ruff format --check --no-cache src/python/jax/src src/python/jax/tests src/python/shared/src
```

lint:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_jax/runtime/bin PYTHONPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/jax MYPYPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_jax/runtime/bin/python -m ruff check --no-cache src/python/jax/src src/python/jax/tests src/python/shared/src
```

test:

```sh
env -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u MKL_NUM_THREADS -u VECLIB_MAXIMUM_THREADS OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/jax PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TZ=UTC CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false build/quality/python_jax/runtime/bin/python -m pytest -c src/python/jax/pyproject.toml -p no:cacheprovider --strict-config --strict-markers -W error -rA -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -p xdist -n 8 --dist loadscope -m 'not rocm' src/python/jax/tests
env -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u MKL_NUM_THREADS -u VECLIB_MAXIMUM_THREADS -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/jax PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TZ=UTC JAX_ENABLE_X64=1 JAX_PLATFORMS=rocm OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false build/quality/python_jax/runtime/bin/python -m pytest -c src/python/jax/pyproject.toml -p no:cacheprovider --strict-config --strict-markers -W error -rA -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -m rocm src/python/jax/tests
```

typecheck:

```sh
env -i PIP_NO_INDEX=1 PATH=build/quality/python_jax/runtime/bin PYTHONPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/test-harness/tests:src/python/jax MYPYPATH=src/python/jax/src:src/python/jax/tests:src/python/shared/src:canonical-reference/src:tools/quality/src:tools/test-harness/src:tools/test-harness/tests PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= LC_ALL=C.UTF-8 TZ=UTC PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL= JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/quality/python_jax/runtime/bin/python -m mypy --config-file src/python/jax/pyproject.toml --strict --warn-unreachable --cache-dir=/dev/null src/python/jax/src src/python/jax/tests src/python/shared/src
```

## python_triton

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
.venv/bin/python -m ruff format --check --no-cache src/python/triton/src src/python/triton/tests src/python/shared/src
```

lint:

```sh
.venv/bin/python -m ruff check --no-cache src/python/triton/src src/python/triton/tests src/python/shared/src
```

test:

```sh
rm -rf -- build/coverage/python_triton/triton-cache
env -u ALLOW_LHS_TMEM_LAYOUT_CONVERSION -u AMDGCN_ANALYZE_SMALL_TENSOR_RANGE -u AMDGCN_ENABLE_DUMP -u AMDGCN_SCALARIZE_PACKED_FOPS -u AMDGCN_USE_BUFFER_ATOMICS -u AMDGCN_USE_BUFFER_OPS -u AMD_SERIALIZE_COPY -u AMD_SERIALIZE_KERNEL -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u CC -u CUDA_VISIBLE_DEVICES -u CXX -u DISABLE_LLVM_OPT -u DISABLE_MMA_V3 -u DISABLE_MMA_V5 -u DISABLE_PTXAS_OPT -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u GPU_DEVICE_ORDINAL -u HIP_LAUNCH_BLOCKING -u HIP_PATH -u HIP_VISIBLE_DEVICES -u HSA_OVERRIDE_GFX_VERSION -u HSA_XNACK -u LD_LIBRARY_PATH -u LD_PRELOAD -u LLVM_ENABLE_TIMING -u LLVM_EXTRACT_DI_LOCAL_VARIABLES -u LLVM_IR_ENABLE_DUMP -u LLVM_PASS_PLUGIN_PATH -u MKL_NUM_THREADS -u MLIR_DISABLE_MULTITHREADING -u MLIR_DUMP_PATH -u MLIR_ENABLE_DIAGNOSTICS -u MLIR_ENABLE_DUMP -u MLIR_ENABLE_TIMING -u NVPTX_ENABLE_DUMP -u OMP_NUM_THREADS -u PYTORCH_ALLOC_CONF -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_HIP_ALLOC_CONF -u PYTORCH_NO_CUDA_MEMORY_CACHING -u PYTORCH_NO_HIP_MEMORY_CACHING -u PYTORCH_NVML_BASED_CUDA_CHECK -u PYTORCH_TUNABLEOP_BLAS_LOG -u PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT -u PYTORCH_TUNABLEOP_ENABLED -u PYTORCH_TUNABLEOP_FILENAME -u PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED -u PYTORCH_TUNABLEOP_ICACHE_FLUSH_ENABLED -u PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS -u PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS -u PYTORCH_TUNABLEOP_MAX_WARMUP_DURATION_MS -u PYTORCH_TUNABLEOP_MAX_WARMUP_ITERATIONS -u PYTORCH_TUNABLEOP_NUMERICAL_CHECK -u PYTORCH_TUNABLEOP_RECORD_UNTUNED -u PYTORCH_TUNABLEOP_ROCBLAS_ENABLED -u PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE -u PYTORCH_TUNABLEOP_TUNING -u PYTORCH_TUNABLEOP_UNTUNED_FILENAME -u PYTORCH_TUNABLEOP_VERBOSE -u PYTORCH_TUNABLEOP_VERBOSE_FILENAME -u PYTORCH_USE_CUDA_DSA -u ROCM_HOME -u ROCM_PATH -u ROCR_VISIBLE_DEVICES -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE -u TORCH_BLAS_PREFER_CUBLASLT -u TORCH_BLAS_PREFER_HIPBLASLT -u TORCH_CUDA_SANITIZER -u TORCH_DEVICE_BACKEND_AUTOLOAD -u TORCH_MKLDNN_MATMUL_MIN_DIM -u TORCH_MKLDNN_MATMUL_MIN_SIZE -u TORCH_USE_RTLD_GLOBAL -u TRITON_ALLOW_NON_CONSTEXPR_GLOBALS -u TRITON_AMD_CODEGEN_PATH -u TRITON_BACKENDS_IN_TREE -u TRITON_CACHE_AUTOTUNING -u TRITON_CACHE_MANAGER -u TRITON_CONSAN_INIT_ALLOCATIONS -u TRITON_DEBUG -u TRITON_DEFAULT_BACKEND -u TRITON_DEFAULT_FP_FUSION -u TRITON_DISABLE_LINE_INFO -u TRITON_DUMP_MIR -u TRITON_ENABLE_ASAN -u TRITON_ENABLE_EXPERIMENTAL_CONSAN -u TRITON_ENABLE_LLVM_DEBUG -u TRITON_F32_DEFAULT -u TRITON_FORCE_DISABLE_FP_FUSION -u TRITON_FPSAN_HOMOMORPHIC_CASTS -u TRITON_FRONT_END_DEBUGGING -u TRITON_HIP_USE_ASYNC_COPY -u TRITON_HIP_USE_BLOCK_PINGPONG -u TRITON_HIP_USE_COEXEC_SCHEDULER -u TRITON_HIP_USE_EXPERT_SCHEDULING -u TRITON_HIP_USE_IN_THREAD_TRANSPOSE -u TRITON_INSTRUMENTATION_MODE -u TRITON_INTERPRET -u TRITON_KERNEL_OVERRIDE -u TRITON_LIBHIP_PATH -u TRITON_LLVM_DEBUG_ONLY -u TRITON_OVERRIDE_ARCH -u TRITON_PARTITION_SCHEDULING_DUMP_DATA_ONLY -u TRITON_PARTITION_SCHEDULING_DUMP_LOOP_ONLY -u TRITON_PARTITION_SCHEDULING_ENABLE_DUMP_DOT -u TRITON_PLUGIN_PATHS -u TRITON_PLUGIN_VERSION_CHECK -u TRITON_REMOTE_CACHE_BACKEND -u TRITON_STORE_BINARY_ONLY -u TRITON_SWAP_MIR -u TRITON_SWAP_MIR_ENABLE_MISCHED -u USE_IR_LOC -u VECLIB_MAXIMUM_THREADS OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache TZ=UTC .venv/bin/python -m pytest -p no:cacheprovider --strict-config --strict-markers -W error -ra -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -p xdist -n 8 --dist loadscope -m 'not rocm' src/python/triton/tests
env -u ALLOW_LHS_TMEM_LAYOUT_CONVERSION -u AMDGCN_ANALYZE_SMALL_TENSOR_RANGE -u AMDGCN_ENABLE_DUMP -u AMDGCN_SCALARIZE_PACKED_FOPS -u AMDGCN_USE_BUFFER_ATOMICS -u AMDGCN_USE_BUFFER_OPS -u AMD_SERIALIZE_COPY -u AMD_SERIALIZE_KERNEL -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u CC -u CUDA_VISIBLE_DEVICES -u CXX -u DISABLE_LLVM_OPT -u DISABLE_MMA_V3 -u DISABLE_MMA_V5 -u DISABLE_PTXAS_OPT -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u GPU_DEVICE_ORDINAL -u HIP_LAUNCH_BLOCKING -u HIP_PATH -u HIP_VISIBLE_DEVICES -u HSA_OVERRIDE_GFX_VERSION -u HSA_XNACK -u LD_LIBRARY_PATH -u LD_PRELOAD -u LLVM_ENABLE_TIMING -u LLVM_EXTRACT_DI_LOCAL_VARIABLES -u LLVM_IR_ENABLE_DUMP -u LLVM_PASS_PLUGIN_PATH -u MKL_NUM_THREADS -u MLIR_DISABLE_MULTITHREADING -u MLIR_DUMP_PATH -u MLIR_ENABLE_DIAGNOSTICS -u MLIR_ENABLE_DUMP -u MLIR_ENABLE_TIMING -u NVPTX_ENABLE_DUMP -u OMP_NUM_THREADS -u PYTORCH_ALLOC_CONF -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_HIP_ALLOC_CONF -u PYTORCH_NO_CUDA_MEMORY_CACHING -u PYTORCH_NO_HIP_MEMORY_CACHING -u PYTORCH_NVML_BASED_CUDA_CHECK -u PYTORCH_TUNABLEOP_BLAS_LOG -u PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT -u PYTORCH_TUNABLEOP_ENABLED -u PYTORCH_TUNABLEOP_FILENAME -u PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED -u PYTORCH_TUNABLEOP_ICACHE_FLUSH_ENABLED -u PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS -u PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS -u PYTORCH_TUNABLEOP_MAX_WARMUP_DURATION_MS -u PYTORCH_TUNABLEOP_MAX_WARMUP_ITERATIONS -u PYTORCH_TUNABLEOP_NUMERICAL_CHECK -u PYTORCH_TUNABLEOP_RECORD_UNTUNED -u PYTORCH_TUNABLEOP_ROCBLAS_ENABLED -u PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE -u PYTORCH_TUNABLEOP_TUNING -u PYTORCH_TUNABLEOP_UNTUNED_FILENAME -u PYTORCH_TUNABLEOP_VERBOSE -u PYTORCH_TUNABLEOP_VERBOSE_FILENAME -u PYTORCH_USE_CUDA_DSA -u ROCM_HOME -u ROCM_PATH -u ROCR_VISIBLE_DEVICES -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE -u TORCH_BLAS_PREFER_CUBLASLT -u TORCH_BLAS_PREFER_HIPBLASLT -u TORCH_CUDA_SANITIZER -u TORCH_DEVICE_BACKEND_AUTOLOAD -u TORCH_MKLDNN_MATMUL_MIN_DIM -u TORCH_MKLDNN_MATMUL_MIN_SIZE -u TORCH_USE_RTLD_GLOBAL -u TRITON_ALLOW_NON_CONSTEXPR_GLOBALS -u TRITON_AMD_CODEGEN_PATH -u TRITON_BACKENDS_IN_TREE -u TRITON_CACHE_AUTOTUNING -u TRITON_CACHE_MANAGER -u TRITON_CONSAN_INIT_ALLOCATIONS -u TRITON_DEBUG -u TRITON_DEFAULT_BACKEND -u TRITON_DEFAULT_FP_FUSION -u TRITON_DISABLE_LINE_INFO -u TRITON_DUMP_MIR -u TRITON_ENABLE_ASAN -u TRITON_ENABLE_EXPERIMENTAL_CONSAN -u TRITON_ENABLE_LLVM_DEBUG -u TRITON_F32_DEFAULT -u TRITON_FORCE_DISABLE_FP_FUSION -u TRITON_FPSAN_HOMOMORPHIC_CASTS -u TRITON_FRONT_END_DEBUGGING -u TRITON_HIP_USE_ASYNC_COPY -u TRITON_HIP_USE_BLOCK_PINGPONG -u TRITON_HIP_USE_COEXEC_SCHEDULER -u TRITON_HIP_USE_EXPERT_SCHEDULING -u TRITON_HIP_USE_IN_THREAD_TRANSPOSE -u TRITON_INSTRUMENTATION_MODE -u TRITON_INTERPRET -u TRITON_KERNEL_OVERRIDE -u TRITON_LIBHIP_PATH -u TRITON_LLVM_DEBUG_ONLY -u TRITON_OVERRIDE_ARCH -u TRITON_PARTITION_SCHEDULING_DUMP_DATA_ONLY -u TRITON_PARTITION_SCHEDULING_DUMP_LOOP_ONLY -u TRITON_PARTITION_SCHEDULING_ENABLE_DUMP_DOT -u TRITON_PLUGIN_PATHS -u TRITON_PLUGIN_VERSION_CHECK -u TRITON_REMOTE_CACHE_BACKEND -u TRITON_STORE_BINARY_ONLY -u TRITON_SWAP_MIR -u TRITON_SWAP_MIR_ENABLE_MISCHED -u USE_IR_LOC -u VECLIB_MAXIMUM_THREADS OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache TZ=UTC build/quality/python_triton/runtime/bin/python -m pytest -p no:cacheprovider --strict-config --strict-markers -W error -ra -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -m rocm src/python/triton/tests
```

typecheck:

```sh
env -C src/python/triton -u PYTHONPATH -u MYPYPATH PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 ../../../.venv/bin/python -m mypy --cache-dir=/dev/null src tests ../shared/src
```

## rust_burn

build:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 build --manifest-path src/rust/Cargo.toml -p kamerton-burn -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --no-default-features --features kamerton-burn/cpu,kamerton-burn/fusion,kamerton-burn/rocm,kamerton-cubecl/hip --locked --offline --target x86_64-unknown-linux-gnu --release
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env CARGO_TARGET_DIR=build/rust cargo +1.100.1 fmt --manifest-path src/rust/Cargo.toml -p kamerton-burn -- --check
```

lint:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion,rocm --locked --offline --target x86_64-unknown-linux-gnu --all-targets -- -D warnings
```

test:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion --locked --offline --target x86_64-unknown-linux-gnu --lib
env CARGO_TARGET_DIR=build/rust-release-test 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion,rocm --locked --offline --target x86_64-unknown-linux-gnu --all-targets --release
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion,rocm --locked --offline --target x86_64-unknown-linux-gnu --doc
```

typecheck:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 check --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion,rocm --locked --offline --target x86_64-unknown-linux-gnu --all-targets
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 doc --manifest-path src/rust/Cargo.toml -p kamerton-burn --no-default-features --features cpu,fusion,rocm --locked --offline --target x86_64-unknown-linux-gnu --no-deps --document-private-items
```

## rust_cubecl

build:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 build --manifest-path src/rust/Cargo.toml -p kamerton-burn -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --no-default-features --features kamerton-burn/cpu,kamerton-burn/fusion,kamerton-burn/rocm,kamerton-cubecl/hip --locked --offline --target x86_64-unknown-linux-gnu --release
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env CARGO_TARGET_DIR=build/rust cargo +1.100.1 fmt --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs -- --check
rustup run 1.100.1 rustfmt --edition 2021 --config skip_children=true --check vendor/cubecl-hip-sys-7.14.6085003/build.rs vendor/cubecl-hip-sys-7.14.6085003/src/dynamic.rs vendor/cubecl-hip-sys-7.14.6085003/src/lib.rs vendor/cubecl-hip-sys-7.14.6085003/src/bindings/mod.rs
```

lint:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs -p cubecl-hip-sys --features hip --locked --offline --target x86_64-unknown-linux-gnu --all-targets -- -D warnings
```

test:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --no-default-features --locked --offline --target x86_64-unknown-linux-gnu --lib
env CARGO_TARGET_DIR=build/rust-release-test 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --features hip --locked --offline --target x86_64-unknown-linux-gnu --all-targets --release
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --features hip --locked --offline --target x86_64-unknown-linux-gnu --doc
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p cubecl-hip-sys --locked --offline --target x86_64-unknown-linux-gnu --lib when_runtime_abi_is_selected_tests -- --test-threads=1
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p cubecl-hip-sys --locked --offline --target x86_64-unknown-linux-gnu --lib --release when_runtime_abi_is_selected_tests -- --test-threads=1
```

typecheck:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 check --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --features hip --locked --offline --target x86_64-unknown-linux-gnu --all-targets
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 doc --manifest-path src/rust/Cargo.toml -p kamerton-cubecl -p kamerton-device-support -p kamerton-native-inputs --features hip --locked --offline --target x86_64-unknown-linux-gnu --no-deps --document-private-items
```

## rust_educational

build:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 build --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-optimized -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --release --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust RUSTFLAGS=-Dwarnings cargo +1.100.1 build --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack --release --locked --offline --target wasm32-unknown-unknown
env CARGO_TARGET_DIR=build/wasm-educational RUSTFLAGS=-Dwarnings cargo +1.100.1 build --manifest-path src/rust/wasm/Cargo.toml --locked --offline --release --target wasm32-unknown-unknown --lib
node src/rust/wasm/driver/package.mjs educational build/wasm-educational/wasm32-unknown-unknown/release/kamerton_wasm.wasm
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env CARGO_TARGET_DIR=build/rust cargo +1.100.1 fmt --manifest-path src/rust/Cargo.toml --all -- --check
cargo +1.100.1 fmt --manifest-path src/rust/wasm/Cargo.toml --all -- --check
```

lint:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --all-targets --locked --offline --target x86_64-unknown-linux-gnu -- -D warnings
env CARGO_TARGET_DIR=build/rust cargo +1.100.1 clippy --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack --all-targets --locked --offline --target wasm32-unknown-unknown -- -D warnings
env CARGO_TARGET_DIR=build/wasm-educational 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/wasm/Cargo.toml --locked --offline --all-targets -- -D warnings
```

test:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack --lib --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-ryu-js-ffi --all-targets --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust-release-test 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --all-targets --release --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --doc --locked --offline --target x86_64-unknown-linux-gnu
node src/rust/wasm/driver/check.mjs --engine educational build/wasm-educational/wasm32-unknown-unknown/release/kamerton_wasm.wasm
node src/rust/wasm/driver/check-browser.mjs --engine educational build/wasm-educational/wasm32-unknown-unknown/release/kamerton_wasm.wasm
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_WASM_ENGINE=educational 'KAMERTON_EDUCATIONAL_ENVELOPE_ROUTE=node src/rust/wasm/driver/run-tiny-case.mjs serve build/wasm-educational/wasm32-unknown-unknown/release/kamerton_wasm.wasm' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-educational --lib --locked --offline when_the_memory_route_is_judged -- --nocapture
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src .venv/bin/python -m pytest -p no:cacheprovider --strict-config --strict-markers -W error -ra -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -m rust_toolchain tools/quality/tests
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/wasm/Cargo.toml --no-default-features --features educational --all-targets --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/wasm/Cargo.toml --no-default-features --features educational --all-targets --locked --offline --target x86_64-unknown-linux-gnu --release
```

typecheck:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 check --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --all-targets --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 doc --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --locked --offline --no-deps --document-private-items --target x86_64-unknown-linux-gnu
```

## rust_optimized

build:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 build --manifest-path src/rust/Cargo.toml -p kamerton-configuration -p kamerton-contracts -p kamerton-cryptography -p kamerton-determinism -p kamerton-diagnostics -p kamerton-dtypes -p kamerton-educational -p kamerton-host-optimizer -p kamerton-host-parameters -p kamerton-host-runner -p kamerton-optimized -p kamerton-runner-support -p kamerton-tensorpack -p kamerton-ryu-js-ffi --release --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/wasm-optimized 'RUSTFLAGS=-Dwarnings -Ctarget-feature=+simd128' cargo +1.100.1 build --manifest-path src/rust/wasm/Cargo.toml --locked --offline --release --target wasm32-unknown-unknown --lib --no-default-features --features optimized
node src/rust/wasm/driver/package.mjs optimized build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm
```

duplication:

```sh
.venv/bin/python -m kamerton_quality.duplication --min-tokens 75 --comparison-ref "${COMPARISON_REF:?Set COMPARISON_REF to the actual PR or reviewed-batch base}"
```

format:

```sh
env CARGO_TARGET_DIR=build/rust cargo +1.100.1 fmt --manifest-path src/rust/Cargo.toml -p kamerton-optimized -- --check
cargo +1.100.1 fmt --manifest-path src/rust/wasm/Cargo.toml --all -- --check
```

lint:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --all-targets --features qualification -- -D warnings
env CARGO_TARGET_DIR=build/wasm-optimized 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 clippy --manifest-path src/rust/wasm/Cargo.toml --locked --offline --all-targets --no-default-features --features optimized -- -D warnings
```

test:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib
env CARGO_TARGET_DIR=build/rust-release-test 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --all-targets --release
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --doc
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_TEST_CANONICAL_INTERPRETER=.venv/bin/python KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR=build/rust_optimized-qualification/release/optimizer KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR=build/rust_optimized-qualification/release/elementary cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib --features qualification --release runner::selftest::optimizer::when_retained_optimizer_is_qualified_tests::should_judge_each_own_route_optimizer_apply_and_retain_complete_actual_members -- --exact --test-threads=1 --nocapture
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_TEST_CANONICAL_INTERPRETER=.venv/bin/python KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR=build/rust_optimized-qualification/release/optimizer KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR=build/rust_optimized-qualification/release/elementary cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib --features qualification --release runner::selftest::optimizer::when_optimizer_elementary_operations_are_observed_tests::should_match_actual_optimizer_operations_on_the_declared_development_and_holdout_cases -- --exact --test-threads=1 --nocapture
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_TEST_CANONICAL_INTERPRETER=.venv/bin/python KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR=build/rust_optimized-qualification/release/optimizer KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR=build/rust_optimized-qualification/release/elementary cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib --features qualification --release runner::selftest::optimizer::when_retained_optimizer_is_qualified_tests::should_keep_the_same_two_public_observations_when_private_members_are_retained -- --exact --test-threads=1 --nocapture
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_TEST_CANONICAL_INTERPRETER=.venv/bin/python KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR=build/rust_optimized-qualification/release/optimizer KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR=build/rust_optimized-qualification/release/elementary cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib --features qualification --release runner::selftest::optimizer::when_retained_optimizer_is_qualified_tests::should_refuse_state_corruption_wrong_phase_and_missing_explicit_interpreter -- --exact --test-threads=1 --nocapture
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_TEST_CANONICAL_INTERPRETER=.venv/bin/python KAMERTON_RUST_OPTIMIZED_OPTIMIZER_CAPTURE_DIR=build/rust_optimized-qualification/release/optimizer KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR=build/rust_optimized-qualification/release/elementary cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --lib --features qualification --release runner::selftest::optimizer::when_optimizer_elementary_operations_are_observed_tests::should_detect_one_corrupted_actual_elementary_result_without_changing_its_operands -- --exact --test-threads=1 --nocapture
node src/rust/wasm/driver/check.mjs --engine optimized build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm
node src/rust/wasm/driver/check-browser.mjs --engine optimized build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' KAMERTON_WASM_ENGINE=optimized 'KAMERTON_EDUCATIONAL_ENVELOPE_ROUTE=node src/rust/wasm/driver/run-tiny-case.mjs serve build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm' cargo +1.100.1 test --manifest-path src/rust/Cargo.toml -p kamerton-educational --lib --locked --offline when_the_memory_route_is_judged -- --nocapture
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/wasm/Cargo.toml --no-default-features --features optimized --all-targets --locked --offline --target x86_64-unknown-linux-gnu
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 test --manifest-path src/rust/wasm/Cargo.toml --no-default-features --features optimized --all-targets --locked --offline --target x86_64-unknown-linux-gnu --release
```

typecheck:

```sh
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' cargo +1.100.1 check --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --all-targets --features qualification
env CARGO_TARGET_DIR=build/rust 'RUSTFLAGS=-Dwarnings -Ctarget-cpu=native' RUSTDOCFLAGS=-Dwarnings cargo +1.100.1 doc --manifest-path src/rust/Cargo.toml -p kamerton-optimized --locked --offline --target x86_64-unknown-linux-gnu --no-deps --document-private-items
```
