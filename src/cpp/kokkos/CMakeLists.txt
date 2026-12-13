cmake_minimum_required(VERSION 3.28)

project(KamertonKokkosCheckpoint VERSION 0.1.0 LANGUAGES CXX)

set(KAMERTON_KOKKOS_EXECUTION_SPACE "HIP" CACHE STRING
    "Selected Kokkos execution backend: HIP or OpenMP")
set_property(CACHE KAMERTON_KOKKOS_EXECUTION_SPACE PROPERTY STRINGS HIP OpenMP)

include(CTest)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/strict_warnings.cmake")
option(KAMERTON_ENABLE_CLANG_TIDY
    "Run the existing C++ family's measured production clang-tidy policy" OFF)
option(KAMERTON_ENABLE_CXX_COVERAGE
    "Instrument C++ and HIP provider code with existing LLVM source coverage" OFF)

if(KAMERTON_ENABLE_CXX_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "C++ coverage requires Clang source-based coverage")
    endif()
    set(KAMERTON_CXX_COVERAGE_PROFILE_PATTERN
        "${CMAKE_BINARY_DIR}/../profiles/%p-%m.profraw"
        CACHE STRING "LLVM raw-profile path pattern compiled into instrumented binaries")
    # The pinned toolchain cannot profile every HIP-mode TU. Keep ordinary CXX
    # instrumentation and the physically verified paired capability TU; derive
    # all compiler-nonreportable census rows from the complete actual export.
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE kamerton_kokkos_profile_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    set(kamerton_kokkos_device_profile_runtime
        "${kamerton_kokkos_profile_resource_dir}/lib/amdgcn-amd-amdhsa/libclang_rt.profile.a")
    if(NOT EXISTS "${kamerton_kokkos_device_profile_runtime}")
        message(FATAL_ERROR "HIP coverage requires the installed AMDGPU profile runtime")
    endif()
    set(kamerton_kokkos_ordinary_cxx_profile
        "$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:$<TARGET_PROPERTY:KAMERTON_KOKKOS_PROVIDER>>>>")
    add_compile_options(
        "$<${kamerton_kokkos_ordinary_cxx_profile}:-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}>"
        "$<${kamerton_kokkos_ordinary_cxx_profile}:-fcoverage-mapping>")
    # Clang24 CGCUDANV registers kernel profile shadows that CodeGenPGO skips
    # for system headers. Frontend-only coverage supplies the real definitions;
    # COV-001 records the measured owned macro line and non-owned vendor scope.
    # Keep this at the actual paired TU, not other HIP targets or shipping code.
    # Retain the two ordered offload-linker arguments unchanged.
    set_property(SOURCE source/backend/runtime_capability.cpp APPEND PROPERTY
        COMPILE_OPTIONS
        "-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}"
        "-fcoverage-mapping"
        "-Xclang=-mllvm"
        "-Xclang=-system-headers-coverage"
        "-Xoffload-linker=amdgcn-amd-amdhsa"
        "${kamerton_kokkos_device_profile_runtime}"
        "-Xoffload-linker=amdgcn-amd-amdhsa"
        "-plugin-opt=-amdgpu-internalize-symbols=false")
    add_link_options(
        "-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}")
endif()

file(REAL_PATH "${CMAKE_SOURCE_DIR}" kamerton_source_root)
file(REAL_PATH "${CMAKE_BINARY_DIR}" kamerton_binary_root)
cmake_path(IS_PREFIX kamerton_source_root "${kamerton_binary_root}" NORMALIZE
           kamerton_binary_is_inside_source)
if(kamerton_binary_is_inside_source)
    message(FATAL_ERROR "C++ build output must be outside the source tree")
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(NOT (KAMERTON_KOKKOS_EXECUTION_SPACE STREQUAL "HIP" OR
        KAMERTON_KOKKOS_EXECUTION_SPACE STREQUAL "OpenMP"))
    message(FATAL_ERROR
        "KAMERTON_KOKKOS_EXECUTION_SPACE must be HIP or OpenMP, got: ${KAMERTON_KOKKOS_EXECUTION_SPACE}")
endif()

macro(kamerton_find_kokkos_package package_name expected_version root_variable)
    set(kamerton_openmp_root "")
    if(DEFINED ${root_variable} AND NOT "${${root_variable}}" STREQUAL "")
        set(kamerton_openmp_root "${${root_variable}}")
    elseif(DEFINED ENV{${root_variable}} AND
           NOT "$ENV{${root_variable}}" STREQUAL "")
        set(kamerton_openmp_root "$ENV{${root_variable}}")
    endif()
    # A supplied prefix is authoritative. Refuse invalid roots and cached
    # *_DIR values from a different install rather than falling back.
    if(NOT kamerton_openmp_root STREQUAL "")
        if(NOT IS_DIRECTORY "${kamerton_openmp_root}")
            message(FATAL_ERROR
                "${root_variable} must name an existing directory (got '${kamerton_openmp_root}'); reconfigure cleanly with cmake --fresh")
        endif()
        file(REAL_PATH "${kamerton_openmp_root}" kamerton_openmp_resolved_root)
        if(DEFINED ${package_name}_DIR AND
           NOT "${${package_name}_DIR}" STREQUAL "" AND
           NOT "${${package_name}_DIR}" MATCHES "-NOTFOUND$")
            if(NOT IS_DIRECTORY "${${package_name}_DIR}")
                message(FATAL_ERROR
                    "Cached ${package_name}_DIR ('${${package_name}_DIR}') no longer exists and does not belong to ${root_variable} ('${kamerton_openmp_resolved_root}'); reconfigure cleanly with cmake --fresh")
            endif()
            file(REAL_PATH "${${package_name}_DIR}" kamerton_openmp_cached_dir)
            cmake_path(IS_PREFIX kamerton_openmp_resolved_root
                       "${kamerton_openmp_cached_dir}" NORMALIZE
                       kamerton_openmp_cached_in_root)
            if(NOT kamerton_openmp_cached_in_root)
                message(FATAL_ERROR
                    "Cached ${package_name}_DIR ('${kamerton_openmp_cached_dir}') does not belong to ${root_variable} ('${kamerton_openmp_resolved_root}'); reconfigure cleanly with cmake --fresh")
            endif()
        endif()
        find_package(${package_name} ${expected_version} EXACT CONFIG REQUIRED
            PATHS "${kamerton_openmp_resolved_root}"
            NO_DEFAULT_PATH)
        file(REAL_PATH "${${package_name}_DIR}" kamerton_openmp_selected_dir)
        cmake_path(IS_PREFIX kamerton_openmp_resolved_root
                   "${kamerton_openmp_selected_dir}" NORMALIZE
                   kamerton_openmp_dir_in_root)
        set(kamerton_openmp_config_in_root TRUE)
        if(DEFINED ${package_name}_CONFIG AND
           NOT "${${package_name}_CONFIG}" STREQUAL "")
            file(REAL_PATH "${${package_name}_CONFIG}"
                 kamerton_openmp_selected_config)
            cmake_path(IS_PREFIX kamerton_openmp_resolved_root
                       "${kamerton_openmp_selected_config}" NORMALIZE
                       kamerton_openmp_config_in_root)
        endif()
        if(NOT kamerton_openmp_dir_in_root OR NOT kamerton_openmp_config_in_root)
            message(FATAL_ERROR
                "Selected ${package_name} config ('${${package_name}_DIR}') does not belong to ${root_variable} ('${kamerton_openmp_resolved_root}'); reconfigure cleanly with cmake --fresh")
        endif()
    else()
        find_package(${package_name} ${expected_version} EXACT CONFIG REQUIRED)
    endif()
    message(STATUS
        "Kamerton Kokkos: found ${package_name} ${${package_name}_VERSION} at ${${package_name}_DIR}")
    if(NOT "${${package_name}_VERSION}" STREQUAL "${expected_version}")
        message(FATAL_ERROR
            "Expected ${package_name} ${expected_version} EXACT, got '${${package_name}_VERSION}' at '${${package_name}_DIR}'")
    endif()
endmacro()

if(KAMERTON_KOKKOS_EXECUTION_SPACE STREQUAL "HIP")
    # Kokkos Kernels 5.3.0 supplies the widened matrix product against Kokkos 5.3.1;
    # resolve Kokkos first so an ambient earlier prefix (e.g. 5.2.2) fails configure.
    kamerton_find_kokkos_package(Kokkos 5.3.1 Kokkos_ROOT)
    kamerton_find_kokkos_package(KokkosKernels 5.3.0 KokkosKernels_ROOT)
    kokkos_check(DEVICES HIP ARCH AMD_GFX1151)
    set(kamerton_kokkos_proposal_file "resources/registration-proposal.json")
    set(kamerton_kokkos_physical_test_labels "device")
    set(kamerton_kokkos_backend_define "KAMERTON_KOKKOS_BACKEND_HIP=1")
    # HIP provider targets compile CXX through HIP, so select only their host pass.
    # Backend-free family targets use the ordinary CXX driver path instead.
    add_compile_options(
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>,$<BOOL:$<TARGET_PROPERTY:KAMERTON_KOKKOS_PROVIDER>>>:SHELL:-Xarch_host -march=native>"
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:$<TARGET_PROPERTY:KAMERTON_KOKKOS_PROVIDER>>>>:-march=native>")
    # Clang lowers x86-64 host __bf16 casts to AVX-512 vcvtneps2bf16 even under
    # -fno-fast-math; that instruction flushes subnormals to zero, violating
    # NUMERICS-001. Disable avx512bf16 on x86-64 host passes so Clang calls
    # IEEE-754 RNE __truncsfbf2 matching GCC and gfx1151 device lowering.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        add_compile_options(
            "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:$<TARGET_PROPERTY:KAMERTON_KOKKOS_PROVIDER>>>:SHELL:-Xarch_host -mno-avx512bf16>"
            "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:$<TARGET_PROPERTY:KAMERTON_KOKKOS_PROVIDER>>>>:-mno-avx512bf16>")
    endif()
elseif(KAMERTON_KOKKOS_EXECUTION_SPACE STREQUAL "OpenMP")
    # Resolve Kokkos 5.3.1 before Kokkos Kernels 5.3.0 so Kokkos Kernels binds the
    # selected OpenMP Kokkos package rather than an ambient earlier prefix.
    kamerton_find_kokkos_package(Kokkos 5.3.1 KAMERTON_KOKKOS_OPENMP_ROOT)
    kamerton_find_kokkos_package(
        KokkosKernels 5.3.0 KAMERTON_KOKKOS_KERNELS_OPENMP_ROOT)
    if(Kokkos_ENABLE_HIP)
        message(FATAL_ERROR "OpenMP Kokkos route refuses a HIP-enabled Kokkos package")
    endif()
    kokkos_check(DEVICES OpenMP)
    set(kamerton_kokkos_proposal_file "resources/registration-proposal-openmp.json")
    set(kamerton_kokkos_physical_test_labels "openmp")
    set(kamerton_kokkos_backend_define "KAMERTON_KOKKOS_BACKEND_OPENMP=1")
    add_compile_options(
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-march=native>")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-mno-avx512bf16>")
    endif()
endif()

find_program(KAMERTON_CLANG_FORMAT NAMES clang-format REQUIRED)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${kamerton_kokkos_proposal_file}"
     kamerton_kokkos_registration_proposal)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/${kamerton_kokkos_proposal_file}")
foreach(proposal_field engine_id backend_id provider_id configuration_id
        target_id device_id master_dtype compute_dtype
        accumulation_dtype storage_dtype materialization_permission)
    string(JSON proposal_${proposal_field} GET
        "${kamerton_kokkos_registration_proposal}" requested_execution ${proposal_field})
    string(JSON proposal_bf16_${proposal_field} GET
        "${kamerton_kokkos_registration_proposal}"
        additional_requested_execution_proposals 0 requested_execution ${proposal_field})
endforeach()
foreach(proposal_field capability_predicate_id reason_code)
    string(JSON proposal_${proposal_field} GET
        "${kamerton_kokkos_registration_proposal}" availability ${proposal_field})
endforeach()
configure_file(source/runner/registration_proposal.hpp.in
    "${CMAKE_BINARY_DIR}/generated/registration_proposal.hpp" @ONLY)
# Source-bound approved prospective rows, not installed registration. The
# ordinary control branch authenticates these beside its actual running image.
configure_file("${kamerton_kokkos_proposal_file}"
    "${CMAKE_CURRENT_BINARY_DIR}/cpp-kokkos-capability-registration-proposal.json" COPYONLY)
# Runtime route expansion consumes the current generated inventory, never a frozen roster copy.
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/conformance/selftest-fixtures/manifest.json"
    "${CMAKE_CURRENT_BINARY_DIR}/cpp-kokkos-private-selftest-inventory.json" COPYONLY)
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../.." kamerton_repository)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/producer_metadata.cmake")
# Source registration is not runtime support or numerical qualification. Bind
# the actual engine/layout rows, rather than promoting an inactive proposal.
set(kamerton_kokkos_registered false)
foreach(registry engines cpp-package-layout)
    set(registry_path "${kamerton_repository}/spec/${registry}.json")
    file(READ "${registry_path}" registry_json)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${registry_path}")
    string(JSON row_count LENGTH "${registry_json}" engines)
    math(EXPR last_row "${row_count} - 1")
    foreach(index RANGE 0 ${last_row})
        string(JSON engine_id GET "${registry_json}" engines ${index} engine_id)
        if(engine_id STREQUAL "cpp_kokkos")
            string(JSON selected_${registry} GET "${registry_json}" engines ${index})
        endif()
    endforeach()
endforeach()
if(DEFINED selected_engines AND DEFINED selected_cpp-package-layout)
    string(JSON engine_status GET "${selected_engines}" status)
    string(JSON executable_name GET "${selected_cpp-package-layout}" executable name)
    string(JSON registered_route GET "${selected_cpp-package-layout}" routes 0)
    set(route_matches true)
    foreach(field backend_id provider_id target_id device_id)
        string(JSON value GET "${registered_route}" ${field})
        if(NOT value STREQUAL proposal_${field})
            set(route_matches false)
        endif()
    endforeach()
    string(JSON fp32_config GET "${registered_route}" configuration_ids 0)
    string(JSON bf16_config GET "${registered_route}" configuration_ids 1)
    if(engine_status STREQUAL "preview" AND
       executable_name STREQUAL "kamerton-engine-cpp_kokkos" AND route_matches AND
       fp32_config STREQUAL proposal_configuration_id AND
       bf16_config STREQUAL proposal_bf16_configuration_id)
        set(kamerton_kokkos_registered true)
    endif()
endif()
set(kamerton_strict_fixture_source_path
    "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json")
set(kamerton_strict_fixture_path
    "${kamerton_repository}/${kamerton_strict_fixture_source_path}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${kamerton_strict_fixture_path}")
configure_file("${kamerton_strict_fixture_path}"
    "${CMAKE_CURRENT_BINARY_DIR}/cpp-kokkos-strict-math-kats.json" COPYONLY)
file(READ "${kamerton_strict_fixture_path}" kamerton_strict_fixture_json)
string(JSON kamerton_strict_fixture_schema GET
    "${kamerton_strict_fixture_json}" schema_version)
# Schema compatibility and the independent numerical witnesses remain enforced.
if(NOT kamerton_strict_fixture_schema STREQUAL "kamerton.strict-math-kats.v1")
    message(FATAL_ERROR "The strict-math fixture schema is unsupported. The battery needs a known input format. Restore the current schema and regenerate from its inputs; do not repin file bytes or skip witnesses. Numerical compatibility is non-waivable.")
endif()
file(
    GLOB_RECURSE kamerton_kokkos_format_sources
    CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../runner/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../runner/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../configuration/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../configuration/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../determinism/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../determinism/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../dtypes/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../dtypes/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/*.hpp")
file(GLOB kamerton_cpp_family_test_support CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/include/doctest/doctest.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/optimizer/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/optimizer/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/runner/*.cpp")
list(APPEND kamerton_kokkos_format_sources ${kamerton_cpp_family_test_support})
add_custom_target(
    cpp_kokkos_format_check
    COMMAND
        "${KAMERTON_CLANG_FORMAT}" --dry-run --Werror
        ${kamerton_kokkos_format_sources}
    COMMENT "Checking Kokkos C++ formatting"
    VERBATIM)

if(KAMERTON_ENABLE_CLANG_TIDY)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "The C++ clang-tidy policy requires Clang")
    endif()
    cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH kamerton_cxx_compiler_directory)
    find_program(KAMERTON_CLANG_TIDY NAMES clang-tidy
        HINTS "${kamerton_cxx_compiler_directory}"
        NO_DEFAULT_PATH REQUIRED)
    execute_process(COMMAND "${KAMERTON_CLANG_TIDY}" --version
        OUTPUT_VARIABLE kamerton_clang_tidy_version
        COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "LLVM version ([0-9]+)\\."
        kamerton_clang_tidy_version_match "${kamerton_clang_tidy_version}")
    set(kamerton_clang_tidy_major "${CMAKE_MATCH_1}")
    string(REGEX MATCH "^[0-9]+"
        kamerton_cxx_compiler_major "${CMAKE_CXX_COMPILER_VERSION}")
    if(NOT kamerton_clang_tidy_major STREQUAL kamerton_cxx_compiler_major)
        message(FATAL_ERROR "clang-tidy and compiler LLVM versions must match")
    endif()
    set(kamerton_kokkos_tidy_sources "")
    foreach(owner kokkos artifacts runner configuration contracts cryptography
            determinism diagnostics dtypes optimizer random_number_generation tensorpack)
        file(GLOB_RECURSE owner_sources CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/../${owner}/source/*.cpp")
        list(APPEND kamerton_kokkos_tidy_sources ${owner_sources})
    endforeach()
    include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/clang_tidy_rules.cmake")
    kamerton_add_clang_tidy_target(
        TARGET cpp_kokkos_tidy_check
        CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../.clang-tidy"
        CLANG_TIDY "${KAMERTON_CLANG_TIDY}"
        CLANG_TIDY_VERSION "${kamerton_clang_tidy_version}"
        SOURCE_INVENTORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.."
        WARNINGS_AS_ERRORS "${KAMERTON_WARNINGS_AS_ERRORS}"
        COMMENT "Checking Kokkos with the existing measured C++ policy"
        SOURCES ${kamerton_kokkos_tidy_sources})
endif()

# Floating-point contraction for host and device code, set here once
# (contraction is allowed and TOL-001 judges the
# results). Code whose results the specification requires to be exact (the
# required BF16 roundings, the exact optimizer bytes, and the PRNG-001
# initialization and PRNG words its known-answer tests pin) pins contraction
# off locally with `#pragma clang fp contract(off)`. fast-honor-pragmas honours
# those pins; plain fast would ignore them. GCC has no pragma-honouring mode
# and does not know the clang pins, so a GCC build contracts nothing. The same
# value reaches the code as KAMERTON_FP_CONTRACT for the route evidence.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(KAMERTON_FP_CONTRACT "fast-honor-pragmas")
else()
    set(KAMERTON_FP_CONTRACT "off")
endif()

function(kamerton_enable_strict_warnings target)
    kamerton_apply_strict_warning_flags(${target})
    target_compile_options(
        ${target}
        PRIVATE
            -ffp-contract=${KAMERTON_FP_CONTRACT}
            -fno-fast-math)
    target_compile_definitions(
        ${target}
        PRIVATE KAMERTON_FP_CONTRACT="${KAMERTON_FP_CONTRACT}")
endfunction()

if(NOT TARGET Kamerton::CppContracts)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../contracts"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-contracts")
endif()
if(NOT TARGET Kamerton::CppArtifacts)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-artifacts")
endif()
if(NOT TARGET Kamerton::CppRunner)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../runner"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-runner")
endif()
if(NOT TARGET Kamerton::CppDTypes)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../dtypes"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-dtypes")
endif()
if(NOT TARGET Kamerton::CppConfiguration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-configuration")
endif()
if(NOT TARGET Kamerton::CppCryptography)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-cryptography")
endif()
if(NOT TARGET Kamerton::CppDiagnostics)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-diagnostics")
endif()
if(NOT TARGET Kamerton::CppDeterminism)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../determinism"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-determinism")
endif()
if(NOT TARGET Kamerton::CppRandomNumberGeneration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-random-number-generation")
endif()
if(NOT TARGET Kamerton::CppTensorPackSerialization)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-tensorpack")
endif()
if(NOT TARGET Kamerton::CppOptimizerRepresentation)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-optimizer-representation")
endif()

add_library(
    kamerton_kokkos_runner_control STATIC
    source/runner/cancellation.cpp
    source/runner/ordered_batch.cpp)
target_include_directories(
    kamerton_kokkos_runner_control
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(
    kamerton_kokkos_runner_control
    PUBLIC Kamerton::CppConfiguration
    PRIVATE Kamerton::CppRunner)
target_compile_features(kamerton_kokkos_runner_control PUBLIC cxx_std_23)
set_target_properties(
    kamerton_kokkos_runner_control
    PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
kamerton_enable_strict_warnings(kamerton_kokkos_runner_control)

add_library(
    kamerton_kokkos_host_orchestration OBJECT
    source/engine/capabilities.cpp
    source/engine/error.cpp
    source/runner/capability/capability_witnesses.cpp
    source/runner/strict_scalar_evidence.cpp
    source/runner/capability/private_capability_registration.cpp
    source/runner/capability/private_capability_topology.cpp
    source/runner/capability/private_capability_evidence.cpp
    source/runner/capability/private_capability_application.cpp
    source/runner/dispatch.cpp
    source/runner/producer/producer_identity.cpp
    source/runner/report.cpp)
target_compile_features(kamerton_kokkos_host_orchestration PRIVATE cxx_std_23)
target_compile_definitions(kamerton_kokkos_host_orchestration PRIVATE ${kamerton_kokkos_backend_define})
set_target_properties(kamerton_kokkos_host_orchestration
    PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
kamerton_enable_strict_warnings(kamerton_kokkos_host_orchestration)

add_library(
    kamerton_kokkos_checkpoint STATIC
    $<TARGET_OBJECTS:kamerton_kokkos_host_orchestration>
    source/backend/dense/dense_backward.cpp
    source/backend/dense/dense_forward.cpp
    source/backend/device_storage/device_tensor.cpp
    source/backend/dtype_conversion.cpp
    source/backend/matrix_multiplication.cpp
    source/backend/mean_squared_error/mean_squared_error_backward.cpp
    source/backend/mean_squared_error/mean_squared_error_forward.cpp
    source/backend/optimizer_device/optimizer_device_apply.cpp
    source/backend/optimizer_device/optimizer_device_fp32_apply.cpp
    source/backend/optimizer_device/optimizer_device_q8_apply.cpp
    source/backend/optimizer_device/optimizer_device_reset.cpp
    source/backend/optimizer_device/optimizer_device_reset_copy.cpp
    source/backend/optimizer_device/optimizer_device_reset_patch.cpp
    source/backend/optimizer_device/optimizer_device_reset_publication.cpp
    source/backend/optimizer_device/optimizer_device_storage.cpp
    source/backend/optimizer_device/optimizer_device_materialization.cpp
    source/backend/residual/residual_backward.cpp
    source/backend/residual/residual_forward.cpp
    source/backend/rms_norm/rms_norm_backward.cpp
    source/backend/rms_norm/rms_norm_forward.cpp
    source/backend/runtime_capability.cpp
    source/backend/silu/silu_backward.cpp
    source/backend/silu/silu_forward.cpp
    source/backend/softmax_cross_entropy/softmax_cross_entropy_backward.cpp
    source/backend/softmax_cross_entropy/softmax_cross_entropy_forward.cpp
    source/backend/swiglu/swiglu_backward.cpp
    source/backend/swiglu/swiglu_forward.cpp
    source/engine/activation_cache/activation_cache_capture.cpp
    source/engine/activation_cache/activation_cache_inventory.cpp
    source/engine/activation_cache/activation_cache_values.cpp
    source/engine/activation_cache/activation_cache_restore.cpp
    source/engine/compute/compute_parameters.cpp
    source/engine/final_normalization/final_normalization_forward.cpp
    source/engine/graph/graph_backward.cpp
    source/engine/graph/graph_forward.cpp
    source/engine/graph/resident_prediction.cpp
    source/engine/graph/graph_types.cpp
    source/engine/gradient_state.cpp
    source/engine/initialization.cpp
    source/engine/input_projection/input_projection_forward.cpp
    source/engine/parameter_materialization/parameter_materialization.cpp
    source/engine/parameter_registry.cpp
    source/engine/residual_swiglu_block/residual_swiglu_block_forward.cpp
    source/engine/neuron_reset/neuron_reset_material.cpp
    source/engine/state/state.cpp
    source/engine/state/state_codec.cpp
    source/optimizer/optimizer_internal.cpp
    source/optimizer/persistence/persistence.cpp
    source/optimizer/persistence/persistence_values.cpp
    source/optimizer/persistence/persistence_records.cpp
    source/optimizer/persistence/persistence_load.cpp
    source/optimizer/reset/reset.cpp
    source/optimizer/reset/reset_material.cpp
    source/optimizer/reset/reset_event.cpp
    source/optimizer/reset/reset_publication.cpp
    source/optimizer/reset/reset_types.cpp
    source/optimizer/state.cpp
    source/optimizer/step.cpp
    source/optimizer/transaction_identity.cpp
    source/engine/runner_access/runner_access.cpp
    source/runner/application/application.cpp
    source/runner/application/application_initialization.cpp
    source/runner/artifact_io.cpp
    source/runner/diagnostic_snapshot.cpp
    source/runner/selftest/common_selftest_execution.cpp
    source/runner/selftest/graph_selftest_execution.cpp
    source/runner/selftest/optimizer_selftest_execution.cpp
    source/runner/selftest/private_selftest.cpp
    source/runner/selftest/private_selftest_identity.cpp
    source/runner/selftest/private_selftest_report.cpp
    source/runner/initialization.cpp
    source/runner/graph/graph_request_shape.cpp
    source/runner/graph/graph_request.cpp
    source/runner/graph/forward_sequence.cpp
    source/runner/capability/resident_prediction_probe.cpp
    source/runner/graph/cached_graph_request.cpp
    source/runner/graph/graph_sources.cpp
    source/runner/phase_snapshot/phase_snapshot.cpp
    source/runner/parameter_producer.cpp
    source/runner/process.cpp
    source/runner/ordinary_session_process.cpp
    source/runner/producer/producer_report.cpp
    source/runner/training/train_report.cpp
    source/runner/training/training.cpp
    source/runner/training/resident_training.cpp
    source/runner/training/training_state.cpp
    source/runner/transaction_identity.cpp
    source/runner/training/training_lineage.cpp
    source/runner/training/training_outputs.cpp
    source/runner/training/train_roles.cpp
    source/runner/training/training_request_shape.cpp
    source/runner/training/training_sources.cpp
    source/runner/training/training_application.cpp
    source/runner/training/train_step_request.cpp
    source/runner/training/train_request.cpp
    source/runner/reset/reset_candidate.cpp
    source/runner/reset/reset_request.cpp
    source/runner/apply_request.cpp
    source/runner/gradient_snapshot_admission.cpp)
target_include_directories(
    kamerton_kokkos_checkpoint
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../configuration/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../runner/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../contracts/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../determinism/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../dtypes/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/include>")
target_include_directories(kamerton_kokkos_checkpoint
    PRIVATE "${CMAKE_BINARY_DIR}/generated")
# Host report/assessment code uses the same owner headers but never inherits
# Kokkos's offload-language compile usage. Its objects enter the one provider
# archive, so query_runtime_capability retains its existing implementation.
get_target_property(kamerton_kokkos_owner_includes
    kamerton_kokkos_checkpoint INCLUDE_DIRECTORIES)
target_include_directories(kamerton_kokkos_host_orchestration
    PRIVATE ${kamerton_kokkos_owner_includes})

add_executable(kamerton-engine-cpp_kokkos source/runner/main.cpp)
target_link_libraries(kamerton-engine-cpp_kokkos
    PRIVATE kamerton_kokkos_checkpoint)
target_compile_features(kamerton-engine-cpp_kokkos PRIVATE cxx_std_23)
kamerton_enable_strict_warnings(kamerton-engine-cpp_kokkos)
# Shared backend-free targets retain their C++26 owner while provider-backed
# Kokkos translation units remain on the supported C++23 route.
target_link_libraries(
    kamerton_kokkos_checkpoint
    PRIVATE Kokkos::kokkos Kokkos::kokkoskernels
    PUBLIC
        "$<LINK_ONLY:Kamerton::CppContracts>"
        "$<LINK_ONLY:Kamerton::CppArtifacts>"
        "$<LINK_ONLY:Kamerton::CppRunner>"
        "$<LINK_ONLY:Kamerton::CppConfiguration>"
        "$<LINK_ONLY:Kamerton::CppCryptography>"
        "$<LINK_ONLY:Kamerton::CppDeterminism>"
        "$<LINK_ONLY:Kamerton::CppDiagnostics>"
        "$<LINK_ONLY:Kamerton::CppDTypes>"
        "$<LINK_ONLY:Kamerton::CppOptimizerRepresentation>"
        "$<LINK_ONLY:Kamerton::CppRandomNumberGeneration>"
        "$<LINK_ONLY:Kamerton::CppTensorPackSerialization>")
target_compile_features(kamerton_kokkos_checkpoint PUBLIC cxx_std_23)
set_target_properties(
    kamerton_kokkos_checkpoint
    PROPERTIES
        CXX_EXTENSIONS OFF
        KAMERTON_KOKKOS_PROVIDER TRUE
        POSITION_INDEPENDENT_CODE ON)

kamerton_enable_strict_warnings(kamerton_cpp_contracts)
kamerton_enable_strict_warnings(kamerton_cpp_configuration)
kamerton_enable_strict_warnings(kamerton_cpp_cryptography)
kamerton_enable_strict_warnings(kamerton_cpp_determinism)
kamerton_enable_strict_warnings(kamerton_cpp_diagnostics)
kamerton_enable_strict_warnings(kamerton_cpp_dtypes)
kamerton_enable_strict_warnings(kamerton_cpp_optimizer_representation)
kamerton_enable_strict_warnings(kamerton_cpp_random_number_generation)
kamerton_enable_strict_warnings(kamerton_cpp_tensorpack_serialization)
kamerton_enable_strict_warnings(kamerton_kokkos_checkpoint)
if(TARGET cpp_protocol_contract_tests)
    kamerton_enable_strict_warnings(cpp_protocol_contract_tests)
endif()

if(BUILD_TESTING)
    add_compile_definitions(
        KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH="src/cpp/kokkos/${kamerton_kokkos_proposal_file}")
    add_executable(kokkos_process_tests tests/runner/process_tests.cpp)
    target_include_directories(kokkos_process_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_process_tests PRIVATE
        Kamerton::CppContracts Kamerton::CppArtifacts
        Kamerton::CppConfiguration Kamerton::CppTensorPackSerialization
        Kamerton::CppOptimizerRepresentation Kamerton::CppCryptography)
    target_compile_features(kokkos_process_tests PRIVATE cxx_std_26)
    kamerton_enable_strict_warnings(kokkos_process_tests)
    target_compile_definitions(kokkos_process_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/process-fixtures")
    add_dependencies(kokkos_process_tests kamerton-engine-cpp_kokkos)
    foreach(process_test_name
        "Should observe every admitted resident route when physical capabilities discovery executes"
        "Should publish the actual cyclic tail when Kokkos load-once inference uses independent K and N"
        "Should preserve input filesystem refusal when an initialization artifact is a symlink loop"
        "Should refuse invalid current configurations when nine Kokkos argv branches execute"
        "Should compose nine Kokkos argv branches when original state and phase authority agree")
        add_test(NAME "${process_test_name}"
            COMMAND kokkos_process_tests "--test-case=${process_test_name}")
        set_tests_properties("${process_test_name}" PROPERTIES
            WORKING_DIRECTORY "${kamerton_repository}")
    endforeach()
    set_tests_properties(
        "Should observe every admitted resident route when physical capabilities discovery executes"
        "Should publish the actual cyclic tail when Kokkos load-once inference uses independent K and N"
        "Should compose nine Kokkos argv branches when original state and phase authority agree"
        PROPERTIES LABELS "${kamerton_kokkos_physical_test_labels}")

    function(kamerton_add_kokkos_host_facade_test target source test_name)
        add_executable(${target} ${source})
        target_include_directories(
            ${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_include_directories(
            ${target}
            SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
        target_link_libraries(${target} PRIVATE ${ARGN})
        target_compile_features(${target} PRIVATE cxx_std_26)
        kamerton_enable_strict_warnings(${target})
        add_test(NAME "${test_name}" COMMAND ${target})
    endfunction()

    add_library(kamerton_kokkos_test_main OBJECT tests/kokkos_test_main.cpp)
    set_property(TARGET kamerton_kokkos_test_main PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(
        kamerton_kokkos_test_main
        SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kamerton_kokkos_test_main PRIVATE Kokkos::kokkos)
    target_compile_features(kamerton_kokkos_test_main PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kamerton_kokkos_test_main)

    function(kamerton_add_kokkos_physical_test target source test_name)
        set(options CUSTOM_MAIN)
        cmake_parse_arguments(ARG "${options}" "" "" ${ARGN})
        add_executable(${target} ${source})
        set_property(TARGET ${target} PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
        target_include_directories(
            ${target}
            SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
        target_link_libraries(
            ${target}
            PRIVATE kamerton_kokkos_checkpoint Kokkos::kokkos)
        if(NOT ARG_CUSTOM_MAIN)
            target_link_libraries(${target} PRIVATE kamerton_kokkos_test_main)
        endif()
        target_compile_features(${target} PRIVATE cxx_std_23)
        kamerton_enable_strict_warnings(${target})
        add_test(NAME "${test_name}" COMMAND ${target})
        set_tests_properties("${test_name}" PROPERTIES LABELS "${kamerton_kokkos_physical_test_labels}")
    endfunction()

    add_executable(kokkos_transaction_identity_tests
        tests/runner/transaction/transaction_identity_tests.cpp
        tests/runner/dispatch_tests.cpp
        tests/runner/selftest/private_selftest_binding_tests.cpp
        tests/runner/selftest/private_selftest_catalog_tests.cpp
        tests/runner/private_capability_tests.cpp
        tests/runner/current_resource_identity_tests.cpp
        tests/runner/resident_capability_tests.cpp
        tests/runner/forward_sequence_admission_tests.cpp)
    # Explicit host-only replay of already-retained actual device output;
    # not a default test or a replacement engine execution claim.
    add_executable(kokkos_private_selftest_identity_probe
        tests/runner/selftest/private_selftest_identity_probe.cpp)
    set_target_properties(kokkos_transaction_identity_tests kokkos_private_selftest_identity_probe
        PROPERTIES KAMERTON_KOKKOS_PROVIDER TRUE)
    target_link_libraries(kokkos_private_selftest_identity_probe PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_private_selftest_identity_probe PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_private_selftest_identity_probe)
    target_include_directories(kokkos_transaction_identity_tests PRIVATE
        "${CMAKE_BINARY_DIR}/generated")
    target_include_directories(kokkos_transaction_identity_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_transaction_identity_tests PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_transaction_identity_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_transaction_identity_tests)
    target_compile_definitions(kokkos_transaction_identity_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/private-selftest-cases")
    add_test(NAME "Should bind original Kokkos transaction identities when execution remains backend-free"
        COMMAND kokkos_transaction_identity_tests)
    set_tests_properties(
        "Should bind original Kokkos transaction identities when execution remains backend-free"
        PROPERTIES
            WORKING_DIRECTORY "${kamerton_repository}"
            LABELS "${kamerton_kokkos_physical_test_labels}")

    kamerton_add_kokkos_host_facade_test(
        cpp_strict_scalar_math_tests
        ../test/strict_scalar_math_tests.cpp
        "Should retain shared scalar witness results when execution remains backend-free"
        Kamerton::CppDeterminism)
    kamerton_add_kokkos_host_facade_test(
        kokkos_finite_validation_tests
        tests/data_type/finite_validation_tests.cpp
        "Should satisfy execution Kokkos finite validation at the backend-free boundary"
        Kamerton::CppDTypes)
    kamerton_add_kokkos_host_facade_test(
        kokkos_scalar_conversion_tests
        tests/data_type/scalar_conversion_tests.cpp
        "Should satisfy direct Kokkos scalar conversion at the backend-free boundary"
        Kamerton::CppDTypes)
    set_tests_properties(
        "Should satisfy direct Kokkos scalar conversion at the backend-free boundary"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    add_executable(kokkos_compute_element_tests
        tests/data_type/compute_element_tests.cpp)
    set_property(TARGET kokkos_compute_element_tests
        PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(kokkos_compute_element_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_include_directories(kokkos_compute_element_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_compute_element_tests PRIVATE Kokkos::kokkos)
    target_compile_features(kokkos_compute_element_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_compute_element_tests)
    add_test(
        NAME "Should preserve float identity and Kokkos bhalf_t RNE semantics when host helpers execute"
        COMMAND kokkos_compute_element_tests)
    kamerton_add_kokkos_host_facade_test(
        kokkos_tensor_conversion_tests
        tests/data_type/tensor_conversion_tests.cpp
        "Should satisfy direct Kokkos tensor conversion over authenticated host views"
        Kamerton::CppDTypes)
    kamerton_add_kokkos_host_facade_test(
        kokkos_random_number_generation_tests
        tests/random_number_generation/random_number_generation_tests.cpp
        "Should expose the shared native random stream through Kokkos"
        Kamerton::CppRandomNumberGeneration
        Kamerton::CppDeterminism)
    kamerton_add_kokkos_host_facade_test(
        kokkos_configuration_tests
        tests/configuration/configuration_tests.cpp
        "Should expose the shared native configuration contract through Kokkos"
        Kamerton::CppConfiguration
        Kamerton::CppCryptography)
    target_sources(kokkos_configuration_tests PRIVATE
        ../optimizer/tests/fixed_json_cursor_tests.cpp
        ../configuration/tests/lineage_records_tests.cpp
        ../tensorpack/tests/record_inventory_tests.cpp
        ../optimizer/tests/neuron_reset_event_tests.cpp)
    target_link_libraries(kokkos_configuration_tests PRIVATE
        Kamerton::CppContracts Kamerton::CppTensorPackSerialization
        Kamerton::CppOptimizerRepresentation)
    set_tests_properties(
        "Should expose the shared native configuration contract through Kokkos"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    set(
        kamerton_diagnostics_test_sources
        ../diagnostics/tests/diagnostics_test_main.cpp
        ../diagnostics/tests/inspection_tests.cpp
        ../diagnostics/tests/completed_reset_tests.cpp)
    kamerton_add_kokkos_host_facade_test(
        kokkos_diagnostics_tests
        "${kamerton_diagnostics_test_sources}"
        "Should expose the shared native diagnostics contract through Kokkos"
        Kamerton::CppDiagnostics
        Kamerton::CppCryptography)
    target_include_directories(
        kokkos_diagnostics_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/tests")
    set_tests_properties(
        "Should expose the shared native diagnostics contract through Kokkos"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    kamerton_add_kokkos_physical_test(
        kokkos_diagnostics_engine_snapshot_tests
        tests/diagnostics/engine_snapshot_tests.cpp
        "Should inspect actual resident Kokkos state through an owned diagnostic snapshot"
        CUSTOM_MAIN)
    target_sources(kokkos_diagnostics_engine_snapshot_tests PRIVATE
        tests/runner/selftest/private_selftest_execution_tests.cpp)
    target_compile_definitions(kokkos_diagnostics_engine_snapshot_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/private-selftest-cases")
    target_include_directories(
        kokkos_diagnostics_engine_snapshot_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/source"
            "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/tests")
    set_tests_properties(
        "Should inspect actual resident Kokkos state through an owned diagnostic snapshot"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    kamerton_add_kokkos_host_facade_test(
        kokkos_runner_cancellation_tests
        tests/runner/cancellation_tests.cpp
        "Should request Kokkos ordered-batch cancellation atomically"
        kamerton_kokkos_runner_control)
    kamerton_add_kokkos_host_facade_test(
        kokkos_runner_ordered_batch_tests
        tests/runner/ordered_batch_tests.cpp
        "Should execute finite Kokkos ordered batches through a consumer port"
        kamerton_kokkos_runner_control)
    add_executable(kokkos_train_sequence_admission_tests
        tests/runner/train_sequence_admission_tests.cpp)
    set_property(TARGET kokkos_train_sequence_admission_tests
        PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(kokkos_train_sequence_admission_tests PRIVATE
        "${CMAKE_BINARY_DIR}/generated")
    target_include_directories(kokkos_train_sequence_admission_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_train_sequence_admission_tests PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_train_sequence_admission_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_train_sequence_admission_tests)
    target_compile_definitions(kokkos_train_sequence_admission_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/train-sequence-admission-fixtures")
    add_test(
        NAME "Should refuse malformed cyclic train requests and OPEN mismatches before Kokkos initializes"
        COMMAND kokkos_train_sequence_admission_tests)
    set_tests_properties(
        "Should refuse malformed cyclic train requests and OPEN mismatches before Kokkos initializes"
        PROPERTIES
            TIMEOUT 120
            WORKING_DIRECTORY "${kamerton_repository}")
    add_executable(kokkos_session_completion_control_tests
        tests/runner/session_completion_control_tests.cpp)
    set_property(TARGET kokkos_session_completion_control_tests
        PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(kokkos_session_completion_control_tests PRIVATE
        "${CMAKE_BINARY_DIR}/generated")
    target_include_directories(kokkos_session_completion_control_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_session_completion_control_tests PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_session_completion_control_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_session_completion_control_tests)
    target_compile_definitions(kokkos_session_completion_control_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/train-sequence-admission-fixtures")
    add_test(
        NAME "Should withhold Kokkos session RUN ACK until completion barrier releases"
        COMMAND kokkos_session_completion_control_tests)
    set_tests_properties(
        "Should withhold Kokkos session RUN ACK until completion barrier releases"
        PROPERTIES
            TIMEOUT 120
            WORKING_DIRECTORY "${kamerton_repository}")
    add_executable(kokkos_library_gemm_bounds_tests
        tests/backend/library_gemm_bounds_tests.cpp)
    set_property(TARGET kokkos_library_gemm_bounds_tests
        PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(kokkos_library_gemm_bounds_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_library_gemm_bounds_tests PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_library_gemm_bounds_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_library_gemm_bounds_tests)
    add_test(
        NAME "Should refuse library matrix-product dimensions and leading strides beyond int when checked on host"
        COMMAND kokkos_library_gemm_bounds_tests)
    kamerton_add_kokkos_physical_test(
        kokkos_engine_capability_tests
        tests/engine/capability_tests.cpp
        "Should query only capability facts proved by the live Kokkos HIP context"
        CUSTOM_MAIN)
    kamerton_add_kokkos_physical_test(
        kokkos_dtype_conversion_tests
        tests/backend/dtype_conversion_tests.cpp
        "Should satisfy execution Kokkos dtype conversion when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_dense_forward_tests
        tests/backend/dense/dense_forward_tests.cpp
        "Should satisfy execution Kokkos dense forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_dense_backward_tests
        tests/backend/dense/dense_backward_tests.cpp
        "Should satisfy execution Kokkos dense backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_matrix_multiplication_tests
        tests/backend/matrix_multiplication_tests.cpp
        "Should satisfy execution Kokkos matrix multiplication when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_library_matrix_multiplication_tests
        tests/backend/library_matrix_multiplication_tests.cpp
        "Should satisfy execution Kokkos library matrix multiplication when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_residual_forward_tests
        tests/backend/residual/residual_forward_tests.cpp
        "Should satisfy execution Kokkos residual forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_residual_backward_tests
        tests/backend/residual/residual_backward_tests.cpp
        "Should satisfy execution Kokkos residual backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_mean_squared_error_forward_tests
        tests/backend/mean_squared_error/mean_squared_error_forward_tests.cpp
        "Should satisfy execution Kokkos MSE forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_mean_squared_error_backward_tests
        tests/backend/mean_squared_error/mean_squared_error_backward_tests.cpp
        "Should satisfy execution Kokkos MSE backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_softmax_cross_entropy_forward_tests
        tests/backend/softmax_cross_entropy/softmax_cross_entropy_forward_tests.cpp
        "Should satisfy execution Kokkos softmax cross entropy forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_softmax_cross_entropy_backward_tests
        tests/backend/softmax_cross_entropy/softmax_cross_entropy_backward_tests.cpp
        "Should satisfy execution Kokkos softmax cross entropy backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_rms_norm_forward_tests
        tests/backend/rms_norm/rms_norm_forward_tests.cpp
        "Should satisfy execution Kokkos RMSNorm forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_rms_norm_backward_tests
        tests/backend/rms_norm/rms_norm_backward_tests.cpp
        "Should satisfy execution Kokkos RMSNorm backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_silu_forward_tests
        tests/backend/silu/silu_forward_tests.cpp
        "Should satisfy execution Kokkos SiLU forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_silu_backward_tests
        tests/backend/silu/silu_backward_tests.cpp
        "Should satisfy execution Kokkos SiLU backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_swiglu_forward_tests
        tests/backend/swiglu/swiglu_forward_tests.cpp
        "Should satisfy execution Kokkos SwiGLU forward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_swiglu_backward_tests
        tests/backend/swiglu/swiglu_backward_tests.cpp
        "Should satisfy execution Kokkos SwiGLU backward when the physical HIP route executes")
    kamerton_add_kokkos_physical_test(
        kokkos_input_projection_forward_tests
        tests/engine/input_projection_forward_tests.cpp
        "Should satisfy private Kokkos input projection when the physical HIP route executes")
    target_include_directories(
        kokkos_input_projection_forward_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_residual_swiglu_block_forward_tests
        tests/engine/residual_swiglu_block_forward_tests.cpp
        "Should satisfy a private Kokkos residual SwiGLU block when the physical HIP route executes")
    target_include_directories(
        kokkos_residual_swiglu_block_forward_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_bias_free_projection_backward_tests
        tests/engine/bias_free_projection_backward_tests.cpp
        "Should satisfy private Kokkos bias-free projection backward when the physical HIP route executes")
    target_include_directories(
        kokkos_bias_free_projection_backward_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_final_normalization_forward_tests
        tests/engine/final_normalization_forward_tests.cpp
        "Should satisfy private Kokkos final normalization when the physical HIP route executes")
    target_include_directories(
        kokkos_final_normalization_forward_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_model_execution_tests
        tests/engine/model_execution_tests.cpp
        "Should satisfy complete Kokkos model execution when the physical HIP route executes")
    target_include_directories(
        kokkos_model_execution_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_engine_state_tests
        tests/engine/state_tests.cpp
        "Should satisfy atomic Kokkos engine state over the physical HIP route")
    target_include_directories(
        kokkos_engine_state_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_bf16_model_execution_tests
        tests/engine/bf16_model_execution_tests.cpp
        "Should retain BF16 Kokkos graph and cache storage when the physical HIP route executes")
    target_include_directories(
        kokkos_bf16_model_execution_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_resident_prediction_tests
        tests/engine/resident_prediction_tests.cpp
        "Should retain immutable load-once Kokkos prediction weights on the physical HIP route")
    target_include_directories(kokkos_resident_prediction_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    target_sources(kokkos_resident_prediction_tests PRIVATE
        tests/engine/resident_capability_physical_tests.cpp)
    target_compile_definitions(kokkos_resident_prediction_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/process-fixtures")
    set_tests_properties(
        "Should retain immutable load-once Kokkos prediction weights on the physical HIP route"
        PROPERTIES WORKING_DIRECTORY "${kamerton_repository}")
    kamerton_add_kokkos_physical_test(
        kokkos_adamw32_tests
        tests/optimizer/adamw32_tests.cpp
        "Should create and apply resident Kokkos AdamW32 state on the physical HIP route")
    target_include_directories(
        kokkos_adamw32_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/source/optimizer"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_optimizer_persistence_tests
        tests/optimizer/persistence_tests.cpp
        "Should dump and load complete Kokkos optimizer state through explicit transfers")
    target_sources(kokkos_optimizer_persistence_tests PRIVATE
        ../test/optimizer/shared_optimizer_layout_tests.cpp
        ../test/optimizer/shared_reset_material_tests.cpp)
    target_include_directories(
        kokkos_optimizer_persistence_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/optimizer"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    set_tests_properties(
        "Should dump and load complete Kokkos optimizer state through explicit transfers"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    kamerton_add_kokkos_physical_test(
        kokkos_optimizer_reset_tests
        tests/optimizer/reset_tests.cpp
        "Should reset complete resident Kokkos optimizer state atomically")
    target_sources(kokkos_optimizer_reset_tests PRIVATE
        tests/optimizer/reset_authority_tests.cpp)
    target_include_directories(
        kokkos_optimizer_reset_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/engine"
            "${CMAKE_CURRENT_SOURCE_DIR}/source/optimizer"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    set_tests_properties(
        "Should reset complete resident Kokkos optimizer state atomically"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    kamerton_add_kokkos_physical_test(
        kokkos_runner_training_tests
        tests/runner/training_tests.cpp
        "Should compose and atomically adopt resident Kokkos training steps")
    target_sources(kokkos_runner_training_tests PRIVATE
        tests/runner/resident_training_tests.cpp)
    target_include_directories(
        kokkos_runner_training_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source/optimizer"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_transaction_equivalence_tests
        tests/runner/transaction/transaction_equivalence_tests.cpp
        "Should compose Kokkos apply and monolithic training identically when the physical HIP route executes")
    target_include_directories(kokkos_transaction_equivalence_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    kamerton_add_kokkos_physical_test(
        kokkos_train_sequence_device_tests
        tests/runner/train_sequence_device_tests.cpp
        "Should match unrolled ordinary training when Kokkos cyclic train session finishes on pair zero or a nonzero pair")
    target_include_directories(kokkos_train_sequence_device_tests PRIVATE
        "${CMAKE_BINARY_DIR}/generated"
        "${CMAKE_CURRENT_SOURCE_DIR}/source/optimizer"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend")
    target_compile_definitions(kokkos_train_sequence_device_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/train-sequence-device-fixtures")
    set_tests_properties(
        "Should match unrolled ordinary training when Kokkos cyclic train session finishes on pair zero or a nonzero pair"
        PROPERTIES
            TIMEOUT 240
            WORKING_DIRECTORY "${kamerton_repository}")
    add_executable(kokkos_session_completion_device_tests
        tests/runner/session_completion_device_tests.cpp)
    set_property(TARGET kokkos_session_completion_device_tests
        PROPERTY KAMERTON_KOKKOS_PROVIDER TRUE)
    target_include_directories(kokkos_session_completion_device_tests PRIVATE
        "${CMAKE_BINARY_DIR}/generated")
    target_include_directories(kokkos_session_completion_device_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(kokkos_session_completion_device_tests PRIVATE
        kamerton_kokkos_checkpoint Kokkos::kokkos)
    target_compile_features(kokkos_session_completion_device_tests PRIVATE cxx_std_23)
    kamerton_enable_strict_warnings(kokkos_session_completion_device_tests)
    target_compile_definitions(kokkos_session_completion_device_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton-engine-cpp_kokkos>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/session-completion-device-fixtures")
    add_dependencies(kokkos_session_completion_device_tests kamerton-engine-cpp_kokkos)
    add_test(
        NAME "Should withhold Kokkos device session RUN ACK until shipping kernel or optimizer fence releases"
        COMMAND kokkos_session_completion_device_tests)
    set_tests_properties(
        "Should withhold Kokkos device session RUN ACK until shipping kernel or optimizer fence releases"
        PROPERTIES
            LABELS "${kamerton_kokkos_physical_test_labels}"
            TIMEOUT 240
            WORKING_DIRECTORY "${kamerton_repository}")
    kamerton_add_kokkos_physical_test(
        kokkos_calibrated_bf16_tests
        tests/calibrated/calibrated_gpu_bf16_tests.cpp
        "Should match all six BF16 stored-answer scenarios under TOL-001 when the Kokkos GPU route executes")
    target_compile_definitions(
        kokkos_calibrated_bf16_tests
        PRIVATE KAMERTON_RUNNER_REPOSITORY="${kamerton_repository}")
    set_tests_properties(
        "Should match all six BF16 stored-answer scenarios under TOL-001 when the Kokkos GPU route executes"
        PROPERTIES
            TIMEOUT 600
            WORKING_DIRECTORY "${kamerton_repository}")
endif()

# Bind only after all configured library/test targets have supplied their inputs.
set(kamerton_producer_engine cpp_kokkos)
set(kamerton_producer_extra_inputs
    "${CMAKE_CURRENT_SOURCE_DIR}/source/runner/producer/producer_build.hpp.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/source/runner/registration_proposal.hpp.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/${kamerton_kokkos_proposal_file}"
    "${kamerton_repository}/spec/engines.json"
    "${kamerton_strict_fixture_path}"
    "${kamerton_repository}/tests/conformance/selftest-fixtures/manifest.json")
if(BUILD_TESTING)
    kamerton_cpp_test_headers("${kamerton_repository}" test_headers)
    list(APPEND kamerton_producer_extra_inputs ${test_headers})
endif()
kamerton_cpp_producer_metadata("${kamerton_repository}"
    ${kamerton_producer_extra_inputs})
configure_file(source/runner/producer/producer_build.hpp.in
    "${CMAKE_BINARY_DIR}/generated/producer_build.hpp" @ONLY)
