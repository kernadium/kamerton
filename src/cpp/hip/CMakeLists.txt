cmake_minimum_required(VERSION 3.28)

project(KamertonHipFoundation VERSION 0.1.0 LANGUAGES CXX)

# Release binaries target this host; HIP's device target stays independent.
# Directory options also cover the backend-free C++ family subdirectories.
if(NOT MSVC)
    add_compile_options(
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-march=native>"
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:HIP>>:SHELL:-Xarch_host -march=native>")
endif()

include(CTest)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/strict_warnings.cmake")

option(
    KAMERTON_ENABLE_HIP_HARD_SEAM
    "Build the physical HIP hard-seam backend"
    OFF)
option(
    KAMERTON_ENABLE_CLANG_TIDY
    "Run the measured production-source clang-tidy policy"
    OFF)
option(
    KAMERTON_ENABLE_SANITIZERS
    "Instrument host C++ and its tests with AddressSanitizer and UndefinedBehaviorSanitizer"
    OFF)
option(
    KAMERTON_ENABLE_CXX_COVERAGE
    "Instrument C++ translation units with LLVM source-based coverage (COV-001 C++ row)"
    OFF)

if(KAMERTON_ENABLE_SANITIZERS AND KAMERTON_ENABLE_HIP_HARD_SEAM)
    message(FATAL_ERROR
        "The sanitizer preset is host-only and cannot be combined with the HIP hard seam")
endif()

# Before any target exists, so every target's HIP_ARCHITECTURES starts from
# the selected target.
if(KAMERTON_ENABLE_HIP_HARD_SEAM)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/gpu_target.cmake")
    kamerton_select_gpu_target(kamerton_hip_target CMAKE_HIP_ARCHITECTURES
        "Build the host-only configuration (KAMERTON_ENABLE_HIP_HARD_SEAM=OFF builds and tests everything except the GPU route).")
endif()

if(KAMERTON_ENABLE_CXX_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "C++ coverage requires Clang source-based coverage")
    endif()
    if(KAMERTON_ENABLE_SANITIZERS)
        message(FATAL_ERROR "C++ coverage and the sanitizer preset are separate builds")
    endif()
    # Every instrumented process, including engine children that process tests
    # start with an isolated environment, writes its own raw profile here; %p
    # and %m keep concurrent processes and distinct binaries apart.
    set(KAMERTON_CXX_COVERAGE_PROFILE_PATTERN
        "${CMAKE_BINARY_DIR}/../profiles/%p-%m.profraw"
        CACHE STRING "LLVM raw-profile path pattern compiled into instrumented binaries")
    # C++ translation units only: on ROCm 10.0.0, instrumenting HIP translation
    # units aborted every HIP process, so .hip kernels and their launchers stay
    # uninstrumented under the pinned toolchain (see COV-001 C++ row,
    # hip_instrumentation_limitation), and HIP-only headers are
    # compiler-nonreportable.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}>"
        "$<$<COMPILE_LANGUAGE:CXX>:-fcoverage-mapping>")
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

check_cxx_compiler_flag("-Og" KAMERTON_HAS_DEBUG_OPTIMIZATION)
check_cxx_compiler_flag(
    "-fstack-protector-strong"
    KAMERTON_HAS_STACK_PROTECTOR_STRONG)
check_cxx_compiler_flag(
    "-ftrivial-auto-var-init=zero"
    KAMERTON_HAS_TRIVIAL_AUTO_VAR_INIT_ZERO)
check_cxx_compiler_flag(
    "-fstack-clash-protection"
    KAMERTON_HAS_STACK_CLASH_PROTECTION)
check_cxx_compiler_flag(
    "-fcf-protection"
    KAMERTON_HAS_CONTROL_FLOW_PROTECTION)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    check_cxx_compiler_flag(
        "-Wunsafe-buffer-usage"
        KAMERTON_HAS_UNSAFE_BUFFER_USAGE_WARNING)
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

check_cxx_source_compiles(
    "#include <version>
     #ifndef __GLIBCXX__
     #error This C++ standard library is not libstdc++.
     #endif
     int main() { return 0; }"
    KAMERTON_USES_LIBSTDCXX)

if(KAMERTON_HAS_DEBUG_OPTIMIZATION)
    set(kamerton_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "-Og -Werror -D_FORTIFY_SOURCE=3")
    check_cxx_source_compiles(
        "#include <features.h>
         #if !defined(__USE_FORTIFY_LEVEL) || __USE_FORTIFY_LEVEL != 3
         #error Fortify level 3 is unavailable.
         #endif
         int main() { return 0; }"
        KAMERTON_HAS_FORTIFY_SOURCE_3)
    set(CMAKE_REQUIRED_FLAGS "${kamerton_saved_required_flags}")
endif()

if(NOT KAMERTON_HAS_DEBUG_OPTIMIZATION)
    message(STATUS "Host hardening unavailable: -Og")
endif()
if(NOT KAMERTON_HAS_STACK_PROTECTOR_STRONG)
    message(STATUS "Host hardening unavailable: -fstack-protector-strong")
endif()
if(NOT KAMERTON_HAS_TRIVIAL_AUTO_VAR_INIT_ZERO)
    message(STATUS "Host hardening unavailable: -ftrivial-auto-var-init=zero")
endif()
if(NOT KAMERTON_HAS_STACK_CLASH_PROTECTION)
    message(STATUS "Host hardening unavailable: -fstack-clash-protection")
endif()
if(NOT KAMERTON_HAS_CONTROL_FLOW_PROTECTION)
    message(STATUS "Host hardening unavailable: -fcf-protection")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
   NOT KAMERTON_HAS_UNSAFE_BUFFER_USAGE_WARNING)
    message(STATUS "Host static analysis unavailable: -Wunsafe-buffer-usage")
endif()
if(NOT KAMERTON_USES_LIBSTDCXX)
    message(STATUS "Host hardening unavailable: _GLIBCXX_ASSERTIONS requires libstdc++")
endif()
if(NOT KAMERTON_HAS_FORTIFY_SOURCE_3)
    message(STATUS "Host hardening unavailable: _FORTIFY_SOURCE=3 requires supporting libc")
endif()

set(kamerton_scheduled_host_toolchain FALSE)
if((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
    CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16) OR
   (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
    CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 22))
    set(kamerton_scheduled_host_toolchain TRUE)
endif()
if(kamerton_scheduled_host_toolchain)
    set(kamerton_missing_required_hardening)
    foreach(kamerton_required_feature
            KAMERTON_HAS_DEBUG_OPTIMIZATION
            KAMERTON_HAS_STACK_PROTECTOR_STRONG
            KAMERTON_HAS_TRIVIAL_AUTO_VAR_INIT_ZERO
            KAMERTON_HAS_STACK_CLASH_PROTECTION
            KAMERTON_HAS_CONTROL_FLOW_PROTECTION
            KAMERTON_USES_LIBSTDCXX
            KAMERTON_HAS_FORTIFY_SOURCE_3)
        if(NOT ${kamerton_required_feature})
            list(APPEND kamerton_missing_required_hardening
                 "${kamerton_required_feature}")
        endif()
    endforeach()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
       NOT KAMERTON_HAS_UNSAFE_BUFFER_USAGE_WARNING)
        list(APPEND kamerton_missing_required_hardening
             "KAMERTON_HAS_UNSAFE_BUFFER_USAGE_WARNING")
    endif()
    if(kamerton_missing_required_hardening)
        list(JOIN kamerton_missing_required_hardening ", "
             kamerton_missing_required_hardening_text)
        message(FATAL_ERROR
            "Scheduled host toolchain is missing required hardening: ${kamerton_missing_required_hardening_text}")
    endif()
endif()

if(KAMERTON_ENABLE_SANITIZERS)
    set(kamerton_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
    set(kamerton_saved_required_link_options "${CMAKE_REQUIRED_LINK_OPTIONS}")
    set(CMAKE_REQUIRED_FLAGS
        "-O1 -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined")
    set(CMAKE_REQUIRED_LINK_OPTIONS
        -fno-sanitize-recover=all
        -fsanitize=address,undefined)
    check_cxx_source_compiles(
        "int main() { return 0; }"
        KAMERTON_HAS_WORKING_ADDRESS_UNDEFINED_SANITIZERS)
    set(CMAKE_REQUIRED_FLAGS "${kamerton_saved_required_flags}")
    set(CMAKE_REQUIRED_LINK_OPTIONS
        "${kamerton_saved_required_link_options}")
    if(NOT KAMERTON_HAS_WORKING_ADDRESS_UNDEFINED_SANITIZERS)
        message(FATAL_ERROR
            "The sanitizer preset requires working AddressSanitizer and UndefinedBehaviorSanitizer")
    endif()
endif()

find_program(KAMERTON_CLANG_FORMAT NAMES clang-format REQUIRED)
file(
    GLOB_RECURSE kamerton_cpp_format_sources
    CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hip"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../runner/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../runner/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../determinism/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../determinism/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/*.hpp")
file(GLOB kamerton_cpp_family_test_support CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/include/doctest/doctest.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/calibrated/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/optimizer/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/optimizer/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../test/runner/*.cpp")
list(APPEND kamerton_cpp_format_sources ${kamerton_cpp_family_test_support})
add_custom_target(
    cpp_format_check
    COMMAND
        "${KAMERTON_CLANG_FORMAT}" --dry-run --Werror
        ${kamerton_cpp_format_sources}
    COMMENT "Checking C++ formatting"
    VERBATIM)

if(KAMERTON_ENABLE_CLANG_TIDY)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR
            "The clang-tidy preset requires a Clang C++ compilation database")
    endif()
    # clang-tidy parses with its own Clang, so it is pinned to the LLVM that
    # compiles this build: the host preset's system Clang and the hard-seam
    # preset's ROCm Clang are different LLVM releases, and only the ROCm
    # clang-tidy parses the HIP kernel translation units.
    cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH kamerton_cxx_compiler_directory)
    find_program(
        KAMERTON_CLANG_TIDY
        NAMES clang-tidy
        HINTS "${kamerton_cxx_compiler_directory}"
        NO_DEFAULT_PATH
        REQUIRED)
    execute_process(
        COMMAND "${KAMERTON_CLANG_TIDY}" --version
        OUTPUT_VARIABLE kamerton_clang_tidy_version
        COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "LLVM version ([0-9]+)\\."
        kamerton_clang_tidy_version_match "${kamerton_clang_tidy_version}")
    set(kamerton_clang_tidy_major "${CMAKE_MATCH_1}")
    string(REGEX MATCH "^[0-9]+"
        kamerton_cxx_compiler_major "${CMAKE_CXX_COMPILER_VERSION}")
    if(NOT kamerton_clang_tidy_major STREQUAL kamerton_cxx_compiler_major)
        message(FATAL_ERROR
            "clang-tidy ${KAMERTON_CLANG_TIDY} is not from LLVM "
            "${kamerton_cxx_compiler_major}, which compiles this build")
    endif()
    file(
        GLOB_RECURSE kamerton_cpp_tidy_sources
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runner/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../determinism/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../dtypes/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation/source/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack/source/*.cpp")
    # The host-only tidy preset does not enable the physical HIP hard seam, so
    # its compilation database intentionally has no command for backend TUs.
    # The hard-seam preset's database has one for every backend C++ and HIP TU.
    if(KAMERTON_ENABLE_HIP_HARD_SEAM)
        file(
            GLOB_RECURSE kamerton_cpp_tidy_hip_sources
            CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/source/backend/*.hip")
        list(APPEND kamerton_cpp_tidy_sources ${kamerton_cpp_tidy_hip_sources})
    else()
        list(
            FILTER kamerton_cpp_tidy_sources
            EXCLUDE REGEX "/source/backend/")
    endif()
    include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/clang_tidy_rules.cmake")
    kamerton_add_clang_tidy_target(
        TARGET cpp_tidy_check
        CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../.clang-tidy"
        CLANG_TIDY "${KAMERTON_CLANG_TIDY}"
        CLANG_TIDY_VERSION "${kamerton_clang_tidy_version}"
        SOURCE_INVENTORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.."
        WARNINGS_AS_ERRORS "${KAMERTON_WARNINGS_AS_ERRORS}"
        COMMENT "Checking production C++ with the measured clang-tidy policy"
        SOURCES ${kamerton_cpp_tidy_sources})
endif()

add_library(kamerton_hip_foundation STATIC)
target_sources(
    kamerton_hip_foundation
    PRIVATE
        source/backend/nonfinite_device_status/nonfinite_device_status.cpp
        source/engine/capabilities.cpp
        source/engine/activation_cache/activation_cache_restore.cpp
        source/engine/engine_error.cpp
        source/engine/gradient_registry.cpp
        source/engine/initialization.cpp
        source/engine/materialization_capacity.cpp
        source/engine/parameter_registry.cpp
        source/engine/state.cpp
        source/kernels/kernel_contract.cpp
        source/optimizer/arithmetic.cpp
        source/optimizer/artifact_codec.cpp
        source/optimizer/device/device_step.cpp
        source/optimizer/device/device_publication.cpp
        source/optimizer/device/device_reset.cpp
        source/optimizer/device/device_step_moments.cpp
        source/optimizer/ledger/ledger_codec.cpp
        source/optimizer/ledger/ledger_types.cpp
        source/optimizer/layout.cpp
        source/optimizer/persistence/persistence.cpp
        source/optimizer/persistence/persistence_types.cpp
        source/optimizer/q8/q8_codebook.cpp
        source/optimizer/q8/q8_codec.cpp
        source/optimizer/reset/reset.cpp
        source/optimizer/reset/reset_event.cpp
        source/optimizer/reset/reset_material.cpp
        source/optimizer/reset/reset_transition.cpp
        source/optimizer/reset/reset_types.cpp
        source/optimizer/reset/reset_authority_types.cpp
        source/optimizer/state/state_codec.cpp
        source/optimizer/state/state_factory.cpp
        source/optimizer/state/state_types.cpp
        source/optimizer/state/state_validation.cpp
        source/optimizer/transaction_generation.cpp
        source/optimizer/update_cohorts.cpp
        source/random_number_generation/neuron_reset_address.cpp)
target_include_directories(
    kamerton_hip_foundation
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_hip_foundation PUBLIC cxx_std_26)
set_target_properties(
    kamerton_hip_foundation
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON)

function(kamerton_enable_strict_warnings target)
    kamerton_apply_strict_warning_flags(${target})
    if(MSVC)
        target_compile_options(${target} PRIVATE /fp:precise)
    else()
        # The HIP kernel translation unit is deliberately excluded: these are
        # host hardening and host static-analysis flags, and several are not
        # meaningful for the amdgcn device compilation.
        set(kamerton_checked_host
            "$<AND:$<COMPILE_LANGUAGE:CXX>,$<OR:$<NOT:$<CONFIG:Release>>,$<BOOL:$<TARGET_PROPERTY:KAMERTON_TEST_TARGET>>>>")
        target_compile_options(
            ${target}
            PRIVATE
                "$<$<AND:$<BOOL:${KAMERTON_HAS_DEBUG_OPTIMIZATION}>,$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-Og>")
        if(KAMERTON_USES_LIBSTDCXX)
            target_compile_definitions(
                ${target}
                PRIVATE "$<${kamerton_checked_host}:_GLIBCXX_ASSERTIONS>")
        endif()
        if(KAMERTON_HAS_FORTIFY_SOURCE_3)
            target_compile_definitions(
                ${target}
                PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:_FORTIFY_SOURCE=3>")
        endif()
        if(KAMERTON_HAS_STACK_PROTECTOR_STRONG)
            target_compile_options(
                ${target}
                PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fstack-protector-strong>")
        endif()
        if(KAMERTON_HAS_TRIVIAL_AUTO_VAR_INIT_ZERO)
            target_compile_options(
                ${target}
                PRIVATE "$<${kamerton_checked_host}:-ftrivial-auto-var-init=zero>")
        endif()
        if(KAMERTON_HAS_STACK_CLASH_PROTECTION)
            target_compile_options(
                ${target}
                PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fstack-clash-protection>")
        endif()
        if(KAMERTON_HAS_CONTROL_FLOW_PROTECTION)
            target_compile_options(
                ${target}
                PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fcf-protection>")
        endif()
        target_compile_options(
            ${target}
            PRIVATE
                -ffp-contract=${KAMERTON_FP_CONTRACT}
                -fno-fast-math)
        target_compile_definitions(
            ${target}
            PRIVATE KAMERTON_FP_CONTRACT="${KAMERTON_FP_CONTRACT}")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
           KAMERTON_HAS_UNSAFE_BUFFER_USAGE_WARNING)
            target_compile_options(
                ${target}
                PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wunsafe-buffer-usage>")
        endif()
        if(KAMERTON_ENABLE_SANITIZERS)
            target_compile_options(
                ${target}
                PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:-O1>"
                    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
                    "$<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
                    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>")
            target_link_options(
                ${target}
                PRIVATE
                    "$<$<LINK_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
                    "$<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>")
        endif()
    endif()
endfunction()

if(NOT TARGET Kamerton::CppDeterminism)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../determinism"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-determinism")
endif()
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
if(NOT TARGET Kamerton::CppOptimizerRepresentation)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../optimizer"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-optimizer-representation")
endif()
if(NOT TARGET Kamerton::CppCryptography)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-cryptography")
endif()
if(NOT TARGET Kamerton::CppTensorPackSerialization)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-tensorpack")
endif()
if(NOT TARGET Kamerton::CppDiagnostics)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-diagnostics")
endif()
if(NOT TARGET Kamerton::CppRandomNumberGeneration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../random_number_generation"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-random-number-generation")
endif()
target_link_libraries(
    kamerton_hip_foundation
    PUBLIC
        Kamerton::CppArtifacts
        Kamerton::CppContracts
        Kamerton::CppConfiguration
        Kamerton::CppOptimizerRepresentation
        Kamerton::CppDeterminism
        Kamerton::CppTensorPackSerialization
        Kamerton::CppDTypes
        Kamerton::CppDiagnostics
        Kamerton::CppRandomNumberGeneration
    PRIVATE
        Kamerton::CppCryptography)

kamerton_enable_strict_warnings(kamerton_cpp_cryptography)
kamerton_enable_strict_warnings(kamerton_cpp_contracts)
kamerton_enable_strict_warnings(kamerton_cpp_artifacts)
kamerton_enable_strict_warnings(kamerton_cpp_runner)
kamerton_enable_strict_warnings(kamerton_cpp_configuration)
kamerton_enable_strict_warnings(kamerton_cpp_dtypes)
kamerton_enable_strict_warnings(kamerton_cpp_optimizer_representation)
kamerton_enable_strict_warnings(kamerton_cpp_diagnostics)
kamerton_enable_strict_warnings(kamerton_cpp_random_number_generation)
kamerton_enable_strict_warnings(kamerton_cpp_determinism)
kamerton_enable_strict_warnings(kamerton_cpp_tensorpack_serialization)
kamerton_enable_strict_warnings(kamerton_hip_foundation)

# Runner coordinates foundation and the optional device implementation; the
# numerical foundation/device libraries never depend back on runner.
add_library(kamerton_hip_runner STATIC
        source/runner/application/application.cpp
        source/runner/application/application_graph.cpp
    source/runner/application/application_selftest.cpp
    source/runner/application/application_capabilities.cpp
    source/runner/application/application_initialization.cpp
    source/runner/apply_optimizer.cpp
    source/runner/backward.cpp
    source/runner/capability/capability_authentication.cpp
    source/runner/capability/capability_reference_authentication.cpp
    source/runner/capability/capability_authentication_rows.cpp
    source/runner/capability/capability_evidence.cpp
    source/runner/capability/capability_json_pointer.cpp
    source/runner/capability/capability_registry.cpp
    source/runner/capability/capability_route.cpp
    source/runner/capability/capability_topology.cpp
    source/runner/selftest/common_selftest_inventory.cpp
    source/runner/selftest/common_selftest_execution.cpp
    source/runner/selftest/graph_selftest_execution.cpp
    source/runner/selftest/optimizer_selftest_execution.cpp
    source/runner/selftest/private_selftest.cpp
    source/runner/selftest/private_selftest_identity.cpp
    source/runner/device/device_backward.cpp
    source/runner/device/device_train.cpp
    source/runner/device/device_forward.cpp
    source/runner/dispatch.cpp
    source/runner/forward.cpp
        source/runner/forward_sequence.cpp
    source/runner/initialization.cpp
    source/runner/gradient_snapshot/gradient_snapshot.cpp
        source/runner/gradient_snapshot/gradient_snapshot_admission.cpp
        source/runner/snapshot_admission.cpp
        source/runner/activation_cache_admission.cpp
        source/runner/cached_backward.cpp
        source/runner/dump_activations.cpp
    source/runner/ordered_batch.cpp
    source/runner/process.cpp
    source/runner/ordinary_session_process.cpp
    source/runner/producer/producer_identity.cpp
    source/runner/producer/producer_report.cpp
    source/runner/parameter_state_report.cpp
    source/runner/publication.cpp
    source/runner/report_authentication.cpp
    source/runner/report_outcome.cpp
    source/runner/reset/reset.cpp
    source/runner/selftest/selftest_roster.cpp
    source/runner/training/train.cpp
    source/runner/training/training_capacity.cpp
    source/runner/training/train_step.cpp
    source/runner/training/training_lineage.cpp
    source/runner/training/training_state.cpp)

# Inline build facts for the mandatory graph-snapshot producer. An uncommitted
# build remains useful for development, but cannot publish producer identity.
# Reconfiguration observes changes to the actual native build inputs and Git
# identity; a binary reports its embedded verified input tree, never runtime HEAD.
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../.." kamerton_repository)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/producer_metadata.cmake")
set(kamerton_producer_tests false)
if(BUILD_TESTING)
    set(kamerton_producer_tests true)
endif()
# Producer build metadata retains the executing driver target. This is not
# a public CPU route or a HIP runtime target-identity observation.
set(kamerton_clang_target_triple "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-target-triple
        RESULT_VARIABLE kamerton_target_query_exit
        OUTPUT_VARIABLE kamerton_clang_target_triple
        ERROR_VARIABLE kamerton_target_query_error
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT kamerton_target_query_exit EQUAL 0 OR
       NOT kamerton_clang_target_triple MATCHES "^[A-Za-z0-9_.+-]+$")
        message(FATAL_ERROR "Exact Clang target query failed: ${kamerton_target_query_error}")
    endif()
endif()
# The current generated inventory supplies inner runtime identities.
configure_file(
    "${kamerton_repository}/tests/conformance/selftest-fixtures/manifest.json"
    "${CMAKE_CURRENT_BINARY_DIR}/cpp-selftest-inventory.json" COPYONLY)
target_include_directories(kamerton_hip_runner PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(kamerton_hip_runner
    PUBLIC kamerton_hip_foundation Kamerton::CppArtifacts Kamerton::CppRunner
    PRIVATE Kamerton::CppCryptography Kamerton::CppDTypes)
kamerton_enable_strict_warnings(kamerton_hip_runner)

if(KAMERTON_ENABLE_CLANG_TIDY)
    # CMake's C++26 dependency scanner materializes module-map response files
    # during the build; clang-tidy needs those files before using this database.
    add_dependencies(cpp_tidy_check kamerton_hip_foundation kamerton_hip_runner)
endif()

if(KAMERTON_ENABLE_HIP_HARD_SEAM)
    # The engine route table owns the declared target; actual offload targets
    # still come from CMAKE_HIP_ARCHITECTURES and retain their producer binding.
    set(kamerton_hip_route_table
        "${CMAKE_CURRENT_SOURCE_DIR}/source/backend/hip_device/hip_execution_routes.hpp")
    # Intentional bounded literal read: one compile_target field must retain
    # this spelling/format, otherwise configure refuses. No generated route
    # registry or alternate target authority is introduced for this one value.
    file(STRINGS "${kamerton_hip_route_table}" kamerton_hip_route_target
        REGEX "^[ ]*\\.compile_target = \"[A-Za-z0-9_+-]+\",$")
    list(LENGTH kamerton_hip_route_target kamerton_hip_route_target_count)
    if(NOT kamerton_hip_route_target_count EQUAL 1)
        message(FATAL_ERROR "HIP route table must declare exactly one compile target")
    endif()
    string(REGEX REPLACE
        "^[ ]*\\.compile_target = \"([A-Za-z0-9_+-]+)\",$" "\\1"
        kamerton_hip_route_target "${kamerton_hip_route_target}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${kamerton_hip_route_table}")
    kamerton_require_registered_gpu_target("${kamerton_hip_target}"
        "${kamerton_hip_target_ORIGIN}" "${kamerton_hip_route_target}"
        "the HIP route table, hip_execution_routes.hpp")
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
    find_package(rocm-core CONFIG REQUIRED)
    find_package(hipblaslt CONFIG REQUIRED)

    add_library(
        kamerton_hip_device_hard_seam STATIC
        source/backend/matrix_multiplication/bf16_matrix_multiplication.cpp
        source/backend/dense/dense_backward_kernel.hip
        source/backend/dense/dense_forward_kernel.hip
        source/backend/dtype_conversion/dtype_conversion.cpp
        source/backend/dtype_conversion/dtype_conversion_kernel.hip
        source/backend/residual_graph/final_normalized_residual_graph_state.cpp
        source/backend/graph_loss/graph_loss_forward_state.cpp
        source/backend/hip_device/hip_device_executor.cpp
        source/backend/hip_device/hip_device_graph_results.cpp
        source/backend/hip_device/hip_device_validation.cpp
        source/backend/hip_runtime_device_query.cpp
        source/backend/matrix_multiplication/hipblaslt_matrix_route.cpp
        source/backend/matrix_multiplication/hipblaslt_prepared_product.cpp
        source/backend/residual_graph/input_projected_residual_graph_state.cpp
        source/backend/mean_squared_error/mean_squared_error_kernel.hip
        source/backend/mean_squared_error/mean_squared_error_state.cpp
        source/backend/optimizer_device/optimizer_device_port.cpp
        source/backend/optimizer_device/optimizer_device_program.cpp
        source/backend/optimizer_device/optimizer_device_program_launch.hip
        source/backend/residual_graph/output_projected_residual_graph_state.cpp
        source/backend/residual_block/residual_block_backward.cpp
        source/backend/residual_block/residual_block_backward_kernel.hip
        source/backend/silu_backward_kernel.hip
        source/backend/residual_block/residual_block_backward_state.cpp
        source/backend/residual_block/residual_block_forward.cpp
        source/backend/residual_block/residual_block_forward_kernel.hip
        source/backend/residual_block/residual_block_state.cpp
        source/backend/residual_graph/residual_graph_backward.cpp
        source/backend/residual_graph/residual_graph_backward_resident.cpp
        source/backend/residual_graph/residual_graph_backward_work.cpp
        source/backend/residual_graph/residual_graph_forward.cpp
        source/backend/graph_loss/graph_loss_forward.cpp
        source/backend/device_storage/device_graph_cache.cpp
        source/backend/residual_graph/residual_graph_output_only.cpp
        source/backend/residual_graph/residual_graph_output_buffers.cpp
        source/backend/residual_graph/residual_graph_inference.cpp
        source/backend/residual_graph/device_graph_request.cpp
        source/backend/residual_graph/resident_prediction_facade.cpp
        source/backend/residual_graph/resident_graph_prediction.cpp
        source/backend/residual_graph/residual_graph_prepare.cpp
        source/backend/softmax_cross_entropy/softmax_cross_entropy_backward_kernel.hip
        source/backend/softmax_cross_entropy/softmax_cross_entropy_forward_kernel.hip
        source/backend/rms_norm/rms_norm_forward_kernel.hip)
    target_include_directories(
        kamerton_hip_device_hard_seam
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source/backend")
    target_link_libraries(
        kamerton_hip_device_hard_seam
        PUBLIC kamerton_hip_foundation
        PRIVATE hip::host roc::hipblaslt rocm-core)
    target_compile_features(kamerton_hip_device_hard_seam PUBLIC cxx_std_26)
    set_target_properties(
        kamerton_hip_device_hard_seam
        PROPERTIES
            HIP_STANDARD 23
            HIP_STANDARD_REQUIRED ON
            POSITION_INDEPENDENT_CODE ON)
    kamerton_enable_strict_warnings(kamerton_hip_device_hard_seam)
    # Debug HIP translation units otherwise compile device code at -O0. On
    # ROCm 10.0.0 / libamdhip64 7.15.26333, -O0 emitted the implicit
    # hidden_hostcall_buffer kernel argument and its hostcall listener left the
    # runtime's exit guard spinning after publication. cpp_hip kernels use no
    # hostcall service (device printf, assert or malloc), so device code
    # compiles with -Og in Debug builds under the pinned toolchain; the
    # execution floating-point options above govern both compilations. The
    # hostcall census test below fails if any embedded kernel declares
    # hidden_hostcall_buffer.
    target_compile_options(
        kamerton_hip_device_hard_seam
        PRIVATE "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:SHELL:-Xarch_device -Og>")
    # compile_target: the capability evidence records the offload architectures
    # the device code was compiled for, never an architecture it infers.
    target_compile_definitions(
        kamerton_hip_runner
        PRIVATE
            KAMERTON_HAS_HIP_DEVICE=1
            KAMERTON_HIP_OFFLOAD_ARCHITECTURES="${CMAKE_HIP_ARCHITECTURES}")
    target_link_libraries(kamerton_hip_runner PRIVATE kamerton_hip_device_hard_seam)
    if(KAMERTON_ENABLE_CLANG_TIDY)
        add_dependencies(cpp_tidy_check kamerton_hip_device_hard_seam)
    endif()
endif()

add_executable(kamerton_hip source/runner/main.cpp)
target_link_libraries(kamerton_hip PRIVATE kamerton_hip_runner)
set_target_properties(kamerton_hip PROPERTIES OUTPUT_NAME kamerton-engine-cpp_hip)
kamerton_enable_strict_warnings(kamerton_hip)

if(KAMERTON_ENABLE_CLANG_TIDY)
    # The compile database includes main.cpp, whose module map needs this target's scan.
    add_dependencies(cpp_tidy_check kamerton_hip)
endif()

if(BUILD_TESTING)
    function(kamerton_configure_test target)
        set_property(TARGET ${target} PROPERTY KAMERTON_TEST_TARGET TRUE)
        target_include_directories(
            ${target}
            SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
        kamerton_enable_strict_warnings(${target})
        # Clang 22 diagnoses doctest's __COUNTER__ macro expansion under
        # -Wpedantic; Clang 24+ admits __COUNTER__ without suppression.
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
           CMAKE_CXX_COMPILER_VERSION VERSION_LESS 23)
            target_compile_options(${target} PRIVATE -Wno-c2y-extensions)
        endif()
    endfunction()

    kamerton_configure_test(cpp_protocol_contract_tests)
    kamerton_configure_test(cpp_shared_runner_tests)
    kamerton_configure_test(cpp_process_environment_tests)

    add_executable(
        random_number_generation_tests
        tests/random_number_generation/random_number_generation_tests.cpp)
    target_link_libraries(random_number_generation_tests PRIVATE kamerton_hip_foundation)
    kamerton_configure_test(random_number_generation_tests)
    add_test(
        NAME "Should satisfy random-number-generation KATs when the frozen leaf is exercised"
        COMMAND random_number_generation_tests)

    add_executable(
        strict_scalar_math_tests
        ../test/strict_scalar_math_tests.cpp)
    target_link_libraries(strict_scalar_math_tests PRIVATE Kamerton::CppDeterminism)
    kamerton_configure_test(strict_scalar_math_tests)
    add_test(
        NAME "Should retain shared scalar witness results when the frozen leaf is exercised"
        COMMAND strict_scalar_math_tests)

    add_executable(data_type_tests tests/data_type/data_type_tests.cpp)
    target_link_libraries(data_type_tests PRIVATE kamerton_hip_foundation)
    kamerton_configure_test(data_type_tests)
    set(data_type_test_name
        "Should satisfy data-type KATs when the frozen leaf is exercised")
    add_test(NAME "${data_type_test_name}" COMMAND data_type_tests)
    set_tests_properties(
        "${data_type_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        tensor_conversion_tests
        tests/data_type/tensor_conversion_tests.cpp)
    target_link_libraries(
        tensor_conversion_tests PRIVATE kamerton_hip_foundation)
    kamerton_configure_test(tensor_conversion_tests)
    add_test(
        NAME "Should satisfy tensor conversion when every layout class is exercised"
        COMMAND tensor_conversion_tests)

    add_executable(
        configuration_tests
        tests/configuration/configuration_tests.cpp
        tests/configuration/configuration_oracle_tests.cpp
        tests/configuration/configuration_parser_tests.cpp
        tests/configuration/configuration_refusal_tests.cpp
        tests/configuration/configuration_utf8_tests.cpp
        tests/configuration/initialization_record_tests.cpp
        ../optimizer/tests/fixed_json_cursor_tests.cpp
        ../optimizer/tests/neuron_reset_event_tests.cpp
        ../configuration/tests/lineage_records_tests.cpp
        tests/configuration/optimizer_state_compatibility_tests.cpp)
    target_link_libraries(
        configuration_tests
        PRIVATE
            kamerton_hip_foundation
            Kamerton::CppOptimizerRepresentation
            Kamerton::CppArtifacts
            Kamerton::CppCryptography)
    target_include_directories(
        configuration_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/source")
    kamerton_configure_test(configuration_tests)
    set(configuration_test_name
        "Should satisfy configuration KATs when the frozen leaf is exercised")
    add_test(NAME "${configuration_test_name}" COMMAND configuration_tests)
    set_tests_properties(
        "${configuration_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        parameter_shape_plan_tests
        tests/configuration/parameter_shape_plan_tests.cpp)
    target_link_libraries(
        parameter_shape_plan_tests PRIVATE kamerton_hip_foundation)
    kamerton_configure_test(parameter_shape_plan_tests)
    add_test(
        NAME "Should satisfy parameter-shape KATs when the frozen leaf is exercised"
        COMMAND parameter_shape_plan_tests)

    add_executable(
        tensorpack_tests
        tests/tensorpack/crc32_equivalence_tests.cpp
        tests/tensorpack/tensorpack_tests.cpp
        tests/tensorpack/tensorpack_resource_tests.cpp
        ../tensorpack/tests/record_inventory_tests.cpp)
    target_link_libraries(tensorpack_tests PRIVATE
        kamerton_hip_foundation Kamerton::CppArtifacts Kamerton::CppCryptography)
    kamerton_configure_test(tensorpack_tests)
    set(tensorpack_test_name
        "Should satisfy TensorPack byte KATs when the frozen leaf is exercised")
    add_test(NAME "${tensorpack_test_name}" COMMAND tensorpack_tests)
    set_tests_properties(
        "${tensorpack_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        engine_initialization_tests
        tests/engine/initialization_tests.cpp
        tests/engine/materialization_capacity_tests.cpp)
    target_link_libraries(
        engine_initialization_tests
        PRIVATE
            kamerton_hip_foundation
            Kamerton::CppCryptography)
    kamerton_configure_test(engine_initialization_tests)
    set(engine_initialization_test_name
        "Should satisfy engine initialization KATs when ownership is published")
    add_test(
        NAME "${engine_initialization_test_name}"
        COMMAND engine_initialization_tests)
    set_tests_properties(
        "${engine_initialization_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        engine_neuron_reset_tests
        tests/engine/neuron_reset_tests.cpp)
    target_link_libraries(
        engine_neuron_reset_tests
        PRIVATE
            kamerton_hip_runner
            Kamerton::CppCryptography)
    target_include_directories(
        engine_neuron_reset_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source")
    kamerton_configure_test(engine_neuron_reset_tests)
    set(engine_neuron_reset_test_name
        "Should satisfy PRNG-001 neuron reset KATs when reset material is drawn")
    add_test(
        NAME "${engine_neuron_reset_test_name}"
        COMMAND engine_neuron_reset_tests)
    set_tests_properties(
        "${engine_neuron_reset_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        engine_state_and_capability_tests
        tests/engine/state_and_capability_tests.cpp
        tests/engine/gradient_state_tests.cpp)
    target_link_libraries(
        engine_state_and_capability_tests
        PRIVATE
            kamerton_hip_foundation
            Kamerton::CppCryptography)
    kamerton_configure_test(engine_state_and_capability_tests)
    set(engine_state_and_capability_test_name
        "Should preserve engine state when persistence and capabilities are exercised")
    add_test(
        NAME "${engine_state_and_capability_test_name}"
        COMMAND engine_state_and_capability_tests)
    set_tests_properties(
        "${engine_state_and_capability_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        optimizer_tests
        tests/optimizer/optimizer_tests.cpp
        tests/optimizer/optimizer_large_state_tests.cpp
        tests/optimizer/optimizer_reset_and_q8_tests.cpp
        tests/optimizer/q8_codec_tests.cpp
        tests/optimizer/optimizer_known_answer_tests.cpp
        tests/optimizer/current_configuration_tests.cpp
        tests/optimizer/optimizer_state_validation_tests.cpp
        ../test/optimizer/shared_optimizer_layout_tests.cpp
        ../test/optimizer/shared_reset_material_tests.cpp)
    target_link_libraries(
        optimizer_tests
        PRIVATE
            kamerton_hip_runner
            Kamerton::CppCryptography)
    target_include_directories(
        optimizer_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source")
    kamerton_configure_test(optimizer_tests)
    set(optimizer_test_name
        "Should satisfy optimizer contracts when state transactions execute")
    add_test(NAME "${optimizer_test_name}" COMMAND optimizer_tests)
    set_tests_properties(
        "${optimizer_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        q8_hard_case_tests
        tests/optimizer/q8_hard_case_tests.cpp)
    target_link_libraries(
        q8_hard_case_tests
        PRIVATE
            kamerton_hip_runner
            Kamerton::CppCryptography)
    target_include_directories(
        q8_hard_case_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source")
    set(q8_hard_case_fixture
        "${kamerton_repository}/src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json")
    target_compile_definitions(q8_hard_case_tests
        PRIVATE KAMERTON_Q8_HARD_CASE_FIXTURE="${q8_hard_case_fixture}")
    kamerton_configure_test(q8_hard_case_tests)
    set(q8_hard_case_test_name
        "Should satisfy q8 moment codec contracts when 24 hard cases execute")
    add_test(NAME "${q8_hard_case_test_name}" COMMAND q8_hard_case_tests)
    set_tests_properties(
        "${q8_hard_case_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        diagnostics_tests
        tests/diagnostics/diagnostics_test_main.cpp
        ../diagnostics/tests/inspection_tests.cpp
        ../diagnostics/tests/completed_reset_tests.cpp
        tests/diagnostics/completed_reset_event_tests.cpp
        tests/diagnostics/completed_reset_snapshot_tests.cpp)
    target_link_libraries(
        diagnostics_tests
        PRIVATE
            kamerton_hip_foundation
            Kamerton::CppCryptography)
    target_include_directories(
        diagnostics_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics"
                "${CMAKE_CURRENT_SOURCE_DIR}/../diagnostics/tests")
    kamerton_configure_test(diagnostics_tests)
    set(diagnostics_test_name
        "Should satisfy diagnostics contracts when evidence and reset proofs are exercised")
    add_test(NAME "${diagnostics_test_name}" COMMAND diagnostics_tests)
    set_tests_properties(
        "${diagnostics_test_name}"
        PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    add_executable(
        runner_tests
        tests/runner/runner_test_main.cpp
        tests/runner/application_tests.cpp
        tests/runner/capability/capability_authentication_tests.cpp
        tests/runner/selftest/common_selftest_inventory_tests.cpp
        tests/runner/selftest/common_selftest_execution_tests.cpp
        tests/runner/selftest/graph_selftest_execution_tests.cpp
        tests/runner/selftest/optimizer_selftest_execution_tests.cpp
        tests/runner/selftest/private_selftest_projection_tests.cpp
        tests/runner/capability/capability_tests.cpp
        tests/runner/capability/capability_host_tests.cpp
        tests/runner/capability/capability_report_tests.cpp
        tests/runner/filesystem_tests.cpp
        tests/runner/forward/forward_sequence_admission_tests.cpp
        tests/runner/golden_configuration_process_tests.cpp
        tests/runner/device_lifecycle_host_tests.cpp
        tests/runner/request_and_dispatch_tests.cpp
        tests/runner/report_authentication_tests.cpp
        tests/runner/ordered_batch_tests.cpp
        tests/runner/producer/producer_report_tests.cpp
        tests/runner/publication_tests.cpp
        tests/runner/reset/reset_state_process_tests.cpp
        tests/runner/reset/reset_refusal_tests.cpp
        tests/runner/training/train_refusal_tests.cpp
        tests/runner/training/train_generation_records_tests.cpp
        tests/runner/training/train_sequence_admission_tests.cpp
        tests/runner/training/train_session_completion_control_tests.cpp
        tests/runner/training/train_step_refusal_tests.cpp
        tests/runner/training/state_read_budget_tests.cpp)
    add_executable(device_compute_storage_tests tests/backend/device_compute_storage_tests.cpp)
    target_sources(device_compute_storage_tests PRIVATE tests/backend/device_launch_policy_tests.cpp)
    target_link_libraries(device_compute_storage_tests PRIVATE kamerton_hip_foundation)
    target_include_directories(device_compute_storage_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source/backend")
    kamerton_configure_test(device_compute_storage_tests)
    add_test(NAME "Should preserve graph compute storage when shared dtype accessors execute" COMMAND device_compute_storage_tests)
    add_test(NAME "Should preserve GPU target admission when configure selects a device route"
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/gpu_target_selection.cmake")
    if(NOT KAMERTON_ENABLE_HIP_HARD_SEAM)
        target_sources(runner_tests PRIVATE
            tests/runner/host_only_device_route_refusal_tests.cpp)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(
            NAME "Should cache clean clang-tidy TUs by content and refuse stale or failing stamps"
            COMMAND "${CMAKE_COMMAND}"
                "-DRULES_FILE=${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/clang_tidy_rules.cmake"
                "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
                "-DNINJA_EXECUTABLE=${CMAKE_MAKE_PROGRAM}"
                "-DWORK_ROOT=${CMAKE_CURRENT_BINARY_DIR}/clang-tidy-stamp-contract"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/clang_tidy_stamp_contract.cmake")
    endif()
    target_link_libraries(
        runner_tests
        PRIVATE
            kamerton_hip_runner
            Kamerton::CppCryptography)
    target_include_directories(
        runner_tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/runner"
                "${CMAKE_CURRENT_SOURCE_DIR}/source"
                "${CMAKE_CURRENT_BINARY_DIR}")
    kamerton_configure_test(runner_tests)
    target_compile_definitions(runner_tests PRIVATE
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_CURRENT_BINARY_DIR}/runner-cases"
        KAMERTON_RUNNER_REPOSITORY="${kamerton_repository}"
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton_hip>")
    add_dependencies(runner_tests kamerton_hip)
    add_test(NAME "Should initialize ordinary branches when the executable receives current requests"
        COMMAND "${CMAKE_COMMAND}"
            "-DENGINE=$<TARGET_FILE:kamerton_hip>"
            "-DARTIFACT_ROOT=${CMAKE_CURRENT_BINARY_DIR}/runner-cases"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/runner/ordinary_init_process.cmake")
    add_test(
        NAME "Should satisfy runner contracts when requests execute and artifacts publish"
        COMMAND runner_tests)

    add_executable(
        calibrated_tolerance_host_tests
        tests/runner/runner_test_main.cpp
        tests/calibrated/calibrated_tolerance_host_tests.cpp)
    target_link_libraries(
        calibrated_tolerance_host_tests
        PRIVATE
            kamerton_hip_runner
            Kamerton::CppCryptography)
    target_include_directories(
        calibrated_tolerance_host_tests
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/calibrated"
            "${CMAKE_CURRENT_SOURCE_DIR}/source"
            "${CMAKE_CURRENT_BINARY_DIR}")
    kamerton_configure_test(calibrated_tolerance_host_tests)
    target_compile_definitions(
        calibrated_tolerance_host_tests
        PRIVATE
            KAMERTON_RUNNER_REPOSITORY="${kamerton_repository}")
    add_test(
        NAME "Should authenticate and enforce TOL-001 calibrated comparison contracts when all six BF16 scenarios are checked"
        COMMAND calibrated_tolerance_host_tests)
    set_tests_properties(
        "Should authenticate and enforce TOL-001 calibrated comparison contracts when all six BF16 scenarios are checked"
        PROPERTIES TIMEOUT 300)

    if(KAMERTON_ENABLE_HIP_HARD_SEAM)
        target_compile_definitions(runner_tests PRIVATE KAMERTON_HAS_HIP_DEVICE=1)
        add_executable(
            runner_device_tests
            tests/runner/runner_test_main.cpp
            tests/runner/activation_cache_process_tests.cpp
            tests/runner/apply_optimizer/apply_optimizer_continuation_tests.cpp
            tests/runner/apply_optimizer/apply_optimizer_process_tests.cpp
            tests/runner/capability/capability_process_tests.cpp
            tests/runner/forward/forward_output_process_tests.cpp
            tests/runner/forward/forward_process_tests.cpp
            tests/runner/forward/forward_sequence_device_tests.cpp
            tests/runner/gpu/gpu_backward_process_tests.cpp
            tests/runner/gpu/gpu_capability_native_tests.cpp
            tests/runner/gpu/gpu_device_discovery_failure_tests.cpp
            tests/runner/gpu/gpu_reset_state_tests.cpp
            tests/runner/gpu/gpu_train_atomicity_tests.cpp
            tests/runner/gpu/gpu_train_step_route_tests.cpp
            tests/runner/gpu/gpu_train_transfer_tests.cpp
            tests/runner/gradient_snapshot_admission_tests.cpp
            tests/runner/producer/producer_refusal_class_tests.cpp
            tests/runner/reset/reset_device_staging_tests.cpp
            tests/runner/reset/reset_process_tests.cpp
            tests/runner/reset/reset_state_device_process_tests.cpp
            tests/runner/selftest/selftest_device_execution_tests.cpp
            tests/runner/state_consumer_lifecycle_tests.cpp
            tests/runner/training/train_device_refusal_and_records_tests.cpp
            tests/runner/training/train_process_tests.cpp
            tests/runner/training/train_sequence_device_tests.cpp
            tests/runner/training/train_step_continuation_tests.cpp
            tests/runner/training/train_step_process_tests.cpp
            tests/runner/training/training_lineage_tests.cpp)
        target_link_libraries(
            runner_device_tests
            PRIVATE
                kamerton_hip_runner
                Kamerton::CppCryptography
                hip::host)
        target_link_options(
            runner_device_tests PRIVATE "LINKER:--wrap=hipGetDeviceCount")
        target_include_directories(
            runner_device_tests
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/runner"
                    "${CMAKE_CURRENT_SOURCE_DIR}/source"
                    "${CMAKE_CURRENT_BINARY_DIR}")
        kamerton_configure_test(runner_device_tests)
        target_compile_definitions(
            runner_device_tests
            PRIVATE
                KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_CURRENT_BINARY_DIR}/runner-cases"
                KAMERTON_RUNNER_REPOSITORY="${kamerton_repository}"
                KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton_hip>"
                KAMERTON_HAS_HIP_DEVICE=1)
        add_dependencies(runner_device_tests kamerton_hip)
        add_test(
            NAME "Should satisfy device runner contracts when HIP requests execute and artifacts publish"
            COMMAND runner_device_tests)
        add_executable(
            hip_device_hard_seam_tests
            tests/backend/bf16/hip_bf16_dtype_conversion_tests.cpp
            tests/backend/bf16/hip_bf16_provider_tests.cpp
            tests/backend/bf16/hip_bf16_matrix_tests.cpp
            tests/backend/bf16/hip_blaslt_problem_key_tests.cpp
            tests/backend/hip_dtype_conversion_tests.cpp
            tests/backend/hip_device_hard_seam_tests.cpp
            tests/backend/optimizer/hip_optimizer_program_tests.cpp
            tests/backend/optimizer/hip_q8_hard_case_device.hip
            tests/backend/optimizer/hip_q8_hard_case_tests.cpp
            tests/backend/optimizer/hip_reset_program_tests.cpp
            tests/backend/optimizer/hip_optimizer_lineage_tests.cpp
            tests/backend/optimizer/hip_optimizer_route_tests.cpp
            tests/backend/optimizer/hip_optimizer_transaction_tests.cpp
            tests/backend/residual_block/hip_residual_block_backward_refusal_tests.cpp
            tests/backend/residual_block/hip_residual_block_backward_tests.cpp
            tests/backend/residual_block/hip_residual_block_forward_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_backward_refusal_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_head_and_loss_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_loss_refusal_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_output_head_refusal_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_refusal_tests.cpp
            tests/backend/residual_graph/hip_residual_graph_tests.cpp
            tests/backend/hip_resident_training_tests.cpp
            tests/backend/hip_resident_inference_tests.cpp
            tests/backend/hip_resident_preparation_tests.cpp
            tests/backend/hip_public_prediction_tests.cpp
            tests/engine/resident_prediction_public_consumer.cpp
            tests/backend/hip_graph_cache_tests.cpp
            tests/backend/mean_squared_error/hip_mean_squared_error_kernel_tests.cpp
            tests/backend/softmax_cross_entropy/hip_softmax_cross_entropy_forward_tests.cpp
            tests/backend/hip_route_evidence_tests.cpp)
        target_link_libraries(
            hip_device_hard_seam_tests
            PRIVATE
                kamerton_hip_runner
                kamerton_hip_device_hard_seam
                hip::host
                Kamerton::CppCryptography)
        target_include_directories(
            hip_device_hard_seam_tests
            PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/source"
                "${CMAKE_CURRENT_SOURCE_DIR}/source/backend"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels")
        set_target_properties(
            hip_device_hard_seam_tests PROPERTIES
                HIP_STANDARD 23
                HIP_STANDARD_REQUIRED ON)
        target_compile_options(
            hip_device_hard_seam_tests
            PRIVATE "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:SHELL:-Xarch_device -Og>")
        target_compile_definitions(
            hip_device_hard_seam_tests
            PRIVATE
                KAMERTON_EXPECTED_HIP_ARCHITECTURE="${kamerton_hip_route_target}"
                KAMERTON_Q8_HARD_CASE_FIXTURE="${q8_hard_case_fixture}")
        kamerton_configure_test(hip_device_hard_seam_tests)
        # The provider stderr assertion needs a fresh process: other hard-seam
        # cases can already have emitted the same process-scoped product line.
        add_executable(hip_product_evidence_tests
            tests/backend/bf16/hip_product_evidence_tests.cpp)
        target_link_libraries(hip_product_evidence_tests PRIVATE
            kamerton_hip_device_hard_seam hip::host)
        kamerton_configure_test(hip_product_evidence_tests)
        add_test(
            NAME "Should bound product evidence when repeated HIP products execute"
            COMMAND hip_product_evidence_tests)
        add_test(
            NAME "Should prove the HIP hard seam when ${kamerton_hip_route_target} executes physical operators"
            COMMAND hip_device_hard_seam_tests)
        add_executable(
            hip_calibrated_bf16_tests
            tests/runner/runner_test_main.cpp
            tests/calibrated/calibrated_gpu_bf16_tests.cpp)
        target_link_libraries(
            hip_calibrated_bf16_tests
            PRIVATE
                kamerton_hip_runner
                kamerton_hip_device_hard_seam
                Kamerton::CppCryptography
                hip::host)
        target_include_directories(
            hip_calibrated_bf16_tests
            PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/calibrated"
                "${CMAKE_CURRENT_SOURCE_DIR}/source"
                "${CMAKE_CURRENT_SOURCE_DIR}/source/backend"
                "${CMAKE_CURRENT_BINARY_DIR}")
        kamerton_configure_test(hip_calibrated_bf16_tests)
        target_compile_definitions(
            hip_calibrated_bf16_tests
            PRIVATE
                KAMERTON_RUNNER_REPOSITORY="${kamerton_repository}"
                KAMERTON_HAS_HIP_DEVICE=1)
        add_test(
            NAME "Should match all six BF16 stored-answer scenarios under TOL-001 when the HIP GPU route executes"
            COMMAND hip_calibrated_bf16_tests)
        add_executable(
            hip_session_completion_device_tests
            tests/runner/runner_test_main.cpp
            tests/runner/forward/forward_session_completion_device_tests.cpp)
        target_link_libraries(
            hip_session_completion_device_tests
            PRIVATE
                kamerton_hip_runner
                kamerton_hip_device_hard_seam
                Kamerton::CppCryptography
                hip::host)
        target_include_directories(
            hip_session_completion_device_tests
            PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/runner"
                "${CMAKE_CURRENT_SOURCE_DIR}/source"
                "${CMAKE_CURRENT_SOURCE_DIR}/source/backend"
                "${CMAKE_CURRENT_BINARY_DIR}")
        kamerton_configure_test(hip_session_completion_device_tests)
        target_compile_definitions(
            hip_session_completion_device_tests
            PRIVATE
                KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:kamerton_hip>"
                KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_BINARY_DIR}/session-completion-device-cases"
                KAMERTON_HAS_HIP_DEVICE=1)
        add_test(
            NAME "Should withhold HIP device session RUN ACK until shipping prediction stream completion releases"
            COMMAND hip_session_completion_device_tests)
        add_test(
            NAME "Should request no HIP hostcall buffer when cpp_hip device kernels are built"
            COMMAND "${CMAKE_COMMAND}"
                "-DEXECUTABLES=$<TARGET_FILE:kamerton_hip>,$<TARGET_FILE:runner_tests>,$<TARGET_FILE:runner_device_tests>,$<TARGET_FILE:hip_device_hard_seam_tests>,$<TARGET_FILE:hip_product_evidence_tests>,$<TARGET_FILE:hip_calibrated_bf16_tests>,$<TARGET_FILE:hip_session_completion_device_tests>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/device_hostcall_census.cmake")
        set_tests_properties(
            "Should satisfy device runner contracts when HIP requests execute and artifacts publish"
            "Should bound product evidence when repeated HIP products execute"
            "Should prove the HIP hard seam when ${kamerton_hip_route_target} executes physical operators"
            "Should match all six BF16 stored-answer scenarios under TOL-001 when the HIP GPU route executes"
            "Should withhold HIP device session RUN ACK until shipping prediction stream completion releases"
            PROPERTIES LABELS "device")
        set_tests_properties(
            "Should withhold HIP device session RUN ACK until shipping prediction stream completion releases"
            PROPERTIES TIMEOUT 240)
        set_tests_properties(
            "Should match all six BF16 stored-answer scenarios under TOL-001 when the HIP GPU route executes"
            PROPERTIES TIMEOUT 600)
    endif()
endif()

# Bind only after all configured library/test targets have supplied their inputs.
set(kamerton_producer_engine cpp_hip)
set(kamerton_producer_extra_inputs
    "${CMAKE_CURRENT_SOURCE_DIR}/source/runner/producer/producer_build.hpp.in"
    "${kamerton_repository}/tests/conformance/selftest-fixtures/manifest.json")
if(BUILD_TESTING)
    kamerton_cpp_test_headers("${kamerton_repository}" test_headers)
    list(APPEND kamerton_producer_extra_inputs ${test_headers}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/runner/ordinary_init_process.cmake"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/clang_tidy_stamp_contract.cmake")
    if(KAMERTON_ENABLE_HIP_HARD_SEAM)
        list(APPEND kamerton_producer_extra_inputs
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/device_hostcall_census.cmake")
    endif()
endif()
kamerton_cpp_producer_metadata("${kamerton_repository}"
    ${kamerton_producer_extra_inputs})
configure_file(source/runner/producer/producer_build.hpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/producer_build.hpp" @ONLY)
