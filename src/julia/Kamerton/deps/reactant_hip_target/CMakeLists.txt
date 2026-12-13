cmake_minimum_required(VERSION 3.25)
# Host-only observation bridge: no HIP language, kernel compilation or runtime probe.
# Validate the original request before project() reads a toolchain that canonicalizes ENV.
string(ASCII 11 12 kamerton_preload_separators) # vertical tab and form feed, also whitespace
if(DEFINED ENV{ROCM_PATH})
    set(kamerton_requested_sdk "$ENV{ROCM_PATH}")
else()
    set(kamerton_requested_sdk "/opt/rocm")
endif()
if(kamerton_requested_sdk STREQUAL "" OR NOT IS_ABSOLUTE "${kamerton_requested_sdk}" OR
   kamerton_requested_sdk MATCHES "[;:\n\r\t ${kamerton_preload_separators}]" OR NOT IS_DIRECTORY "${kamerton_requested_sdk}")
    message(FATAL_ERROR "ROCM_PATH must name an existing SDK representable in LD_PRELOAD; no fallback")
endif()
file(REAL_PATH "${kamerton_requested_sdk}" kamerton_selected_sdk)
if(kamerton_selected_sdk MATCHES "[;:\n\r\t ${kamerton_preload_separators}]")
    message(FATAL_ERROR "The canonical ROCM_PATH cannot be represented in LD_PRELOAD")
endif()
if(DEFINED KAMERTON_ROCM_ROOT AND NOT KAMERTON_ROCM_ROOT STREQUAL kamerton_selected_sdk)
    message(FATAL_ERROR "The cached SDK differs from ROCM_PATH; configure with --fresh")
endif()
set(KAMERTON_ROCM_ROOT "${kamerton_selected_sdk}" CACHE INTERNAL "Selected canonical ROCm SDK")
if(DEFINED KAMERTON_CLANG_TIDY)
    file(REAL_PATH "${KAMERTON_CLANG_TIDY}" kamerton_current_tidy)
    file(REAL_PATH "${kamerton_selected_sdk}/lib/llvm/bin/clang-tidy" kamerton_expected_tidy)
    if(NOT kamerton_current_tidy STREQUAL kamerton_expected_tidy)
        message(FATAL_ERROR "The cached clang-tidy differs from ROCM_PATH; configure with --fresh")
    endif()
endif()
project(kamerton_reactant_hip_target LANGUAGES CXX)
find_path(HIP_INCLUDE_DIRECTORY hip/hip_runtime_api.h
    PATHS "${kamerton_selected_sdk}/include" REQUIRED NO_DEFAULT_PATH)
file(REAL_PATH "${HIP_INCLUDE_DIRECTORY}/hip/hip_runtime_api.h" kamerton_selected_header)
file(REAL_PATH "${kamerton_selected_sdk}/include/hip/hip_runtime_api.h" kamerton_expected_header)
cmake_path(IS_PREFIX kamerton_selected_sdk "${kamerton_selected_header}" NORMALIZE kamerton_header_contained)
if(NOT EXISTS "${kamerton_selected_header}" OR NOT kamerton_header_contained OR
   NOT kamerton_selected_header STREQUAL kamerton_expected_header)
    message(FATAL_ERROR "The cached HIP headers differ from ROCM_PATH; configure with --fresh")
endif()
foreach(kamerton_tool IN ITEMS clang++ clang-tidy)
    file(REAL_PATH "${kamerton_selected_sdk}/lib/llvm/bin/${kamerton_tool}" kamerton_resolved_tool)
    cmake_path(IS_PREFIX kamerton_selected_sdk "${kamerton_resolved_tool}" NORMALIZE kamerton_tool_contained)
    if(NOT EXISTS "${kamerton_resolved_tool}" OR NOT kamerton_tool_contained)
        message(FATAL_ERROR "The selected ${kamerton_tool} is absent or escapes ROCM_PATH")
    endif()
endforeach()
file(REAL_PATH "${CMAKE_CXX_COMPILER}" kamerton_current_compiler)
file(REAL_PATH "${kamerton_selected_sdk}/lib/llvm/bin/clang++" kamerton_expected_compiler)
if(NOT kamerton_current_compiler STREQUAL kamerton_expected_compiler)
    message(FATAL_ERROR "The C++ compiler differs from ROCM_PATH; use the registered toolchain")
endif()
set(KAMERTON_CLANG_TIDY "${kamerton_selected_sdk}/lib/llvm/bin/clang-tidy"
    CACHE FILEPATH "Pinned SDK clang-tidy")
add_library(kamerton_reactant_hip_target SHARED target.cpp)
target_compile_features(kamerton_reactant_hip_target PRIVATE cxx_std_17)
target_compile_definitions(kamerton_reactant_hip_target PRIVATE __HIP_PLATFORM_AMD__)
target_compile_options(kamerton_reactant_hip_target PRIVATE -Wall -Wextra -Werror)
target_include_directories(kamerton_reactant_hip_target PRIVATE "${HIP_INCLUDE_DIRECTORY}")
target_link_libraries(kamerton_reactant_hip_target PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(kamerton_reactant_hip_target PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)

# The ordinary registered lint uses the same selected SDK and compile database as this bridge.
add_custom_target(reactant_hip_target_tidy
    COMMAND "${KAMERTON_CLANG_TIDY}"
        "--config-file=${CMAKE_CURRENT_SOURCE_DIR}/../../../../cpp/.clang-tidy"
        "--header-filter=.*/src/julia/Kamerton/deps/reactant_hip_target/.*"
        -p "${CMAKE_BINARY_DIR}" --quiet "${CMAKE_CURRENT_SOURCE_DIR}/target.cpp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VERBATIM)

# Same opt-in switch as the existing native C++ LLVM coverage build. This target
# remains Reactant-owned; enabling it does not enroll it in the C++ family census.
option(KAMERTON_ENABLE_CXX_COVERAGE
    "Instrument the Reactant observation bridge with LLVM source-based coverage"
    OFF)
if(KAMERTON_ENABLE_CXX_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "Reactant bridge coverage requires Clang source-based coverage")
    endif()
    set(KAMERTON_CXX_COVERAGE_PROFILE_PATTERN
        "${CMAKE_BINARY_DIR}/../coverage/julia-reactant-bridge/profiles/%p-%m.profraw"
        CACHE STRING "LLVM raw-profile path pattern for the Reactant-owned bridge")
    target_compile_options(kamerton_reactant_hip_target PRIVATE
        "-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}"
        -fcoverage-mapping)
    target_link_options(kamerton_reactant_hip_target PRIVATE
        "-fprofile-instr-generate=${KAMERTON_CXX_COVERAGE_PROFILE_PATTERN}")
endif()
