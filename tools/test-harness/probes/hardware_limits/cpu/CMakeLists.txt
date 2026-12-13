cmake_minimum_required(VERSION 3.28)

project(kamerton_diagnostic_cpu_roof_probe VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include("../cmake/strict_gates.cmake")

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/cryptography"
                 "${CMAKE_CURRENT_BINARY_DIR}/cryptography")

include(CTest)
add_subdirectory("../common" "${CMAKE_CURRENT_BINARY_DIR}/publication")


hardware_limits_strict_gates()

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(
  cpu_roof_probe_support STATIC
  src/atomic_file.cpp
  src/command_line.cpp
  src/evidence_bundle.cpp
  src/fitness.cpp
  src/identity.cpp
  src/measure_compute.cpp
  src/measure_bandwidth.cpp
  src/report.cpp
  src/sha256.cpp
  src/topology.cpp)
target_include_directories(cpu_roof_probe_support PUBLIC include)
target_link_libraries(cpu_roof_probe_support PUBLIC OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS}
                                                 Kamerton::CppCryptography hardware_limits_publication)
target_compile_definitions(
  cpu_roof_probe_support
  PRIVATE
    KAMERTON_PROJECT_VERSION="${PROJECT_VERSION}"
    KAMERTON_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    KAMERTON_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    KAMERTON_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")
enable_project_warnings(cpu_roof_probe_support)

add_executable(cpu-roof-probe src/main.cpp)
target_link_libraries(cpu-roof-probe PRIVATE cpu_roof_probe_support)
enable_project_warnings(cpu-roof-probe)

if(BUILD_TESTING)
  add_test(NAME cpu-roof-probe-help
    COMMAND "${CMAKE_COMMAND}"
            "-DROOF_PROBE=$<TARGET_FILE:cpu-roof-probe>"
            "-DREQUIRED_USAGE=usage: cpu-roof-probe --session ID --repository-root PATH --executable PATH --report PATH --evidence-root PATH --blas-library PATH --cpus LIST --threads N --warmup N --temperature-sensor PATH --samples N --compute-iterations N --bandwidth-iterations N --matrix-rows N --matrix-columns N --matrix-contraction N --buffer-bytes N [--operand-format fp32|bf16]"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/require_help.cmake")
  hardware_limits_test_profile(cpu-roof-probe-help)
  add_executable(cpu-roof-probe-host-tests tests/host_tests.cpp tests/runtime_tests.cpp)
  target_include_directories(cpu-roof-probe-host-tests SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/test/vendor")
  target_link_libraries(cpu-roof-probe-host-tests PRIVATE cpu_roof_probe_support)
  enable_project_warnings(cpu-roof-probe-host-tests)
  add_test(NAME cpu-roof-probe-host-tests COMMAND cpu-roof-probe-host-tests)
  hardware_limits_test_profile(cpu-roof-probe-host-tests)
  # Same admitted vendored-Doctest compatibility as the existing C++ host tests.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(cpu-roof-probe-host-tests PRIVATE -Wno-c2y-extensions -Wno-cpp)
  endif()
endif()
include("../cmake/source_inputs.cmake")
if(BUILD_TESTING)
  hardware_limits_source_inputs("cpu-tests-on")
else()
  hardware_limits_source_inputs("cpu-tests-off")
endif()
