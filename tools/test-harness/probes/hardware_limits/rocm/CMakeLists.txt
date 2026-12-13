cmake_minimum_required(VERSION 3.28)

project(kamerton_diagnostic_rocm_roof_probe VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include("../cmake/strict_gates.cmake")

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/cryptography"
                 "${CMAKE_CURRENT_BINARY_DIR}/cryptography")

include(CTest)
add_subdirectory("../common" "${CMAKE_CURRENT_BINARY_DIR}/publication")

option(ROOF_PROBE_BUILD_GPU "Build the ROCm + rocBLAS measurement executable" ON)


hardware_limits_strict_gates()

add_library(
  roof_probe_support STATIC
  src/atomic_file.cpp
  src/command_line.cpp
  src/evidence_bundle.cpp
  src/execution_binding.cpp
  src/full_output.cpp
  src/report_writer.cpp
  src/statistics.cpp)
target_include_directories(roof_probe_support PUBLIC include)
target_link_libraries(roof_probe_support PUBLIC Kamerton::CppCryptography hardware_limits_publication)
enable_project_warnings(roof_probe_support)

if(ROOF_PROBE_BUILD_GPU)
  find_package(hip CONFIG REQUIRED)
  find_package(rocblas CONFIG REQUIRED)

  add_library(
    roof_probe_gpu STATIC
    src/errors.cpp
    src/gpu_resources.cpp
    src/identity.cpp
    src/measure_bandwidth.cpp
    src/measure_compute.cpp)
  target_include_directories(roof_probe_gpu PUBLIC include)
  target_compile_definitions(roof_probe_gpu PRIVATE
    KAMERTON_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    KAMERTON_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    KAMERTON_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
  target_link_libraries(roof_probe_gpu PUBLIC roof_probe_support hip::host roc::rocblas ${CMAKE_DL_LIBS})
  enable_project_warnings(roof_probe_gpu)

  add_executable(rocm-roof-probe src/main.cpp)
  target_link_libraries(rocm-roof-probe PRIVATE roof_probe_gpu)
  enable_project_warnings(rocm-roof-probe)
endif()
if(BUILD_TESTING)
  if(ROOF_PROBE_BUILD_GPU)
    add_test(NAME roof-probe-help
      COMMAND "${CMAKE_COMMAND}" "-DROOF_PROBE=$<TARGET_FILE:rocm-roof-probe>"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/require_help.cmake")
    hardware_limits_test_profile(roof-probe-help)
    add_test(NAME roof-probe-help-failure-control
      COMMAND "${CMAKE_COMMAND}"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/help_failure_control.cmake")
    hardware_limits_test_profile(roof-probe-help-failure-control)
    add_executable(roof-probe-gpu-error-tests src/errors.cpp tests/gpu_error_tests.cpp)
    target_include_directories(roof-probe-gpu-error-tests SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/test/vendor")
    target_link_libraries(roof-probe-gpu-error-tests PRIVATE roof_probe_support hip::host roc::rocblas)
    enable_project_warnings(roof-probe-gpu-error-tests)
    add_test(NAME roof-probe-gpu-error-tests COMMAND roof-probe-gpu-error-tests)
    hardware_limits_test_profile(roof-probe-gpu-error-tests)
  endif()
  add_executable(roof-probe-host-tests tests/host_tests.cpp tests/mechanics_tests.cpp)
  target_include_directories(roof-probe-host-tests SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/test/vendor")
  target_link_libraries(roof-probe-host-tests PRIVATE roof_probe_support)
  enable_project_warnings(roof-probe-host-tests)
  add_test(NAME roof-probe-host-tests COMMAND roof-probe-host-tests)
  hardware_limits_test_profile(roof-probe-host-tests)
  add_executable(roof-probe-full-output-tests tests/full_output_tests.cpp)
  target_include_directories(roof-probe-full-output-tests SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../src/cpp/test/vendor")
  target_link_libraries(roof-probe-full-output-tests PRIVATE roof_probe_support)
  enable_project_warnings(roof-probe-full-output-tests)
  add_test(NAME roof-probe-full-output-tests COMMAND roof-probe-full-output-tests)
  hardware_limits_test_profile(roof-probe-full-output-tests)
  # Same admitted vendored-Doctest compiler compatibility as src/cpp/hip:
  # Clang's ciso646 warning and __COUNTER__ expansion are vendor mechanisms.
  # Production targets retain every strict warning above.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(roof_probe_test_targets roof-probe-host-tests roof-probe-full-output-tests)
    if(ROOF_PROBE_BUILD_GPU)
      list(APPEND roof_probe_test_targets roof-probe-gpu-error-tests)
    endif()
    foreach(target ${roof_probe_test_targets})
      target_compile_options(${target} PRIVATE -Wno-c2y-extensions -Wno-cpp)
    endforeach()
  endif()
endif()

include("../cmake/source_inputs.cmake")
if(ROOF_PROBE_BUILD_GPU)
  set(native_gpu "on")
else()
  set(native_gpu "off")
endif()
if(BUILD_TESTING)
  hardware_limits_source_inputs("rocm-gpu-${native_gpu}-tests-on")
else()
  hardware_limits_source_inputs("rocm-gpu-${native_gpu}-tests-off")
endif()
