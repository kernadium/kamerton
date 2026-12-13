# Existing C++ strict policy, applied to this diagnostic unit without engine registration.
set(HARDWARE_LIMITS_UNIT_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
get_filename_component(HARDWARE_LIMITS_UNIT_ROOT "${HARDWARE_LIMITS_UNIT_ROOT}" ABSOLUTE)
get_filename_component(HARDWARE_LIMITS_REPOSITORY "${HARDWARE_LIMITS_UNIT_ROOT}/../../../.." ABSOLUTE)
# These targets contain no named modules. Keep the standalone tidy compilation
# database usable before a build has generated any module response files.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
option(ROOF_PROBE_ENABLE_COVERAGE "Instrument HOST C++ tests with LLVM source coverage" OFF)
if(ROOF_PROBE_ENABLE_COVERAGE)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "Diagnostic HOST coverage requires the admitted Clang toolchain")
  endif()
  add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
  add_link_options(-fprofile-instr-generate)
endif()

function(enable_project_warnings target_name)
  target_compile_options(
    ${target_name}
    PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Wconversion
      -Wsign-conversion
      -Wshadow
      -Wformat=2
      -Wnull-dereference
      -Wdouble-promotion
      -Wold-style-cast
      -Wnon-virtual-dtor
      -Woverloaded-virtual
      -Werror)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(
      ${target_name}
      PRIVATE
        -Wunused-member-function
        -Wunused-template
        -Wunneeded-internal-declaration)
  endif()
endfunction()

function(_hardware_limits_canonical_rocm_dir raw_path out_var)
  if(raw_path STREQUAL "" OR
     NOT IS_ABSOLUTE "${raw_path}" OR
     raw_path MATCHES "[;\n\r]" OR
     NOT IS_DIRECTORY "${raw_path}")
    message(FATAL_ERROR "ROCM_PATH must name an existing absolute SDK directory; no fallback is used")
  endif()
  file(REAL_PATH "${raw_path}" canonical_dir)
  set(${out_var} "${canonical_dir}" PARENT_SCOPE)
endfunction()

function(hardware_limits_strict_gates)
  # The ordinary validation row pins the selected ROCm LLVM SDK even when a separate
  # production CPU acquisition is built by GNU/libgomp.
  if(DEFINED KAMERTON_ROCM_ROOT)
    _hardware_limits_canonical_rocm_dir("${KAMERTON_ROCM_ROOT}" hardware_limits_rocm_root)
    if(DEFINED ENV{ROCM_PATH})
      _hardware_limits_canonical_rocm_dir("$ENV{ROCM_PATH}" hardware_limits_env_rocm_root)
      if(NOT hardware_limits_rocm_root STREQUAL hardware_limits_env_rocm_root)
        message(FATAL_ERROR "ROCM_PATH differs from the cached SDK; configure with --fresh")
      endif()
    endif()
  elseif(DEFINED ENV{ROCM_PATH})
    _hardware_limits_canonical_rocm_dir("$ENV{ROCM_PATH}" hardware_limits_rocm_root)
  else()
    _hardware_limits_canonical_rocm_dir("/opt/rocm" hardware_limits_rocm_root)
  endif()
  set(compiler_directory "${hardware_limits_rocm_root}/lib/llvm/bin")
  unset(HARDWARE_LIMITS_CLANG_FORMAT)
  unset(HARDWARE_LIMITS_CLANG_FORMAT CACHE)
  unset(HARDWARE_LIMITS_CLANG_TIDY)
  unset(HARDWARE_LIMITS_CLANG_TIDY CACHE)
  find_program(HARDWARE_LIMITS_CLANG_FORMAT clang-format HINTS "/usr/bin" NO_CACHE NO_DEFAULT_PATH REQUIRED)
  find_program(HARDWARE_LIMITS_CLANG_TIDY clang-tidy HINTS "${compiler_directory}" NO_CACHE NO_DEFAULT_PATH REQUIRED)
  if(NOT HARDWARE_LIMITS_CLANG_FORMAT STREQUAL "/usr/bin/clang-format" OR
     NOT HARDWARE_LIMITS_CLANG_TIDY STREQUAL "${compiler_directory}/clang-tidy")
    message(FATAL_ERROR "Diagnostic strict tool differs from the pinned host")
  endif()
  file(REAL_PATH "${HARDWARE_LIMITS_CLANG_TIDY}" hardware_limits_resolved_tidy)
  cmake_path(IS_PREFIX hardware_limits_rocm_root "${hardware_limits_resolved_tidy}"
             NORMALIZE hardware_limits_tidy_contained)
  if(NOT hardware_limits_tidy_contained)
    message(FATAL_ERROR "The selected SDK clang-tidy escapes ROCM_PATH")
  endif()
  execute_process(COMMAND "${HARDWARE_LIMITS_CLANG_FORMAT}" --version
    OUTPUT_VARIABLE format_version COMMAND_ERROR_IS_FATAL ANY)
  if(NOT format_version MATCHES "clang-format version 23\\.1\\.6([ \\n]|$)")
    message(FATAL_ERROR "Diagnostic formatting requires the existing clang-format 23.1.6 host")
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    execute_process(COMMAND "${HARDWARE_LIMITS_CLANG_TIDY}" --version
      OUTPUT_VARIABLE tidy_version COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "LLVM version ([0-9]+)\\." tidy_match "${tidy_version}")
    set(tidy_major "${CMAKE_MATCH_1}")
    string(REGEX MATCH "^[0-9]+" compiler_major "${CMAKE_CXX_COMPILER_VERSION}")
    if(NOT tidy_major STREQUAL compiler_major)
      message(FATAL_ERROR "Diagnostic clang-tidy and compiler LLVM versions must match")
    endif()
  endif()
  set(format_patterns)
  # Same complete C/C++ source suffix census as the architecture/ownership gates.
  foreach(suffix cpp cc cxx c hip hpp h hxx hh)
    foreach(directory include src tests)
      list(APPEND format_patterns "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/*.${suffix}")
    endforeach()
    list(APPEND common_patterns "${HARDWARE_LIMITS_UNIT_ROOT}/common/*.${suffix}")
  endforeach()
  file(GLOB_RECURSE own_sources CONFIGURE_DEPENDS ${format_patterns})
  file(GLOB common_sources CONFIGURE_DEPENDS ${common_patterns})
  set(format_sources ${own_sources} ${common_sources})
  add_custom_target(hardware_limits_format_check
    COMMAND "${HARDWARE_LIMITS_CLANG_FORMAT}" --dry-run --Werror
      "--style=file:${HARDWARE_LIMITS_REPOSITORY}/src/cpp/.clang-format" ${format_sources}
    VERBATIM)
  file(GLOB_RECURSE translation_units CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
  file(GLOB common_translation_units CONFIGURE_DEPENDS "${HARDWARE_LIMITS_UNIT_ROOT}/common/*.cpp")
  list(APPEND translation_units ${common_translation_units})
  add_custom_target(hardware_limits_tidy_check
    COMMAND "${HARDWARE_LIMITS_CLANG_TIDY}"
      "--config-file=${HARDWARE_LIMITS_REPOSITORY}/src/cpp/.clang-tidy"
      "--header-filter=${HARDWARE_LIMITS_UNIT_ROOT}/.*"
      -p "${CMAKE_CURRENT_BINARY_DIR}" --quiet ${translation_units}
    VERBATIM)
endfunction()

function(hardware_limits_test_profile test_name)
  if(ROOF_PROBE_ENABLE_COVERAGE)
    set(profile_directory "${HARDWARE_LIMITS_REPOSITORY}/build/coverage/cpp/profiles")
    file(MAKE_DIRECTORY "${profile_directory}")
    set_tests_properties(${test_name} PROPERTIES
      ENVIRONMENT "LLVM_PROFILE_FILE=${profile_directory}/${test_name}-%p-%m.profraw")
  endif()
endfunction()
