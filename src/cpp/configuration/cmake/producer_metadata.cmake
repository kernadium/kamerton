# Metadata-only binding of the configured native build's source-owned inputs.
# Called after targets exist; system headers/toolchain/runtime retain their own identity.
function(kamerton_cpp_cache_inputs output)
    # Unlike Ninja -t inputs, this includes CMake's phony-listed interpreter inputs.
    cmake_file_api(QUERY API_VERSION 1 CMAKEFILES 1)
    # CMake's compiler detection leaves the compiler entries typed STRING; every regeneration
    # reapplies the toolchain's FILEPATH. Record the steady type, so that a regeneration during a
    # reused build does not look like a changed cache.
    foreach(language IN ITEMS CXX HIP)
        get_property(kind CACHE "CMAKE_${language}_COMPILER" PROPERTY TYPE)
        if(kind STREQUAL "STRING")
            set_property(CACHE "CMAKE_${language}_COMPILER" PROPERTY TYPE FILEPATH)
        endif()
    endforeach()
    get_cmake_property(cache_variables CACHE_VARIABLES)
    set(lines "")
    foreach(name IN LISTS cache_variables)
        get_property(kind CACHE "${name}" PROPERTY TYPE)
        get_property(value CACHE "${name}" PROPERTY VALUE)
        string(HEX "${name}" encoded_name)
        string(HEX "${kind}" encoded_kind)
        string(HEX "${value}" encoded_value)
        string(APPEND lines "${encoded_name}:${encoded_kind}:${encoded_value}\n")
    endforeach()
    file(WRITE "${output}.tmp" "${lines}")
    file(RENAME "${output}.tmp" "${output}")
endfunction()

function(kamerton_cpp_target_inputs directory repository result roots_result)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    set(inputs "")
    set(roots "")
    foreach(target IN LISTS targets)
        get_target_property(sources "${target}" SOURCES)
        get_target_property(source_directory "${target}" SOURCE_DIR)
        file(RELATIVE_PATH owner "${repository}" "${source_directory}")
        if(owner MATCHES "^(src/cpp/[^/]+)")
            list(APPEND roots "${CMAKE_MATCH_1}")
        endif()
        foreach(source IN LISTS sources)
            if(source MATCHES "^\\$<TARGET_OBJECTS:" OR source MATCHES "-NOTFOUND$")
                continue()
            endif()
            if(source MATCHES "^\\$<")
                message(FATAL_ERROR "Native source declaration cannot omit an unknown source expression: ${source}")
            endif()
            cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${source_directory}" NORMALIZE)
            if(NOT IS_DIRECTORY "${source}")
                list(APPEND inputs "${source}")
            endif()
        endforeach()
    endforeach()
    get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(child IN LISTS children)
        kamerton_cpp_target_inputs("${child}" "${repository}" child_inputs child_roots)
        list(APPEND inputs ${child_inputs})
        list(APPEND roots ${child_roots})
    endforeach()
    set(${result} "${inputs}" PARENT_SCOPE)
    list(REMOVE_DUPLICATES roots)
    list(SORT roots)
    set(${roots_result} "${roots}" PARENT_SCOPE)
endfunction()

function(kamerton_cpp_test_headers repository result)
    set(inputs
        "${repository}/src/cpp/test/include/doctest/doctest.h"
        "${repository}/src/cpp/test/vendor/doctest/doctest.h")
    file(GLOB support_headers CONFIGURE_DEPENDS "${repository}/src/cpp/test/*.hpp")
    list(APPEND inputs ${support_headers})
    set(${result} "${inputs}" PARENT_SCOPE)
endfunction()

function(kamerton_cpp_producer_metadata repository)
    find_package(Git REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    kamerton_cpp_target_inputs("${CMAKE_SOURCE_DIR}" "${repository}" inputs producer_code_roots)
    # Explicit public/internal headers belong to these configured native owners;
    # unrelated owners and generated build directories are not a source union.
    foreach(root IN LISTS producer_code_roots)
        file(GLOB_RECURSE headers CONFIGURE_DEPENDS
            "${repository}/${root}/include/*.hpp"
            "${repository}/${root}/source/*.hpp")
        if(BUILD_TESTING)
            file(GLOB_RECURSE test_headers CONFIGURE_DEPENDS
                "${repository}/${root}/tests/*.hpp")
            list(APPEND headers ${test_headers})
        endif()
        list(APPEND inputs ${headers} "${repository}/${root}/CMakeLists.txt")
    endforeach()
    list(APPEND inputs ${ARGN}
        "${repository}/src/cpp/configuration/cmake/producer_metadata.cmake"
        "${repository}/src/cpp/configuration/cmake/strict_warnings.cmake"
        "${repository}/spec/assets/consumed-versions.json"
        "${repository}/src/cpp/configuration/source/semantic_versions_build.hpp.in"
        "${repository}/src/cpp/contracts/source/protocol/consumed_versions_build.hpp.in"
        "${repository}/tools/quality/src/kamerton_quality/development/cpp_producer_metadata.py"
        "${repository}/spec/quality-gates.json"
        "${repository}/spec/cpp-package-layout.json")
    # The build-time discovery also reads Ninja's actual CMake interpreter inputs.
    list(APPEND inputs
        "${repository}/tools/test-harness/src/kamerton_smoke/cpp_source_inputs.py")
    set(relative_inputs "")
    foreach(input IN LISTS inputs)
        cmake_path(IS_PREFIX repository "${input}" NORMALIZE is_project_input)
        cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${input}" NORMALIZE is_generated_input)
        if(is_project_input AND NOT is_generated_input)
            file(RELATIVE_PATH relative "${repository}" "${input}")
            list(APPEND relative_inputs "${relative}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES relative_inputs)
    list(SORT relative_inputs)
    list(JOIN relative_inputs "\n" input_lines)
    set(input_manifest "${CMAKE_CURRENT_BINARY_DIR}/producer-input-paths.txt")
    file(WRITE "${input_manifest}" "${input_lines}\n")
    foreach(input IN LISTS relative_inputs)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${repository}/${input}")
    endforeach()
    foreach(name HEAD index)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --git-path "${name}"
            WORKING_DIRECTORY "${repository}" OUTPUT_VARIABLE identity_path
            OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        cmake_path(ABSOLUTE_PATH identity_path BASE_DIRECTORY "${repository}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${identity_path}")
    endforeach()
    kamerton_cpp_cache_inputs("${CMAKE_BINARY_DIR}/compiler-cache-inputs.txt")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONDONTWRITEBYTECODE=1"
            "PYTHONPATH=${repository}/tools/test-harness/src"
            "${Python3_EXECUTABLE}" -B
            "${repository}/tools/quality/src/kamerton_quality/development/cpp_producer_metadata.py"
            "${repository}" "${input_manifest}" "${kamerton_producer_engine}"
            "${CMAKE_BINARY_DIR}"
            "${CMAKE_SOURCE_DIR}"
            CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" "${CMAKE_CXX_FLAGS_INIT}"
            CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}" "${CMAKE_CXX_FLAGS_RELEASE_INIT}"
            CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS}" "${CMAKE_HIP_FLAGS_INIT}"
            CMAKE_HIP_FLAGS_RELEASE "${CMAKE_HIP_FLAGS_RELEASE}" "${CMAKE_HIP_FLAGS_RELEASE_INIT}"
        OUTPUT_VARIABLE metadata OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    # Include an exact configure-record marker so the completed API reply cannot
    # silently come from an older configuration with the same source/build roots.
    file(SHA256 "${CMAKE_BINARY_DIR}/compiler-configure-inputs.json" configure_digest)
    set(configure_marker "${CMAKE_BINARY_DIR}/compiler-configure-${configure_digest}.cmake")
    file(WRITE "${configure_marker}" "# exact configure custody ${configure_digest}\n")
    include("${configure_marker}")
    string(JSON kamerton_cpp_consumed_versions GET "${metadata}" versions)
    string(JSON kamerton_cpp_known_version_keys GET "${metadata}" known_version_keys)
    # Retain the configure helper's actual import closure as well as the
    # compiler scanner's own closure; neither uses a maintained module vector.
    string(JSON python_input_count LENGTH "${metadata}" python_inputs)
    if(python_input_count GREATER 0)
        math(EXPR python_input_last "${python_input_count} - 1")
        foreach(index RANGE 0 ${python_input_last})
            string(JSON relative GET "${metadata}" python_inputs ${index})
            list(APPEND relative_inputs "${relative}")
            list(APPEND inputs "${repository}/${relative}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                "${repository}/${relative}")
        endforeach()
        list(REMOVE_DUPLICATES relative_inputs)
        list(SORT relative_inputs)
        list(JOIN relative_inputs "\n" input_lines)
        file(WRITE "${input_manifest}" "${input_lines}\n")
    endif()
    get_target_property(contracts_binary_directory kamerton_cpp_contracts BINARY_DIR)
    configure_file(
        "${repository}/src/cpp/contracts/source/protocol/consumed_versions_build.hpp.in"
        "${contracts_binary_directory}/consumed_versions_build.hpp" @ONLY)
    # All build types bind actual configured inputs, not only shipping profiles.
    # Every compiled target waits for one full dependency pass per invalidation.
    # Module scans/maps are prepared from emitted recipes before this stamp;
    # their outputs publish atomically, then normal Ninja compilation proceeds.
    set(kamerton_compiler_source_header "${CMAKE_BINARY_DIR}/compiler_source_build.hpp")
    set(kamerton_compiler_source_header "${kamerton_compiler_source_header}" PARENT_SCOPE)
    if(NOT EXISTS "${kamerton_compiler_source_header}")
        file(WRITE "${kamerton_compiler_source_header}"
            "#pragma once\n#include <array>\n#include <string_view>\nnamespace kamerton::configuration::compiler_source { inline constexpr bool committed=false; inline constexpr std::string_view tree=\"\"; inline constexpr std::string_view receipt_path=\"\"; inline constexpr std::string_view receipt_sha256=\"\"; inline constexpr std::array roots{std::string_view{\"\"}}; }\n")
    endif()
    set_property(GLOBAL PROPERTY KAMERTON_CPP_METADATA_TARGETS "")
    kamerton_cpp_metadata_targets("${CMAKE_SOURCE_DIR}")
    get_property(metadata_targets GLOBAL PROPERTY KAMERTON_CPP_METADATA_TARGETS)
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/compiler-source.stamp"
        COMMAND "${CMAKE_COMMAND}" -E env "PYTHONDONTWRITEBYTECODE=1"
            "PYTHONPATH=${repository}/tools/test-harness/src"
            "${Python3_EXECUTABLE}" -B -m kamerton_smoke.cpp_source_inputs
            "${repository}" "${CMAKE_BINARY_DIR}" "${kamerton_producer_engine}"
            "${input_manifest}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_BINARY_DIR}/compiler-source.stamp"
        DEPENDS ${inputs} "${CMAKE_BINARY_DIR}/compile_commands.json" "${input_manifest}"
        DEPFILE "${CMAKE_BINARY_DIR}/compiler-source.d"
        BYPRODUCTS "${CMAKE_BINARY_DIR}/compiler-source-inputs.json"
            "${kamerton_compiler_source_header}"
        COMMENT "Discovering actual C++ compiler inputs and binding producer source"
        VERBATIM)
    add_custom_target(cpp_compiler_source_metadata
        DEPENDS "${CMAKE_BINARY_DIR}/compiler-source.stamp")
    foreach(target IN LISTS metadata_targets)
        add_dependencies("${target}" cpp_compiler_source_metadata)
    endforeach()
endfunction()

function(kamerton_cpp_metadata_targets directory)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(kind "${target}" TYPE)
        if(NOT kind STREQUAL "INTERFACE_LIBRARY" AND NOT kind STREQUAL "UTILITY")
            # Compiler-source discovery requires CMake's real emitted database,
            # including literal coverage configures that do not use presets.
            set_property(TARGET "${target}" PROPERTY EXPORT_COMPILE_COMMANDS ON)
            set_property(GLOBAL APPEND PROPERTY KAMERTON_CPP_METADATA_TARGETS "${target}")
        endif()
    endforeach()
    get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(child IN LISTS children)
        kamerton_cpp_metadata_targets("${child}")
    endforeach()
endfunction()
