if(TARGET kamerton_cpp_runner)
    return()
endif()

if(NOT TARGET Kamerton::CppArtifacts)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../artifacts"
        "${CMAKE_CURRENT_BINARY_DIR}/artifacts")
endif()
if(NOT TARGET Kamerton::CppDeterminism)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../determinism"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-determinism")
endif()

add_library(kamerton_cpp_runner STATIC
    source/ordinary_session.cpp
    source/ordinary_session_channels.cpp
    source/ordinary_session_source.cpp
    source/ordinary_session_wire.cpp
    source/protocol_command.cpp
    source/request_validation.cpp
    source/runner_error.cpp
    source/selftest.cpp
    source/selftest_execution.cpp
    source/train_provenance.cpp
    source/train_session_cursor.cpp)
add_library(Kamerton::CppRunner ALIAS kamerton_cpp_runner)
target_include_directories(kamerton_cpp_runner PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(kamerton_cpp_runner
    PUBLIC Kamerton::CppArtifacts Kamerton::CppContracts
    PRIVATE Kamerton::CppDeterminism)
target_compile_features(kamerton_cpp_runner PUBLIC cxx_std_26)
set_target_properties(kamerton_cpp_runner PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/strict_warnings.cmake")
kamerton_apply_strict_warning_flags(kamerton_cpp_runner)

if(BUILD_TESTING)
    add_executable(cpp_shared_runner_tests
        ../test/shared_answer_placement_tests.cpp
        ../test/shared_ordinary_session_tests.cpp
        ../test/shared_ordinary_session_metadata_tests.cpp
        ../test/shared_ordinary_session_channels_tests.cpp
        ../test/shared_protocol_command_tests.cpp
        ../test/runner/shared_ordinary_session_completion_tests.cpp
        ../test/runner/shared_process_and_selftest_tests.cpp
        ../test/runner/shared_request_validation_tests.cpp
        ../test/runner/shared_train_provenance_tests.cpp
        ../test/runner/shared_train_session_cursor_tests.cpp
        ../test/shared_runner_tests.cpp
        ../test/shared_selftest_report_tests.cpp)
    target_link_libraries(cpp_shared_runner_tests PRIVATE
        Kamerton::CppRunner Kamerton::CppCryptography)
    target_include_directories(cpp_shared_runner_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_compile_features(cpp_shared_runner_tests PRIVATE cxx_std_26)
    kamerton_apply_strict_warning_flags(cpp_shared_runner_tests)
    target_compile_definitions(cpp_shared_runner_tests PRIVATE
        KAMERTON_SHARED_RUNNER_TEST_REPOSITORY="${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    add_test(NAME "Should preserve owner callbacks when shared C++ selftest rows execute"
        COMMAND cpp_shared_runner_tests)
    set_tests_properties(
        "Should preserve owner callbacks when shared C++ selftest rows execute"
        PROPERTIES TIMEOUT 300)

    add_executable(cpp_process_environment_tests
        ../test/process_environment_tests.cpp)
    target_link_libraries(cpp_process_environment_tests PRIVATE
        Kamerton::CppRunner)
    target_include_directories(cpp_process_environment_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_compile_features(cpp_process_environment_tests PRIVATE cxx_std_26)
    kamerton_apply_strict_warning_flags(cpp_process_environment_tests)
    target_compile_definitions(cpp_process_environment_tests PRIVATE
        KAMERTON_RUNNER_EXECUTABLE="$<TARGET_FILE:cpp_process_environment_tests>"
        KAMERTON_RUNNER_TEST_DIRECTORY="${CMAKE_CURRENT_BINARY_DIR}/process-environment-cases")
    add_test(NAME "Should preserve GPU-visibility masks when process tests spawn an isolated child"
        COMMAND cpp_process_environment_tests)
    set_tests_properties(
        "Should preserve GPU-visibility masks when process tests spawn an isolated child"
        PROPERTIES TIMEOUT 60)
endif()
