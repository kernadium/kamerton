if(TARGET kamerton_cpp_contracts)
    return()
endif()

if(NOT TARGET Kamerton::CppConfiguration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-configuration")
endif()

add_library(kamerton_cpp_contracts STATIC)
add_library(Kamerton::CppContracts ALIAS kamerton_cpp_contracts)
# The owning native configure supplies this build's declared semantic subset
# after its complete target input list exists; the neutral values have one owner.
target_sources(
    kamerton_cpp_contracts
    PRIVATE
        source/element_data_type.cpp
        source/protocol/content_identity.cpp
        source/protocol/consumed_versions.cpp
        source/protocol/forward_sequence.cpp
        source/protocol/train_sequence.cpp
        source/protocol/common_selftest_input.cpp
        source/protocol/graph_selftest_input.cpp
        source/protocol/optimizer_selftest_input.cpp
        source/protocol/protocol_json_canonicalization.cpp
        source/protocol/protocol_json_parser.cpp
        source/protocol/request.cpp
        source/protocol/request_schema.cpp
        source/protocol/selftest_inventory.cpp
        source/protocol/training_state_residency.cpp
        source/protocol/tolerance_result.cpp
        source/training_transaction.cpp
        source/tensor_view_descriptor.cpp)
target_include_directories(
    kamerton_cpp_contracts
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_contracts PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_contracts
    PUBLIC Kamerton::CppConfiguration
    PRIVATE Kamerton::CppCryptography)
set_target_properties(
    kamerton_cpp_contracts
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(cpp_protocol_contract_tests
        tests/protocol_test_main.cpp
        tests/protocol_records_tests.cpp
        tests/protocol_json_parser_tests.cpp
        tests/request_schema_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE tests/forward_sequence_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE tests/train_sequence_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE tests/tolerance_result_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE tests/consumed_versions_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE tests/generation_identity_tests.cpp)
    target_sources(cpp_protocol_contract_tests PRIVATE
        tests/report_binding_tests.cpp
        ../test/shared_byte_identity_tests.cpp)
    target_include_directories(cpp_protocol_contract_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../test/include")
    target_link_libraries(cpp_protocol_contract_tests PRIVATE
        Kamerton::CppContracts
        Kamerton::CppCryptography)
    target_compile_definitions(cpp_protocol_contract_tests PRIVATE
        KAMERTON_SELFTEST_INVENTORY_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/conformance/selftest-fixtures/manifest.json")
    add_test(NAME "Should admit shared protocol records when the backend-free family owner executes"
        COMMAND cpp_protocol_contract_tests)
endif()
