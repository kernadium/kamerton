if(TARGET kamerton_cpp_configuration)
    return()
endif()

if(NOT TARGET Kamerton::CppCryptography)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-cryptography")
endif()

add_library(kamerton_cpp_configuration STATIC)
add_library(Kamerton::CppConfiguration ALIAS kamerton_cpp_configuration)
target_sources(
    kamerton_cpp_configuration
    PRIVATE
        include/kamerton/configuration/detail/fixed_ascii_json_cursor.hpp
        source/configuration_admission.cpp
        source/configuration_parser.cpp
        source/configuration_records.cpp
        source/configuration_serialization.cpp
        source/configuration_validation.cpp
        source/initialization_record.cpp
        source/json_value_copy.cpp
        source/optimizer_state_compatibility.cpp
        source/optimizer_descriptor_cursor.cpp
        source/optimizer_state_descriptor.cpp
        source/parameter_shape_plan.cpp
        source/semantic_versions.cpp
        source/tensor_shape.cpp)
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../../spec/assets/consumed-versions.json"
    kamerton_semantic_version_source)
file(READ "${kamerton_semantic_version_source}"
    kamerton_neutral_semantic_versions)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${kamerton_semantic_version_source}")
configure_file(source/semantic_versions_build.hpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/semantic_versions_build.hpp" @ONLY)
target_include_directories(
    kamerton_cpp_configuration
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_configuration PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_configuration
    PRIVATE Kamerton::CppCryptography)
set_target_properties(
    kamerton_cpp_configuration
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
