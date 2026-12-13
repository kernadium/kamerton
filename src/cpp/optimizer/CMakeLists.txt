if(TARGET kamerton_cpp_optimizer_representation)
    return()
endif()

if(NOT TARGET Kamerton::CppConfiguration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-configuration")
endif()
if(NOT TARGET Kamerton::CppContracts)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../contracts"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-contracts")
endif()
if(NOT TARGET Kamerton::CppTensorPackSerialization)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-tensorpack")
endif()

add_library(kamerton_cpp_optimizer_representation STATIC)
add_library(
    Kamerton::CppOptimizerRepresentation
    ALIAS kamerton_cpp_optimizer_representation)
target_sources(
    kamerton_cpp_optimizer_representation
    PRIVATE
        source/artifact_cursor.cpp
        source/neuron_reset_artifact.cpp
        source/neuron_reset_event_decoder.cpp
        source/neuron_reset_ledger.cpp
        source/neuron_reset_material.cpp
        source/optimizer_layout.cpp)
target_include_directories(
    kamerton_cpp_optimizer_representation
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(
    kamerton_cpp_optimizer_representation PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_optimizer_representation
    PUBLIC
        Kamerton::CppConfiguration
        Kamerton::CppContracts
        Kamerton::CppTensorPackSerialization)
set_target_properties(
    kamerton_cpp_optimizer_representation
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
