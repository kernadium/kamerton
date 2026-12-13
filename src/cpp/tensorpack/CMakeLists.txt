if(TARGET kamerton_cpp_tensorpack_serialization)
    return()
endif()

if(NOT TARGET kamerton_cpp_configuration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-configuration")
endif()

if(NOT TARGET kamerton_cpp_cryptography)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-cryptography")
endif()

if(NOT TARGET kamerton_cpp_dtypes)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../dtypes"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-dtypes")
endif()

add_library(kamerton_cpp_tensorpack_serialization STATIC)
add_library(
    Kamerton::CppTensorPackSerialization
    ALIAS kamerton_cpp_tensorpack_serialization)
target_sources(
    kamerton_cpp_tensorpack_serialization
    PRIVATE
        source/record_inventory.cpp
        source/serialization.cpp
        source/tensor_record.cpp
        source/tensorpack_codec.cpp
        source/tensorpack_hash.cpp
        source/tensorpack_reader.cpp)
target_include_directories(
    kamerton_cpp_tensorpack_serialization
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(
    kamerton_cpp_tensorpack_serialization PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_tensorpack_serialization
    PUBLIC
        Kamerton::CppDTypes
    PRIVATE
        Kamerton::CppConfiguration
        Kamerton::CppCryptography)
set_target_properties(
    kamerton_cpp_tensorpack_serialization
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
