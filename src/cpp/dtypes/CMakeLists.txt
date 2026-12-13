if(TARGET kamerton_cpp_dtypes)
    return()
endif()

if(NOT TARGET kamerton_cpp_determinism)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../determinism"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-determinism")
endif()

add_library(kamerton_cpp_dtypes STATIC)
add_library(Kamerton::CppDTypes ALIAS kamerton_cpp_dtypes)
target_sources(
    kamerton_cpp_dtypes
    PRIVATE
        source/finite_validation.cpp
        source/scalar_conversion.cpp
        source/tensor_conversion.cpp)
target_include_directories(
    kamerton_cpp_dtypes
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_dtypes PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_dtypes
    PUBLIC
        Kamerton::CppContracts
    PRIVATE
        Kamerton::CppDeterminism)
set_target_properties(
    kamerton_cpp_dtypes
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
