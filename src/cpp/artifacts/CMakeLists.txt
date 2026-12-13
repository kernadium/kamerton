if(TARGET kamerton_cpp_artifacts)
    return()
endif()

if(NOT TARGET Kamerton::CppConfiguration)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_CURRENT_BINARY_DIR}/configuration")
endif()
if(NOT TARGET Kamerton::CppContracts)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../contracts"
        "${CMAKE_CURRENT_BINARY_DIR}/contracts")
endif()
if(NOT TARGET Kamerton::CppCryptography)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_CURRENT_BINARY_DIR}/cryptography")
endif()
if(NOT TARGET Kamerton::CppTensorPackSerialization)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../tensorpack"
        "${CMAKE_CURRENT_BINARY_DIR}/tensorpack")
endif()

add_library(kamerton_cpp_artifacts STATIC
    source/publication.cpp source/filesystem.cpp source/host_memory_limit.cpp
    source/producer_identity.cpp
    source/selftest_catalog.cpp source/selftest_fixture.cpp
    source/selftest_binding.cpp source/selftest_identity.cpp
    source/selftest_report.cpp)
add_library(Kamerton::CppArtifacts ALIAS kamerton_cpp_artifacts)
target_include_directories(kamerton_cpp_artifacts PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(kamerton_cpp_artifacts PUBLIC Kamerton::CppContracts
    Kamerton::CppTensorPackSerialization
    PRIVATE Kamerton::CppConfiguration Kamerton::CppCryptography)
target_compile_features(kamerton_cpp_artifacts PUBLIC cxx_std_26)
set_target_properties(kamerton_cpp_artifacts PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
include("${CMAKE_CURRENT_SOURCE_DIR}/../configuration/cmake/strict_warnings.cmake")
kamerton_apply_strict_warning_flags(kamerton_cpp_artifacts)
