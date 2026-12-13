if(TARGET kamerton_cpp_random_number_generation)
    return()
endif()

if(NOT TARGET Kamerton::CppDeterminism)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../determinism"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-determinism")
endif()

add_library(kamerton_cpp_random_number_generation STATIC)
add_library(
    Kamerton::CppRandomNumberGeneration
    ALIAS kamerton_cpp_random_number_generation)
target_sources(
    kamerton_cpp_random_number_generation
    PRIVATE source/random_number_generation.cpp)
target_include_directories(
    kamerton_cpp_random_number_generation
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(
    kamerton_cpp_random_number_generation PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_random_number_generation
    PRIVATE Kamerton::CppDeterminism)
set_target_properties(
    kamerton_cpp_random_number_generation
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
