if(TARGET kamerton_cpp_determinism)
    return()
endif()

add_library(kamerton_cpp_determinism STATIC)
add_library(Kamerton::CppDeterminism ALIAS kamerton_cpp_determinism)
target_sources(
    kamerton_cpp_determinism
    PRIVATE
        source/core_math_logarithm.cpp
        source/normal_sampling.cpp
        source/parameter_scale.cpp
        source/philox4x32.cpp
        source/strict_scalar_math.cpp
        source/uniform_conversion.cpp
        source/value_vectors.cpp)
target_include_directories(
    kamerton_cpp_determinism
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_determinism PUBLIC cxx_std_26)
set_target_properties(
    kamerton_cpp_determinism
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
