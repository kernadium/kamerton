if(TARGET kamerton_cpp_cryptography)
    return()
endif()

add_library(kamerton_cpp_cryptography STATIC)
add_library(Kamerton::CppCryptography ALIAS kamerton_cpp_cryptography)
target_sources(
    kamerton_cpp_cryptography
    PRIVATE
        source/sha256.cpp)
target_include_directories(
    kamerton_cpp_cryptography
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_cryptography PUBLIC cxx_std_26)
set_target_properties(
    kamerton_cpp_cryptography
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
