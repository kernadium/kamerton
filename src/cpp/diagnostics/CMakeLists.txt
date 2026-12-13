if(TARGET kamerton_cpp_diagnostics)
    return()
endif()

if(NOT TARGET Kamerton::CppConfiguration)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../configuration"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-configuration")
endif()
if(NOT TARGET Kamerton::CppCryptography)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../cryptography"
        "${CMAKE_BINARY_DIR}/kamerton-cpp-cryptography")
endif()

add_library(kamerton_cpp_diagnostics STATIC)
add_library(Kamerton::CppDiagnostics ALIAS kamerton_cpp_diagnostics)
target_sources(
    kamerton_cpp_diagnostics
    PRIVATE
        source/completed_reset.cpp
        source/completed_reset_cohort_postconditions.cpp
        source/completed_reset_event_authentication.cpp
        source/completed_reset_material.cpp
        source/completed_reset_optimizer_postconditions.cpp
        source/completed_reset_parameter_postconditions.cpp
        source/completed_reset_primitives.cpp
        source/completed_reset_snapshot_authentication.cpp
        source/completed_reset_types.cpp
        source/error.cpp
        source/inspection.cpp
        source/inspection_evaluation.cpp
        source/inspection_identity.cpp
        source/inspection_layer_formulas.cpp
        source/inspection_neuron_formulas.cpp
        source/inspection_reductions.cpp
        source/inspection_registry.cpp
        source/inspection_types.cpp
        source/inspection_update.cpp
        source/inspection_weight_formulas.cpp
        source/reset_plan.cpp
        source/snapshot_types.cpp)
target_include_directories(
    kamerton_cpp_diagnostics
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(kamerton_cpp_diagnostics PUBLIC cxx_std_26)
target_link_libraries(
    kamerton_cpp_diagnostics
    PUBLIC Kamerton::CppConfiguration
    PRIVATE Kamerton::CppCryptography)
set_target_properties(
    kamerton_cpp_diagnostics
    PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
