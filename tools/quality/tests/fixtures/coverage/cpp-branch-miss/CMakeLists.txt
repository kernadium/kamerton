cmake_minimum_required(VERSION 3.28)
project(kamerton_cpp_branch_probe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The same instrumentation the C++ row compiles into cpp_hip: a raw profile per process,
# written beside the build tree, for C++ translation units only.
set(probe_profile "${CMAKE_BINARY_DIR}/../profiles/%p-%m.profraw")
add_executable(branch_probe probe.cpp)
target_compile_options(
    branch_probe PRIVATE "-fprofile-instr-generate=${probe_profile}" "-fcoverage-mapping")
target_link_options(branch_probe PRIVATE "-fprofile-instr-generate=${probe_profile}")

enable_testing()
add_test(NAME branch_probe COMMAND branch_probe)
