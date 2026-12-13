# compile_target: the one AMD GPU a C++ engine's device code is built for.
#
# The override is the cache variable named by `override` (for HIP,
# CMAKE_HIP_ARCHITECTURES). Without it, the toolchain's amdgpu-arch reports the
# GPU installed in this machine. A machine with no GPU, or with several GPU
# models, stops with the way forward: build the engine's host-only
# configuration, or name the target to cross-compile for. Detection never
# decides a capability; it only chooses what to compile for, and the result is
# recorded in the CMake cache that the build's compiler-input record captures.
#
# Sets, in the caller's scope:
#   <result>         the selected target, for example gfx1151
#   <result>_ORIGIN  "detected by amdgpu-arch" or "set by <override>"
function(kamerton_select_gpu_target result override host_only_hint)
    if(${override})
        set(selected "${${override}}")
        if(selected STREQUAL KAMERTON_DETECTED_GPU_TARGET)
            set(origin "detected by amdgpu-arch")
        else()
            set(origin "set by ${override}")
        endif()
    else()
        get_filename_component(toolchain_directory "${CMAKE_CXX_COMPILER}"
            DIRECTORY)
        find_program(KAMERTON_AMDGPU_ARCH amdgpu-arch
            HINTS "${toolchain_directory}")
        if(NOT KAMERTON_AMDGPU_ARCH)
            message(FATAL_ERROR
                "No GPU target was given and amdgpu-arch, which detects the "
                "installed AMD GPU, is not next to ${CMAKE_CXX_COMPILER}. Name "
                "the GPU with -D${override}=<target>.")
        endif()
        execute_process(
            COMMAND "${KAMERTON_AMDGPU_ARCH}"
            OUTPUT_VARIABLE detected
            RESULT_VARIABLE detection_status
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT detection_status EQUAL 0)
            message(FATAL_ERROR
                "amdgpu-arch failed (${detection_status}); GPU target detection "
                "did not complete. ${host_only_hint} Or name a GPU to compile "
                "for with -D${override}=<target>.")
        endif()
        string(REPLACE "\n" ";" detected "${detected}")
        list(REMOVE_DUPLICATES detected)
        list(LENGTH detected detected_count)
        if(detected_count EQUAL 0)
            message(FATAL_ERROR
                "No AMD GPU was detected on this machine, so the device route "
                "has no target. ${host_only_hint} Or name a GPU to compile for "
                "with -D${override}=<target>.")
        elseif(detected_count GREATER 1)
            message(FATAL_ERROR
                "This machine has several AMD GPU models (${detected}); name the "
                "one to build for with -D${override}=<target>.")
        endif()
        set(KAMERTON_DETECTED_GPU_TARGET "${detected}" CACHE INTERNAL
            "The AMD GPU amdgpu-arch detected at configure time")
        set(${override} "${detected}" CACHE STRING
            "GPU target, detected by amdgpu-arch" FORCE)
        set(selected "${detected}")
        set(origin "detected by amdgpu-arch")
    endif()
    list(LENGTH selected selected_count)
    if(NOT selected_count EQUAL 1)
        message(FATAL_ERROR
            "The device route is built for exactly one GPU target; ${override} "
            "is '${selected}'.")
    endif()
    set(${result} "${selected}" PARENT_SCOPE)
    set(${result}_ORIGIN "${origin}" PARENT_SCOPE)
endfunction()

# Stops when the selected target is not the device the engine's registered
# route identity names: a GPU needs its own registered identity before its
# device route is built.
function(kamerton_require_registered_gpu_target selected origin registered
         registry)
    if(NOT selected STREQUAL registered)
        message(FATAL_ERROR
            "The device route's registered identity names ${registered} "
            "(${registry}), but this build targets ${selected} (${origin}). A "
            "GPU needs its own registered route identity before its device "
            "route is built; until then build the host-only configuration on "
            "this machine.")
    endif()
    message(STATUS "Device route target: ${selected} (${origin})")
endfunction()
