# Shared strict warning policy for all C++ family libraries, engines, and tests.
# Set KAMERTON_WARNINGS_AS_ERRORS=OFF only for local diagnosis; every registered
# preset and quality gate keeps warnings as errors (ON).
option(
    KAMERTON_WARNINGS_AS_ERRORS
    "Treat C++ compiler and clang-tidy warnings as errors (set OFF for diagnosis only)"
    ON)

function(kamerton_apply_strict_warning_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
        if(KAMERTON_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
        return()
    endif()
    target_compile_options(
        ${target}
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Wconversion
            -Wsign-conversion
            -Wshadow
            -Wdouble-promotion
            -Wimplicit-fallthrough
            -Wextra-semi
            -Wnon-virtual-dtor
            -Wnull-dereference
            -Wformat=2
            -Wundef)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(
            ${target}
            PRIVATE
                -Wunused-member-function
                -Wunused-template
                -Wunneeded-internal-declaration
                -Wmissing-prototypes
                -Wmissing-variable-declarations
                -Wunreachable-code-aggressive
                -Wcomma)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(
            ${target}
            PRIVATE
                -Wmissing-declarations)
    endif()
    if(KAMERTON_WARNINGS_AS_ERRORS)
        target_compile_options(${target} PRIVATE -Werror)
    endif()
endfunction()
