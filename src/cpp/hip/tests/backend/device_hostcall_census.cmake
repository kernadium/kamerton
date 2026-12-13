# Should request no HIP hostcall buffer when cpp_hip device kernels are built.
#
# A kernel whose AMDGPU metadata declares the implicit
# `hidden_hostcall_buffer` argument makes the HIP runtime start its hostcall
# listener thread at the first launch. On ROCm 10.0.0 / libamdhip64 7.15.26333,
# that listener left the runtime's exit guard spinning after the report was
# published. cpp_hip kernels use no hostcall service (device printf, assert or
# malloc); requesting the buffer only engages that runtime path. This check
# enforces the zero-hostcall precondition on built cpp_hip executables under
# the pinned toolchain.
if(NOT DEFINED EXECUTABLES)
    message(FATAL_ERROR "The hostcall census requires EXECUTABLES (comma-separated built files)")
endif()

# Finds `needle` (lowercase hex) at a byte-aligned (even) offset of `haystack`.
function(find_aligned haystack needle result)
    set(offset 0)
    set(found -1)
    string(LENGTH "${haystack}" total)
    while(offset LESS total)
        string(SUBSTRING "${haystack}" ${offset} -1 remaining)
        string(FIND "${remaining}" "${needle}" relative)
        if(relative EQUAL -1)
            break()
        endif()
        math(EXPR candidate "${offset} + ${relative}")
        math(EXPR alignment "${candidate} % 2")
        if(alignment EQUAL 0)
            set(found ${candidate})
            break()
        endif()
        math(EXPR offset "${candidate} + 1")
    endwhile()
    set(${result} ${found} PARENT_SCOPE)
endfunction()

string(HEX "amdhsa.kernels" kernel_metadata_key)
string(HEX "hidden_hostcall_buffer" hostcall_argument)
string(REPLACE "," ";" executables "${EXECUTABLES}")
set(failures "")
foreach(executable IN LISTS executables)
    # Given: one built executable that embeds the cpp_hip HIP device library.
    file(READ "${executable}" contents HEX)
    # When: its embedded code-object metadata is scanned byte-aligned.
    find_aligned("${contents}" "${kernel_metadata_key}" metadata_offset)
    find_aligned("${contents}" "${hostcall_argument}" hostcall_offset)
    # Then: kernel metadata is present (the scan can see kernels at all) and no
    # kernel declares the hostcall buffer.
    if(metadata_offset EQUAL -1)
        string(APPEND failures
            "\n${executable}: no AMDGPU kernel metadata found; the census cannot see its kernels")
    endif()
    if(NOT hostcall_offset EQUAL -1)
        math(EXPR byte_offset "${hostcall_offset} / 2")
        string(APPEND failures
            "\n${executable}: a kernel declares hidden_hostcall_buffer (byte ${byte_offset}); "
            "the HIP hostcall listener and its unacknowledged exit guard would be engaged")
    endif()
endforeach()
if(NOT failures STREQUAL "")
    message(FATAL_ERROR "HIP hostcall census failed:${failures}")
endif()
list(LENGTH executables checked)
message(STATUS "HIP hostcall census passed for ${checked} executables")
