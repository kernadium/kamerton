# Per-translation-unit parallel clang-tidy rules with content-keyed stamps.
#
# Each translation unit owns one Ninja custom command so `--parallel N` runs
# independent clang-tidy invocations concurrently. Before any TU runs, a single
# fast prepare step checks content SHA-256 digests over the clang-tidy binary,
# its version, `.clang-tidy` policy, CMake recipe scripts, project and
# include-search directory inventories, exact per-TU `compile_commands.json`
# commands and response files, source file, and every transitive header
# recorded from the passing pass. Unchanged TUs keep their `.input` file
# untouched so Ninja's `restat = 1` prunes them with zero clang-tidy
# invocations; any byte change (even with preserved mtime), newly shadowed or
# newly discoverable header, ambient compiler search-path override, or missing
# `.ok` stamp re-runs affected TUs.

function(kamerton_add_clang_tidy_target)
    cmake_parse_arguments(
        ARG
        ""
        "TARGET;CONFIG_FILE;CLANG_TIDY;CLANG_TIDY_VERSION;COMMENT;SOURCE_INVENTORY_ROOT;WARNINGS_AS_ERRORS"
        "SOURCES"
        ${ARGN})

    if(NOT ARG_TARGET)
        message(FATAL_ERROR "kamerton_add_clang_tidy_target requires TARGET")
    endif()
    if(NOT ARG_CONFIG_FILE)
        message(FATAL_ERROR "kamerton_add_clang_tidy_target requires CONFIG_FILE")
    endif()
    if(NOT ARG_CLANG_TIDY)
        message(FATAL_ERROR "kamerton_add_clang_tidy_target requires CLANG_TIDY")
    endif()
    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "kamerton_add_clang_tidy_target requires non-empty SOURCES")
    endif()

    set(rules_file "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/clang_tidy_rules.cmake")
    set(stamp_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/clang_tidy_stamp.cmake")
    cmake_path(
        ABSOLUTE_PATH ARG_CONFIG_FILE
        BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        NORMALIZE
        OUTPUT_VARIABLE config_abs)
    cmake_path(ABSOLUTE_PATH rules_file NORMALIZE OUTPUT_VARIABLE rules_abs)
    cmake_path(ABSOLUTE_PATH stamp_script NORMALIZE OUTPUT_VARIABLE stamp_script_abs)

    if(ARG_SOURCE_INVENTORY_ROOT)
        cmake_path(
            ABSOLUTE_PATH ARG_SOURCE_INVENTORY_ROOT
            BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            NORMALIZE
            OUTPUT_VARIABLE source_inventory_abs)
    else()
        set(source_inventory_abs "${CMAKE_CURRENT_SOURCE_DIR}")
        cmake_path(NORMAL_PATH source_inventory_abs)
    endif()

    set_property(
        DIRECTORY
        APPEND
        PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${rules_abs}"
            "${stamp_script_abs}")

    set(normalized_sources "")
    foreach(raw_source IN LISTS ARG_SOURCES)
        cmake_path(
            ABSOLUTE_PATH raw_source
            BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            NORMALIZE
            OUTPUT_VARIABLE source_abs)
        if(source_abs MATCHES "[\r\n\t]")
            message(
                FATAL_ERROR
                "Unsupported control character in clang-tidy source path: ${source_abs}")
        endif()
        list(APPEND normalized_sources "${source_abs}")
    endforeach()
    list(REMOVE_DUPLICATES normalized_sources)
    list(SORT normalized_sources)
    list(LENGTH normalized_sources source_count)

    set(stamp_root "${CMAKE_BINARY_DIR}/clang-tidy-stamps")
    cmake_path(NORMAL_PATH stamp_root)
    set(stamp_dir "${stamp_root}/${ARG_TARGET}")
    set(manifest_file "${stamp_dir}/manifest.txt")
    set(global_hash_file "${stamp_dir}/global.sha256")
    set(prepare_sentinel "${stamp_dir}/prepare.sentinel")
    set(compile_commands_file "${CMAKE_BINARY_DIR}/compile_commands.json")

    string(REPLACE "\r" " " tidy_version_line "${ARG_CLANG_TIDY_VERSION}")
    string(REPLACE "\n" " " tidy_version_line "${tidy_version_line}")
    string(STRIP "${tidy_version_line}" tidy_version_line)

    if(DEFINED ARG_WARNINGS_AS_ERRORS AND NOT ARG_WARNINGS_AS_ERRORS)
        set(warnings_as_errors_flag "OFF")
    else()
        set(warnings_as_errors_flag "ON")
    endif()

    set(manifest_content "")
    string(APPEND manifest_content "CLANG_TIDY\t${ARG_CLANG_TIDY}\n")
    string(APPEND manifest_content "CLANG_TIDY_VERSION\t${tidy_version_line}\n")
    string(APPEND manifest_content "CONFIG_FILE\t${config_abs}\n")
    string(APPEND manifest_content "RULES_FILE\t${rules_abs}\n")
    string(APPEND manifest_content "STAMP_SCRIPT\t${stamp_script_abs}\n")
    string(APPEND manifest_content "SOURCE_INVENTORY_ROOT\t${source_inventory_abs}\n")
    string(APPEND manifest_content "STAMP_ROOT\t${stamp_root}\n")
    string(APPEND manifest_content "COMPILE_COMMANDS\t${compile_commands_file}\n")
    string(APPEND manifest_content "BINARY_DIR\t${CMAKE_BINARY_DIR}\n")
    string(APPEND manifest_content "GLOBAL_HASH_FILE\t${global_hash_file}\n")
    string(APPEND manifest_content "WARNINGS_AS_ERRORS\t${warnings_as_errors_flag}\n")

    set(tu_input_files "")
    set(tu_ok_files "")
    set(cpp_root "${CMAKE_CURRENT_SOURCE_DIR}/..")
    cmake_path(NORMAL_PATH cpp_root)

    foreach(source_abs IN LISTS normalized_sources)
        cmake_path(GET source_abs STEM tu_stem)
        string(SHA256 source_hash "${source_abs}")
        string(SUBSTRING "${source_hash}" 0 12 source_tag)
        set(tu_base "${stamp_dir}/tu/${tu_stem}_${source_tag}")
        set(tu_cmd "${tu_base}.cmd")
        set(tu_input "${tu_base}.input")
        set(tu_deps "${tu_base}.deps")
        set(tu_ok "${tu_base}.ok")

        string(
            APPEND manifest_content
            "TU\t${source_abs}\t${tu_cmd}\t${tu_input}\t${tu_deps}\t${tu_ok}\n")
        list(APPEND tu_input_files "${tu_input}")
        list(APPEND tu_ok_files "${tu_ok}")

        file(RELATIVE_PATH tu_display "${cpp_root}" "${source_abs}")
        add_custom_command(
            OUTPUT "${tu_ok}"
            COMMAND
                "${CMAKE_COMMAND}"
                "-DMODE=run"
                "-DCLANG_TIDY=${ARG_CLANG_TIDY}"
                "-DCONFIG_FILE=${config_abs}"
                "-DBINARY_DIR=${CMAKE_BINARY_DIR}"
                "-DSTAMP_ROOT=${stamp_root}"
                "-DSOURCE_FILE=${source_abs}"
                "-DCMD_FILE=${tu_cmd}"
                "-DDEPS_FILE=${tu_deps}"
                "-DOK_STAMP=${tu_ok}"
                "-DGLOBAL_HASH_FILE=${global_hash_file}"
                "-DWARNINGS_AS_ERRORS=${warnings_as_errors_flag}"
                "-P" "${stamp_script_abs}"
            DEPENDS "${tu_input}"
            COMMENT "clang-tidy ${tu_display}"
            VERBATIM)
    endforeach()

    file(GENERATE OUTPUT "${manifest_file}" CONTENT "${manifest_content}")

    add_custom_command(
        OUTPUT "${prepare_sentinel}" ${tu_input_files}
        COMMAND
            "${CMAKE_COMMAND}"
            "-DMODE=prepare"
            "-DMANIFEST=${manifest_file}"
            "-P" "${stamp_script_abs}"
        DEPENDS
            "${manifest_file}"
            "${config_abs}"
            "${rules_abs}"
            "${stamp_script_abs}"
        COMMENT "Checking ${ARG_TARGET} content inputs (${source_count} TUs)"
        VERBATIM)

    add_custom_target(
        "${ARG_TARGET}"
        DEPENDS "${prepare_sentinel}" ${tu_ok_files}
        COMMENT "${ARG_COMMENT}")
endfunction()
