# Content-keyed prepare and per-TU runner for parallel clang-tidy checks.
#
# Both modes share `_kamerton_compute_tu_digest` so prepare verification and
# post-run stamp emission hash the exact same inputs in the exact same order,
# including include-search directory inventories so newly shadowed or
# `__has_include`-discoverable headers always invalidate warm stamps.

function(_kamerton_has_ambient_compiler_override out_active)
    foreach(
        env_name IN ITEMS
            CPATH
            C_INCLUDE_PATH
            CPLUS_INCLUDE_PATH
            OBJC_INCLUDE_PATH
            OBJCPLUS_INCLUDE_PATH
            CCC_OVERRIDE_OPTIONS
            COMPILER_PATH
            SDKROOT)
        if(DEFINED ENV{${env_name}})
            set(${out_active} TRUE PARENT_SCOPE)
            return()
        endif()
    endforeach()
    set(${out_active} FALSE PARENT_SCOPE)
endfunction()

function(_kamerton_write_atomic target_path content)
    cmake_path(GET target_path PARENT_PATH parent_dir)
    file(MAKE_DIRECTORY "${parent_dir}")
    string(RANDOM LENGTH 8 random_suffix)
    set(temp_path "${target_path}.${random_suffix}.tmp")
    file(WRITE "${temp_path}" "${content}")
    file(RENAME "${temp_path}" "${target_path}")
endfunction()

function(_kamerton_write_if_changed target_path content)
    if(EXISTS "${target_path}")
        file(READ "${target_path}" existing_content)
        if(existing_content STREQUAL content)
            return()
        endif()
    endif()
    _kamerton_write_atomic("${target_path}" "${content}")
endfunction()

function(_kamerton_file_sha256_memo file_path out_var)
    string(SHA256 key_hash "${file_path}")
    set(cache_var "_KAMERTON_SHA_${key_hash}")
    if(DEFINED "${cache_var}")
        set(${out_var} "${${cache_var}}" PARENT_SCOPE)
        return()
    endif()
    if(NOT EXISTS "${file_path}")
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()
    file(SHA256 "${file_path}" digest)
    set("${cache_var}" "${digest}" CACHE INTERNAL "")
    set(${out_var} "${digest}" PARENT_SCOPE)
endfunction()

function(_kamerton_collect_excluding_stamp base_dir current_dir stamp_root out_items)
    file(GLOB children LIST_DIRECTORIES true "${current_dir}/*")
    set(collected "")
    foreach(child IN LISTS children)
        cmake_path(NORMAL_PATH child)
        if(child STREQUAL stamp_root)
            continue()
        endif()
        file(RELATIVE_PATH rel_child "${base_dir}" "${child}")
        list(APPEND collected "${rel_child}")
        if(IS_DIRECTORY "${child}" AND NOT IS_SYMLINK "${child}")
            cmake_path(IS_PREFIX child "${stamp_root}" NORMALIZE child_has_stamp)
            if(child_has_stamp)
                _kamerton_collect_excluding_stamp(
                    "${base_dir}" "${child}" "${stamp_root}" sub_items)
                list(APPEND collected ${sub_items})
            else()
                file(
                    GLOB_RECURSE sub_items
                    LIST_DIRECTORIES true
                    RELATIVE "${base_dir}"
                    "${child}/*")
                list(APPEND collected ${sub_items})
            endif()
        endif()
    endforeach()
    set(${out_items} "${collected}" PARENT_SCOPE)
endfunction()

function(_kamerton_dir_inventory_hash dir_path stamp_root recursive out_hash)
    set(dir_norm "${dir_path}")
    cmake_path(NORMAL_PATH dir_norm)
    set(stamp_norm "${stamp_root}")
    cmake_path(NORMAL_PATH stamp_norm)
    string(SHA256 inv_key "${recursive}:${stamp_norm}:${dir_norm}")
    set(cache_var "_KAMERTON_DIRINV_${inv_key}")
    if(DEFINED "${cache_var}")
        set(${out_hash} "${${cache_var}}" PARENT_SCOPE)
        return()
    endif()
    if(NOT IS_DIRECTORY "${dir_norm}")
        set("${cache_var}" "MISSING" CACHE INTERNAL "")
        set(${out_hash} "MISSING" PARENT_SCOPE)
        return()
    endif()
    if(dir_norm STREQUAL stamp_norm)
        set("${cache_var}" "STAMP_ROOT" CACHE INTERNAL "")
        set(${out_hash} "STAMP_ROOT" PARENT_SCOPE)
        return()
    endif()
    set(items "")
    if(recursive)
        cmake_path(IS_PREFIX dir_norm "${stamp_norm}" NORMALIZE is_stamp_parent)
        if(is_stamp_parent)
            _kamerton_collect_excluding_stamp("${dir_norm}" "${dir_norm}" "${stamp_norm}" items)
        else()
            file(GLOB_RECURSE items LIST_DIRECTORIES true RELATIVE "${dir_norm}" "${dir_norm}/*")
        endif()
    else()
        file(GLOB raw_children LIST_DIRECTORIES true "${dir_norm}/*")
        foreach(child IN LISTS raw_children)
            cmake_path(NORMAL_PATH child)
            if(child STREQUAL stamp_norm)
                continue()
            endif()
            file(RELATIVE_PATH rel_child "${dir_norm}" "${child}")
            list(APPEND items "${rel_child}")
        endforeach()
    endif()
    list(SORT items)
    string(JOIN "\n" joined_items ${items})
    string(SHA256 digest "${joined_items}")
    set(result "DIR:${digest}")
    set("${cache_var}" "${result}" CACHE INTERNAL "")
    set(${out_hash} "${result}" PARENT_SCOPE)
endfunction()

function(
    _kamerton_extract_command_inputs
    tu_dir tu_command out_rsp_files out_search_dirs out_ok)
    separate_arguments(pending_tokens UNIX_COMMAND "${tu_command}")
    set(rsp_files "")
    set(search_dirs "")
    set(seen_rsp "")

    while(pending_tokens)
        list(POP_FRONT pending_tokens token)
        if(token MATCHES "^@(.+)$")
            set(rsp_path "${CMAKE_MATCH_1}")
            cmake_path(ABSOLUTE_PATH rsp_path BASE_DIRECTORY "${tu_dir}" NORMALIZE)
            if(NOT EXISTS "${rsp_path}")
                set(${out_rsp_files} "" PARENT_SCOPE)
                set(${out_search_dirs} "" PARENT_SCOPE)
                set(${out_ok} FALSE PARENT_SCOPE)
                return()
            endif()
            if(NOT rsp_path IN_LIST seen_rsp)
                list(APPEND seen_rsp "${rsp_path}")
                list(APPEND rsp_files "${rsp_path}")
                file(READ "${rsp_path}" rsp_text)
                separate_arguments(rsp_tokens UNIX_COMMAND "${rsp_text}")
                if(rsp_tokens)
                    list(PREPEND pending_tokens ${rsp_tokens})
                endif()
            endif()
            continue()
        endif()

        if(token STREQUAL "-I"
           OR token STREQUAL "-isystem"
           OR token STREQUAL "-iquote"
           OR token STREQUAL "-idirafter"
           OR token STREQUAL "-cxx-isystem"
           OR token STREQUAL "-isystem-after"
           OR token STREQUAL "-F")
            if(pending_tokens)
                list(POP_FRONT pending_tokens inc_dir)
                cmake_path(ABSOLUTE_PATH inc_dir BASE_DIRECTORY "${tu_dir}" NORMALIZE)
                list(APPEND search_dirs "${inc_dir}")
            endif()
            continue()
        endif()

        if(token MATCHES "^-(isystem-after|cxx-isystem|idirafter|isystem|iquote)=?(.+)$")
            set(inc_dir "${CMAKE_MATCH_2}")
            cmake_path(ABSOLUTE_PATH inc_dir BASE_DIRECTORY "${tu_dir}" NORMALIZE)
            list(APPEND search_dirs "${inc_dir}")
            continue()
        endif()

        if(token MATCHES "^-([IF])(.+)$")
            set(inc_dir "${CMAKE_MATCH_2}")
            cmake_path(ABSOLUTE_PATH inc_dir BASE_DIRECTORY "${tu_dir}" NORMALIZE)
            list(APPEND search_dirs "${inc_dir}")
            continue()
        endif()
    endwhile()

    list(REMOVE_DUPLICATES rsp_files)
    list(SORT rsp_files)
    list(REMOVE_DUPLICATES search_dirs)
    list(SORT search_dirs)
    set(${out_rsp_files} "${rsp_files}" PARENT_SCOPE)
    set(${out_search_dirs} "${search_dirs}" PARENT_SCOPE)
    set(${out_ok} TRUE PARENT_SCOPE)
endfunction()

function(
    _kamerton_compute_tu_digest
    global_hash source_file tu_dir tu_command deps_list stamp_root out_digest out_complete)
    set(payload "global=${global_hash}\nsrc=${source_file}\ndir=${tu_dir}\ncmd=${tu_command}\n")
    _kamerton_extract_command_inputs("${tu_dir}" "${tu_command}" rsp_files search_dirs cmd_ok)
    if(NOT cmd_ok)
        set(${out_digest} "" PARENT_SCOPE)
        set(${out_complete} FALSE PARENT_SCOPE)
        return()
    endif()
    foreach(rsp_path IN LISTS rsp_files)
        _kamerton_file_sha256_memo("${rsp_path}" rsp_hash)
        if(rsp_hash STREQUAL "")
            set(${out_digest} "" PARENT_SCOPE)
            set(${out_complete} FALSE PARENT_SCOPE)
            return()
        endif()
        string(APPEND payload "rsp=${rsp_path}:${rsp_hash}\n")
    endforeach()

    cmake_path(GET source_file PARENT_PATH source_dir)
    cmake_path(NORMAL_PATH source_dir)
    set(recursive_dirs ${search_dirs} "${source_dir}")
    list(REMOVE_DUPLICATES recursive_dirs)
    list(SORT recursive_dirs)
    foreach(inc_dir IN LISTS recursive_dirs)
        _kamerton_dir_inventory_hash("${inc_dir}" "${stamp_root}" TRUE dir_inv)
        string(APPEND payload "search=${inc_dir}:${dir_inv}\n")
    endforeach()

    set(dep_dirs "")
    set(prev_dep_dir "")
    foreach(dep_path IN LISTS deps_list)
        _kamerton_file_sha256_memo("${dep_path}" dep_hash)
        if(dep_hash STREQUAL "")
            set(${out_digest} "" PARENT_SCOPE)
            set(${out_complete} FALSE PARENT_SCOPE)
            return()
        endif()
        string(APPEND payload "dep=${dep_path}:${dep_hash}\n")
        cmake_path(GET dep_path PARENT_PATH dep_dir)
        if(NOT dep_dir STREQUAL prev_dep_dir)
            list(APPEND dep_dirs "${dep_dir}")
            set(prev_dep_dir "${dep_dir}")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES dep_dirs)
    list(SORT dep_dirs)
    foreach(dep_dir IN LISTS dep_dirs)
        set(covered FALSE)
        foreach(rec_dir IN LISTS recursive_dirs)
            cmake_path(IS_PREFIX rec_dir "${dep_dir}" NORMALIZE is_under)
            if(is_under)
                set(covered TRUE)
                break()
            endif()
        endforeach()
        if(NOT covered)
            _kamerton_dir_inventory_hash("${dep_dir}" "${stamp_root}" FALSE dep_dir_inv)
            string(APPEND payload "depdir=${dep_dir}:${dep_dir_inv}\n")
        endif()
    endforeach()

    string(SHA256 digest "${payload}")
    set(${out_digest} "${digest}" PARENT_SCOPE)
    set(${out_complete} TRUE PARENT_SCOPE)
endfunction()

function(_kamerton_read_cmd_file cmd_file out_dir out_command)
    file(READ "${cmd_file}" raw_text)
    string(FIND "${raw_text}" "\n" first_newline)
    if(first_newline LESS 0)
        message(FATAL_ERROR "Malformed clang-tidy command file: ${cmd_file}")
    endif()
    string(SUBSTRING "${raw_text}" 0 ${first_newline} dir_value)
    math(EXPR cmd_start "${first_newline} + 1")
    string(SUBSTRING "${raw_text}" ${cmd_start} -1 command_value)
    string(REGEX REPLACE "\r?\n$" "" command_value "${command_value}")
    set(${out_dir} "${dir_value}" PARENT_SCOPE)
    set(${out_command} "${command_value}" PARENT_SCOPE)
endfunction()

function(_kamerton_load_compile_commands db_path)
    if(NOT EXISTS "${db_path}")
        message(FATAL_ERROR "Compilation database not found: ${db_path}")
    endif()
    file(READ "${db_path}" db_text)
    string(JSON expected_count LENGTH "${db_text}")
    string(REGEX MATCHALL "\\{[^{}]*\\}" matched_entries "${db_text}")
    list(LENGTH matched_entries matched_count)
    if(matched_count EQUAL expected_count)
        foreach(entry_json IN LISTS matched_entries)
            string(JSON entry_file GET "${entry_json}" file)
            string(JSON entry_dir GET "${entry_json}" directory)
            string(JSON entry_cmd GET "${entry_json}" command)
            cmake_path(NORMAL_PATH entry_file)
            string(SHA256 file_key "${entry_file}")
            if(NOT DEFINED "_KAMERTON_CC_CMD_${file_key}")
                set("_KAMERTON_CC_DIR_${file_key}" "${entry_dir}" CACHE INTERNAL "")
                set("_KAMERTON_CC_CMD_${file_key}" "${entry_cmd}" CACHE INTERNAL "")
            endif()
        endforeach()
    elseif(expected_count GREATER 0)
        math(EXPR last_index "${expected_count} - 1")
        foreach(entry_index RANGE 0 ${last_index})
            string(JSON entry_file GET "${db_text}" ${entry_index} file)
            string(JSON entry_dir GET "${db_text}" ${entry_index} directory)
            string(JSON entry_cmd GET "${db_text}" ${entry_index} command)
            cmake_path(NORMAL_PATH entry_file)
            string(SHA256 file_key "${entry_file}")
            if(NOT DEFINED "_KAMERTON_CC_CMD_${file_key}")
                set("_KAMERTON_CC_DIR_${file_key}" "${entry_dir}" CACHE INTERNAL "")
                set("_KAMERTON_CC_CMD_${file_key}" "${entry_cmd}" CACHE INTERNAL "")
            endif()
        endforeach()
    endif()
endfunction()

function(_kamerton_parse_depfile dep_text working_dir source_file out_deps)
    string(REGEX REPLACE "\\\\\r?\n" " " flattened "${dep_text}")
    string(REGEX REPLACE "^[^:]*:[ \t]*" "" rhs "${flattened}")
    string(REPLACE "\\ " "__KAMERTON_ESCAPED_SPACE__" rhs "${rhs}")
    string(REGEX REPLACE "[ \t\r\n]+" ";" raw_tokens "${rhs}")
    set(parsed_deps "${source_file}")
    foreach(token IN LISTS raw_tokens)
        if(token STREQUAL "")
            continue()
        endif()
        string(REPLACE "__KAMERTON_ESCAPED_SPACE__" " " dep_path "${token}")
        cmake_path(ABSOLUTE_PATH dep_path BASE_DIRECTORY "${working_dir}" NORMALIZE)
        if(NOT EXISTS "${dep_path}")
            message(FATAL_ERROR "Dependency reported by compiler does not exist: ${dep_path}")
        endif()
        list(APPEND parsed_deps "${dep_path}")
    endforeach()
    list(REMOVE_DUPLICATES parsed_deps)
    list(SORT parsed_deps)
    set(${out_deps} "${parsed_deps}" PARENT_SCOPE)
endfunction()

function(_kamerton_prepare_all manifest_path)
    if(NOT EXISTS "${manifest_path}")
        message(FATAL_ERROR "clang-tidy manifest not found: ${manifest_path}")
    endif()
    file(STRINGS "${manifest_path}" manifest_lines)
    set(tu_entries "")
    foreach(line IN LISTS manifest_lines)
        if(line STREQUAL "")
            continue()
        endif()
        string(REPLACE "\t" ";" fields "${line}")
        list(GET fields 0 record_kind)
        if(record_kind STREQUAL "TU")
            list(APPEND tu_entries "${line}")
        else()
            list(GET fields 1 record_value)
            set("MANIFEST_${record_kind}" "${record_value}")
        endif()
    endforeach()

    execute_process(
        COMMAND "${MANIFEST_CLANG_TIDY}" --version
        OUTPUT_VARIABLE live_version
        RESULT_VARIABLE version_status)
    if(NOT version_status EQUAL 0)
        message(FATAL_ERROR "Failed to query clang-tidy version from ${MANIFEST_CLANG_TIDY}")
    endif()
    string(STRIP "${live_version}" live_version)

    file(REAL_PATH "${MANIFEST_CLANG_TIDY}" tidy_real_path)
    file(SHA256 "${tidy_real_path}" tidy_exe_hash)
    _kamerton_dir_inventory_hash(
        "${MANIFEST_SOURCE_INVENTORY_ROOT}" "${MANIFEST_STAMP_ROOT}" TRUE source_inv_hash)
    if(NOT DEFINED MANIFEST_WARNINGS_AS_ERRORS)
        set(MANIFEST_WARNINGS_AS_ERRORS "ON")
    endif()
    set(global_payload
        "exe=${MANIFEST_CLANG_TIDY}\n"
        "real=${tidy_real_path}:${tidy_exe_hash}\n"
        "ver=${live_version}\n"
        "werror=${MANIFEST_WARNINGS_AS_ERRORS}\n"
        "srcinv=${MANIFEST_SOURCE_INVENTORY_ROOT}:${source_inv_hash}\n")
    string(JOIN "" global_payload ${global_payload})
    foreach(key IN ITEMS CONFIG_FILE RULES_FILE STAMP_SCRIPT)
        set(file_path "${MANIFEST_${key}}")
        if(NOT EXISTS "${file_path}")
            message(FATAL_ERROR "Missing clang-tidy recipe input (${key}): ${file_path}")
        endif()
        file(SHA256 "${file_path}" file_hash)
        string(APPEND global_payload "${key}=${file_path}:${file_hash}\n")
    endforeach()
    string(SHA256 global_hash "${global_payload}")
    _kamerton_write_if_changed("${MANIFEST_GLOBAL_HASH_FILE}" "${global_hash}\n")

    _kamerton_load_compile_commands("${MANIFEST_COMPILE_COMMANDS}")
    _kamerton_has_ambient_compiler_override(ambient_override)

    foreach(entry_line IN LISTS tu_entries)
        string(REPLACE "\t" ";" fields "${entry_line}")
        list(GET fields 1 tu_source)
        list(GET fields 2 tu_cmd_file)
        list(GET fields 3 tu_input_stamp)
        list(GET fields 4 tu_deps_file)
        list(GET fields 5 tu_ok_stamp)

        string(SHA256 source_key "${tu_source}")
        if(NOT DEFINED "_KAMERTON_CC_CMD_${source_key}")
            message(FATAL_ERROR "No compile_commands.json entry for clang-tidy TU: ${tu_source}")
        endif()
        set(tu_dir "${_KAMERTON_CC_DIR_${source_key}}")
        set(tu_command "${_KAMERTON_CC_CMD_${source_key}}")
        _kamerton_write_if_changed("${tu_cmd_file}" "${tu_dir}\n${tu_command}\n")

        set(up_to_date FALSE)
        if(NOT ambient_override
           AND EXISTS "${tu_ok_stamp}"
           AND EXISTS "${tu_deps_file}"
           AND EXISTS "${tu_input_stamp}"
           AND "${tu_ok_stamp}" IS_NEWER_THAN "${tu_input_stamp}")
            file(STRINGS "${tu_deps_file}" dep_paths)
            list(FIND dep_paths "${tu_source}" source_in_deps)
            if(NOT source_in_deps EQUAL -1)
                _kamerton_compute_tu_digest(
                    "${global_hash}" "${tu_source}" "${tu_dir}" "${tu_command}"
                    "${dep_paths}" "${MANIFEST_STAMP_ROOT}" current_digest deps_complete)
                if(deps_complete)
                    file(READ "${tu_ok_stamp}" recorded_ok)
                    string(STRIP "${recorded_ok}" recorded_ok)
                    if(recorded_ok STREQUAL current_digest)
                        set(up_to_date TRUE)
                    endif()
                endif()
            endif()
        endif()

        if(NOT up_to_date)
            file(REMOVE "${tu_ok_stamp}")
            string(RANDOM LENGTH 12 trigger_nonce)
            _kamerton_write_atomic("${tu_input_stamp}" "RUN:${global_hash}:${trigger_nonce}\n")
        endif()
    endforeach()
endfunction()

function(_kamerton_run_single_tu)
    file(REMOVE "${OK_STAMP}")

    set(tidy_extra_args "")
    if(DEFINED WARNINGS_AS_ERRORS AND NOT WARNINGS_AS_ERRORS)
        list(APPEND tidy_extra_args "--warnings-as-errors=-*")
    endif()

    execute_process(
        COMMAND
            "${CLANG_TIDY}"
            "--config-file=${CONFIG_FILE}"
            ${tidy_extra_args}
            -p "${BINARY_DIR}"
            --quiet
            "${SOURCE_FILE}"
        RESULT_VARIABLE tidy_status)
    if(NOT tidy_status EQUAL 0)
        file(REMOVE "${OK_STAMP}")
        message(FATAL_ERROR "clang-tidy failed (${tidy_status}) for ${SOURCE_FILE}")
    endif()

    _kamerton_has_ambient_compiler_override(ambient_override)
    if(ambient_override)
        # Ambient compiler search-path or option overrides can pull in
        # external untracked headers; record a non-reusable marker so every
        # subsequent run re-checks fresh.
        _kamerton_write_atomic("${OK_STAMP}" "AMBIENT_UNCACHED\n")
        return()
    endif()

    _kamerton_read_cmd_file("${CMD_FILE}" tu_dir tu_command)
    separate_arguments(raw_args UNIX_COMMAND "${tu_command}")
    list(LENGTH raw_args arg_count)
    if(arg_count LESS 2)
        message(FATAL_ERROR "Invalid compile command for ${SOURCE_FILE}: ${tu_command}")
    endif()

    list(GET raw_args 0 compiler_exe)
    set(dep_args "")
    set(skip_next FALSE)
    math(EXPR last_arg "${arg_count} - 1")
    foreach(arg_index RANGE 1 ${last_arg})
        if(skip_next)
            set(skip_next FALSE)
            continue()
        endif()
        list(GET raw_args ${arg_index} arg_value)
        if(arg_value STREQUAL "-o"
           OR arg_value STREQUAL "-MF"
           OR arg_value STREQUAL "-MT"
           OR arg_value STREQUAL "-MQ")
            set(skip_next TRUE)
            continue()
        endif()
        if(arg_value STREQUAL "-c"
           OR arg_value STREQUAL "-MD"
           OR arg_value STREQUAL "-MMD"
           OR arg_value STREQUAL "-MP"
           OR arg_value MATCHES "^-(MF|MT|MQ).+")
            continue()
        endif()
        list(APPEND dep_args "${arg_value}")
    endforeach()

    execute_process(
        COMMAND
            "${compiler_exe}"
            ${dep_args}
            -Qunused-arguments
            -M
            -MT tidy_dep
        WORKING_DIRECTORY "${tu_dir}"
        OUTPUT_VARIABLE dep_output
        ERROR_VARIABLE dep_error
        RESULT_VARIABLE dep_status)
    if(NOT dep_status EQUAL 0)
        file(REMOVE "${OK_STAMP}")
        message(
            FATAL_ERROR
            "Failed to extract header dependencies for ${SOURCE_FILE} (${dep_status}): ${dep_error}")
    endif()

    _kamerton_parse_depfile("${dep_output}" "${tu_dir}" "${SOURCE_FILE}" parsed_deps)
    list(JOIN parsed_deps "\n" deps_content)
    _kamerton_write_atomic("${DEPS_FILE}" "${deps_content}\n")

    file(READ "${GLOBAL_HASH_FILE}" global_hash)
    string(STRIP "${global_hash}" global_hash)
    _kamerton_compute_tu_digest(
        "${global_hash}" "${SOURCE_FILE}" "${tu_dir}" "${tu_command}"
        "${parsed_deps}" "${STAMP_ROOT}" final_digest deps_complete)
    if(NOT deps_complete)
        file(REMOVE "${OK_STAMP}")
        message(
            FATAL_ERROR
            "Dependency vanished while recording clang-tidy stamp for ${SOURCE_FILE}")
    endif()
    _kamerton_write_atomic("${OK_STAMP}" "${final_digest}\n")
endfunction()

if(MODE STREQUAL "prepare")
    _kamerton_prepare_all("${MANIFEST}")
elseif(MODE STREQUAL "run")
    _kamerton_run_single_tu()
else()
    message(FATAL_ERROR "Unknown clang_tidy_stamp mode: ${MODE}")
endif()
