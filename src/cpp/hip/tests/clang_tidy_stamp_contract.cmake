# Host-only contract check for content-keyed per-TU parallel clang-tidy rules.
# Exercises real CMake/Ninja rule generation and stamp preparation with stub
# clang-tidy and compiler executables in an isolated scratch workspace.

if(NOT DEFINED RULES_FILE OR NOT DEFINED PYTHON_EXECUTABLE OR NOT DEFINED WORK_ROOT)
    message(
        FATAL_ERROR
        "clang_tidy_stamp_contract.cmake requires RULES_FILE, PYTHON_EXECUTABLE, and WORK_ROOT")
endif()

string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef run_tag)
set(case_root "${WORK_ROOT}/case-${run_tag}")
set(src_dir "${case_root}/src")
set(shared_inc_dir "${src_dir}/shared")
set(rsp_inc_dir "${case_root}/rsp_inc")
set(ambient_inc_dir "${case_root}/ambient_inc")
set(bin_dir "${case_root}/bin")
set(build_dir "${case_root}/build")
set(run_log "${case_root}/tidy_runs.log")
set(fail_file "${case_root}/fail_target.txt")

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
    unset(ENV{${env_name}})
endforeach()

file(
    MAKE_DIRECTORY
    "${src_dir}" "${shared_inc_dir}" "${rsp_inc_dir}" "${ambient_inc_dir}" "${bin_dir}" "${build_dir}")

set(fake_tidy "${bin_dir}/fake_clang_tidy")
set(fake_cc "${bin_dir}/fake_compiler")

file(WRITE "${fake_tidy}" "#!${PYTHON_EXECUTABLE}
import os, pathlib, sys
args = sys.argv[1:]
if '--version' in args:
    print('Fake Clang-Tidy 1.0')
    sys.exit(0)
source = pathlib.Path(args[-1])
warnings_as_errors = '--warnings-as-errors=-*' not in args
with open(r'${run_log}', 'a', encoding='utf-8') as log:
    log.write(f\"{source.name}{'' if warnings_as_errors else ':no-werror'}\\n\")
fail_path = pathlib.Path(r'${fail_file}')
if fail_path.exists() and fail_path.read_text(encoding='utf-8').strip() == source.name:
    if warnings_as_errors:
        sys.stderr.write(f'{source.name}:1:1: error: injected clang-tidy finding\\n')
        sys.exit(1)
    sys.stderr.write(f'{source.name}:1:1: warning: injected clang-tidy finding\\n')
    sys.exit(0)
if source.name == 'alpha.cpp':
    # Quoted include resolves beside the source before -Ishared.
    for candidate in (
        source.parent / 'settings.hpp',
        pathlib.Path(r'${shared_inc_dir}') / 'settings.hpp',
    ):
        if candidate.exists():
            if 'LINT_FAIL' in candidate.read_text(encoding='utf-8'):
                sys.stderr.write(f'{candidate}:1:1: error: shadow header lint finding\\n')
                sys.exit(1)
            break
    # Emulate __has_include(\"optional_ext.hpp\") in -Irsp_inc supplied via @alpha.rsp.
    optional_hdr = pathlib.Path(r'${rsp_inc_dir}') / 'optional_ext.hpp'
    if optional_hdr.exists() and 'LINT_FAIL' in optional_hdr.read_text(encoding='utf-8'):
        sys.stderr.write(f'{optional_hdr}:1:1: error: optional header lint finding\\n')
        sys.exit(1)
    # Emulate ambient compiler search-path override (CPATH / CPLUS_INCLUDE_PATH).
    for env_key in ('CPATH', 'CPLUS_INCLUDE_PATH'):
        raw_env = os.environ.get(env_key)
        if raw_env is None:
            continue
        for entry in raw_env.split(os.pathsep):
            probe = pathlib.Path(entry or '.') / 'ambient_opt.hpp'
            if probe.exists() and 'LINT_FAIL' in probe.read_text(encoding='utf-8'):
                sys.stderr.write(f'{probe}:1:1: error: ambient search-path lint finding\\n')
                sys.exit(1)
sys.exit(0)
")

file(WRITE "${fake_cc}" "#!${PYTHON_EXECUTABLE}
import pathlib, sys
source = pathlib.Path(next(arg for arg in sys.argv[1:] if arg.endswith('.cpp')))
deps = [str(source)]
if source.name == 'alpha.cpp':
    for candidate in (
        source.parent / 'settings.hpp',
        pathlib.Path(r'${shared_inc_dir}') / 'settings.hpp',
    ):
        if candidate.exists():
            deps.append(str(candidate))
            break
    optional_hdr = pathlib.Path(r'${rsp_inc_dir}') / 'optional_ext.hpp'
    if optional_hdr.exists():
        deps.append(str(optional_hdr))
print('tidy_dep: ' + ' '.join(deps))
sys.exit(0)
")

file(
    CHMOD "${fake_tidy}" "${fake_cc}"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

file(WRITE "${src_dir}/.clang-tidy" "Checks: '-*,readability-*'\n")
file(WRITE "${shared_inc_dir}/settings.hpp" "inline int shared_value() { return 1; }\n")
file(
    WRITE "${src_dir}/alpha.cpp"
    "#include \"settings.hpp\"\nint alpha() { return shared_value(); }\n")
file(WRITE "${src_dir}/beta.cpp" "int beta() { return 2; }\n")

file(WRITE "${src_dir}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.28)
project(ClangTidyStampContract LANGUAGES NONE)
include(\"${RULES_FILE}\")
kamerton_add_clang_tidy_target(
    TARGET tidy_contract_check
    CONFIG_FILE \"\${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy\"
    CLANG_TIDY \"${fake_tidy}\"
    CLANG_TIDY_VERSION \"Fake Clang-Tidy 1.0\"
    COMMENT \"Running synthetic clang-tidy contract check\"
    SOURCES
        \"\${CMAKE_CURRENT_SOURCE_DIR}/alpha.cpp\"
        \"\${CMAKE_CURRENT_SOURCE_DIR}/beta.cpp\")
")

set(configure_args
    -S "${src_dir}"
    -B "${build_dir}"
    -G Ninja)
if(DEFINED NINJA_EXECUTABLE AND NOT NINJA_EXECUTABLE STREQUAL "")
    list(APPEND configure_args "-DCMAKE_MAKE_PROGRAM=${NINJA_EXECUTABLE}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" ${configure_args}
    RESULT_VARIABLE cfg_status
    OUTPUT_VARIABLE cfg_stdout
    ERROR_VARIABLE cfg_stderr)
if(NOT cfg_status EQUAL 0)
    message(FATAL_ERROR "Synthetic configure failed (${cfg_status}): ${cfg_stdout}${cfg_stderr}")
endif()

file(WRITE "${build_dir}/alpha.rsp" "-DALPHA_FLAG=1 -I${rsp_inc_dir}\n")
file(WRITE "${build_dir}/compile_commands.json" "[
  {
    \"directory\": \"${build_dir}\",
    \"command\": \"${fake_cc} -std=c++23 -I${shared_inc_dir} @alpha.rsp -o alpha.o -c ${src_dir}/alpha.cpp\",
    \"file\": \"${src_dir}/alpha.cpp\"
  },
  {
    \"directory\": \"${build_dir}\",
    \"command\": \"${fake_cc} -std=c++23 -o beta.o -c ${src_dir}/beta.cpp\",
    \"file\": \"${src_dir}/beta.cpp\"
  }
]
")

function(_contract_run_tidy expected_rc out_runs)
    file(REMOVE "${run_log}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" --build "${build_dir}" --target tidy_contract_check --parallel 2
        RESULT_VARIABLE build_status
        OUTPUT_VARIABLE build_stdout
        ERROR_VARIABLE build_stderr)
    if(expected_rc EQUAL 0 AND NOT build_status EQUAL 0)
        message(
            FATAL_ERROR
            "Expected passing tidy build, got ${build_status}: ${build_stdout}${build_stderr}")
    endif()
    if(NOT expected_rc EQUAL 0 AND build_status EQUAL 0)
        message(FATAL_ERROR "Expected failing tidy build, got exit 0: ${build_stdout}${build_stderr}")
    endif()
    set(recorded "")
    if(EXISTS "${run_log}")
        file(STRINGS "${run_log}" recorded)
        list(SORT recorded)
    endif()
    set(${out_runs} "${recorded}" PARENT_SCOPE)
endfunction()

function(_contract_rewrite_preserving_mtime target_path new_content)
    execute_process(
        COMMAND
            "${PYTHON_EXECUTABLE}" -c
            "import os, pathlib, sys; p = pathlib.Path(sys.argv[1]); st = p.stat(); p.write_text(sys.argv[2], encoding='utf-8'); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))"
            "${target_path}"
            "${new_content}"
        RESULT_VARIABLE edit_status
        ERROR_VARIABLE edit_stderr)
    if(NOT edit_status EQUAL 0)
        message(FATAL_ERROR "Failed to rewrite ${target_path} preserving mtime: ${edit_stderr}")
    endif()
endfunction()

# 1. Clean run executes both TUs and writes both .ok stamps.
_contract_run_tidy(0 clean_runs)
if(NOT clean_runs STREQUAL "alpha.cpp;beta.cpp")
    message(FATAL_ERROR "Clean run expected alpha.cpp;beta.cpp, got: ${clean_runs}")
endif()
file(GLOB ok_stamps "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/*.ok")
list(LENGTH ok_stamps ok_count)
if(NOT ok_count EQUAL 2)
    message(FATAL_ERROR "Expected 2 passing .ok stamps after clean run, found ${ok_count}")
endif()

# 2. Warm repeat invokes zero clang-tidy processes.
_contract_run_tidy(0 warm_runs)
if(NOT warm_runs STREQUAL "")
    message(FATAL_ERROR "Warm repeat expected 0 clang-tidy runs, got: ${warm_runs}")
endif()

# 3. Preserved-mtime header edit invalidates only the TU including settings.hpp.
_contract_rewrite_preserving_mtime(
    "${shared_inc_dir}/settings.hpp"
    "inline int shared_value() { return 2; }\n")
_contract_run_tidy(0 header_runs)
if(NOT header_runs STREQUAL "alpha.cpp")
    message(FATAL_ERROR "Preserved-mtime header edit expected alpha.cpp only, got: ${header_runs}")
endif()

# 4. Preserved-mtime response-file edit invalidates only the TU referencing @alpha.rsp.
_contract_rewrite_preserving_mtime(
    "${build_dir}/alpha.rsp"
    "-DALPHA_FLAG=2 -I${rsp_inc_dir}\n")
_contract_run_tidy(0 rsp_runs)
if(NOT rsp_runs STREQUAL "alpha.cpp")
    message(FATAL_ERROR "Preserved-mtime response-file edit expected alpha.cpp only, got: ${rsp_runs}")
endif()

# 5. Preserved-mtime compile_commands.json flag edit invalidates only the edited TU.
file(READ "${build_dir}/compile_commands.json" original_compdb)
string(
    REPLACE
    "-std=c++23 -o beta.o"
    "-std=c++23 -DBETA_FLAG=1 -o beta.o"
    updated_compdb
    "${original_compdb}")
_contract_rewrite_preserving_mtime("${build_dir}/compile_commands.json" "${updated_compdb}")
_contract_run_tidy(0 flag_runs)
if(NOT flag_runs STREQUAL "beta.cpp")
    message(FATAL_ERROR "Preserved-mtime flag edit expected beta.cpp only, got: ${flag_runs}")
endif()

# 6. Preserved-mtime .clang-tidy edit invalidates every TU.
_contract_rewrite_preserving_mtime(
    "${src_dir}/.clang-tidy"
    "Checks: '-*,readability-*,bugprone-*'\n")
_contract_run_tidy(0 config_runs)
if(NOT config_runs STREQUAL "alpha.cpp;beta.cpp")
    message(FATAL_ERROR "Preserved-mtime config edit expected both TUs, got: ${config_runs}")
endif()

# 7. Warm-cache shadow header added beside alpha.cpp (higher priority than -Ishared)
#    containing a lint failure invalidates warm stamps, fails non-zero, leaves no .ok
#    stamp, keeps failing on repeat, and recovers once removed.
_contract_run_tidy(0 warm_before_shadow)
if(NOT warm_before_shadow STREQUAL "")
    message(FATAL_ERROR "Expected warm 0-run baseline before shadow test, got: ${warm_before_shadow}")
endif()
file(WRITE "${src_dir}/settings.hpp" "// LINT_FAIL\ninline int shared_value() { return 9; }\n")
_contract_run_tidy(1 shadow_fail_first)
if(NOT "alpha.cpp" IN_LIST shadow_fail_first)
    message(FATAL_ERROR "Shadow header did not re-run alpha.cpp: ${shadow_fail_first}")
endif()
file(GLOB alpha_ok_shadow "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/alpha_*.ok")
if(NOT alpha_ok_shadow STREQUAL "")
    message(FATAL_ERROR "Shadow-header failure left behind a passing stamp: ${alpha_ok_shadow}")
endif()
_contract_run_tidy(1 shadow_fail_repeat)
if(NOT "alpha.cpp" IN_LIST shadow_fail_repeat)
    message(FATAL_ERROR "Repeat shadow-header failure did not re-run alpha.cpp: ${shadow_fail_repeat}")
endif()
file(REMOVE "${src_dir}/settings.hpp")
_contract_run_tidy(0 shadow_recover)
if(NOT "alpha.cpp" IN_LIST shadow_recover)
    message(FATAL_ERROR "Shadow removal did not re-check alpha.cpp: ${shadow_recover}")
endif()
_contract_run_tidy(0 warm_after_shadow)
if(NOT warm_after_shadow STREQUAL "")
    message(FATAL_ERROR "Expected warm 0-run after shadow recovery, got: ${warm_after_shadow}")
endif()

# 8. Warm-cache __has_include new header added in @rsp-supplied -I directory
#    invalidates alpha.cpp, fails non-zero, and recovers when removed.
file(WRITE "${rsp_inc_dir}/optional_ext.hpp" "// LINT_FAIL\n")
_contract_run_tidy(1 has_include_fail)
if(NOT has_include_fail STREQUAL "alpha.cpp")
    message(FATAL_ERROR "__has_include new header expected alpha.cpp only, got: ${has_include_fail}")
endif()
file(GLOB alpha_ok_opt "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/alpha_*.ok")
if(NOT alpha_ok_opt STREQUAL "")
    message(FATAL_ERROR "__has_include failure left behind a passing stamp: ${alpha_ok_opt}")
endif()
file(REMOVE "${rsp_inc_dir}/optional_ext.hpp")
_contract_run_tidy(0 has_include_recover)
if(NOT has_include_recover STREQUAL "alpha.cpp")
    message(FATAL_ERROR "__has_include recovery expected alpha.cpp only, got: ${has_include_recover}")
endif()

# 9. A failing TU exits non-zero, leaves no passing .ok stamp, fails again on
#    repeat without fixing, and recovers cleanly once fixed.
file(WRITE "${fail_file}" "beta.cpp\n")
_contract_rewrite_preserving_mtime(
    "${src_dir}/beta.cpp"
    "int beta() { return 3; }\n")
_contract_run_tidy(1 fail_runs_first)
if(NOT fail_runs_first STREQUAL "beta.cpp")
    message(FATAL_ERROR "Failure run expected beta.cpp only, got: ${fail_runs_first}")
endif()
file(GLOB beta_ok "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/beta_*.ok")
if(NOT beta_ok STREQUAL "")
    message(FATAL_ERROR "Failing TU left behind a passing stamp: ${beta_ok}")
endif()

_contract_run_tidy(1 fail_runs_repeat)
if(NOT fail_runs_repeat STREQUAL "beta.cpp")
    message(FATAL_ERROR "Repeat failure run expected beta.cpp only, got: ${fail_runs_repeat}")
endif()

file(REMOVE "${fail_file}")
_contract_run_tidy(0 recover_runs)
if(NOT recover_runs STREQUAL "beta.cpp")
    message(FATAL_ERROR "Recovery run expected beta.cpp only, got: ${recover_runs}")
endif()
file(GLOB beta_ok_after "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/beta_*.ok")
list(LENGTH beta_ok_after beta_ok_count)
if(NOT beta_ok_count EQUAL 1)
    message(FATAL_ERROR "Expected recovered beta.cpp .ok stamp, found ${beta_ok_count}")
endif()

# 10. Ambient compiler search-path override (CPATH / CPLUS_INCLUDE_PATH) forces
#     fresh lint from a warm cache, refuses errors discovered via the ambient
#     directory, never caches an ambient pass against later external mutations,
#     and returns cleanly to warm caching once unset.
_contract_run_tidy(0 warm_before_cpath)
if(NOT warm_before_cpath STREQUAL "")
    message(FATAL_ERROR "Expected warm 0-run baseline before CPATH test, got: ${warm_before_cpath}")
endif()
file(WRITE "${ambient_inc_dir}/ambient_opt.hpp" "// LINT_FAIL\n")
set(ENV{CPATH} "${ambient_inc_dir}")
_contract_run_tidy(1 cpath_fail_first)
if(NOT "alpha.cpp" IN_LIST cpath_fail_first)
    message(FATAL_ERROR "CPATH override did not re-run alpha.cpp: ${cpath_fail_first}")
endif()
file(GLOB alpha_ok_cpath "${build_dir}/clang-tidy-stamps/tidy_contract_check/tu/alpha_*.ok")
if(NOT alpha_ok_cpath STREQUAL "")
    message(FATAL_ERROR "CPATH failure left behind a passing stamp: ${alpha_ok_cpath}")
endif()
_contract_run_tidy(1 cpath_fail_repeat)
if(NOT "alpha.cpp" IN_LIST cpath_fail_repeat)
    message(FATAL_ERROR "Repeat CPATH failure did not re-run alpha.cpp: ${cpath_fail_repeat}")
endif()

# An ambient pass writes a non-reusable marker so adding a failure in the same
# unchanged CPATH directory still runs fresh and refuses.
file(WRITE "${ambient_inc_dir}/ambient_opt.hpp" "// benign\n")
_contract_run_tidy(0 cpath_benign_pass)
if(NOT cpath_benign_pass STREQUAL "alpha.cpp;beta.cpp")
    message(FATAL_ERROR "Benign CPATH pass expected fresh run of both TUs, got: ${cpath_benign_pass}")
endif()
file(WRITE "${ambient_inc_dir}/ambient_opt.hpp" "// LINT_FAIL\n")
_contract_run_tidy(1 cpath_external_mutation_fail)
if(NOT "alpha.cpp" IN_LIST cpath_external_mutation_fail)
    message(
        FATAL_ERROR
        "External mutation under active CPATH did not re-run alpha.cpp: ${cpath_external_mutation_fail}")
endif()

unset(ENV{CPATH})
_contract_run_tidy(0 cpath_recover)
if(NOT cpath_recover STREQUAL "alpha.cpp;beta.cpp")
    message(FATAL_ERROR "Unsetting CPATH expected clean re-check of both TUs, got: ${cpath_recover}")
endif()
_contract_run_tidy(0 warm_after_cpath)
if(NOT warm_after_cpath STREQUAL "")
    message(FATAL_ERROR "Expected warm 0-run after CPATH recovery, got: ${warm_after_cpath}")
endif()

# Same positive-to-negative check for CPLUS_INCLUDE_PATH.
set(ENV{CPLUS_INCLUDE_PATH} "${ambient_inc_dir}")
_contract_run_tidy(1 cplus_include_fail)
if(NOT "alpha.cpp" IN_LIST cplus_include_fail)
    message(FATAL_ERROR "CPLUS_INCLUDE_PATH did not re-run alpha.cpp: ${cplus_include_fail}")
endif()
unset(ENV{CPLUS_INCLUDE_PATH})
_contract_run_tidy(0 cplus_include_recover)
if(NOT "alpha.cpp" IN_LIST cplus_include_recover)
    message(FATAL_ERROR "CPLUS_INCLUDE_PATH recovery did not re-check alpha.cpp: ${cplus_include_recover}")
endif()

# 11. Diagnostic WARNINGS_AS_ERRORS=OFF forwards --warnings-as-errors=-* and
#     invalidates warm stamps in both directions so an OFF pass never satisfies
#     an ON gate.
file(WRITE "${src_dir}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.28)
project(ClangTidyStampContract LANGUAGES NONE)
option(TEST_WARNINGS_AS_ERRORS \"Toggle warnings as errors\" ON)
include(\"${RULES_FILE}\")
kamerton_add_clang_tidy_target(
    TARGET tidy_contract_check
    CONFIG_FILE \"\${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy\"
    CLANG_TIDY \"${fake_tidy}\"
    CLANG_TIDY_VERSION \"Fake Clang-Tidy 1.0\"
    WARNINGS_AS_ERRORS \"\${TEST_WARNINGS_AS_ERRORS}\"
    COMMENT \"Running synthetic clang-tidy contract check\"
    SOURCES
        \"\${CMAKE_CURRENT_SOURCE_DIR}/alpha.cpp\"
        \"\${CMAKE_CURRENT_SOURCE_DIR}/beta.cpp\")
")
execute_process(
    COMMAND "${CMAKE_COMMAND}" ${configure_args} -DTEST_WARNINGS_AS_ERRORS=OFF
    RESULT_VARIABLE cfg_off_status
    OUTPUT_VARIABLE cfg_off_stdout
    ERROR_VARIABLE cfg_off_stderr)
if(NOT cfg_off_status EQUAL 0)
    message(FATAL_ERROR "Synthetic OFF configure failed (${cfg_off_status}): ${cfg_off_stdout}${cfg_off_stderr}")
endif()
file(WRITE "${fail_file}" "beta.cpp\n")
_contract_run_tidy(0 werror_off_runs)
if(NOT werror_off_runs STREQUAL "alpha.cpp:no-werror;beta.cpp:no-werror")
    message(FATAL_ERROR "WARNINGS_AS_ERRORS=OFF expected both TUs with --warnings-as-errors=-*, got: ${werror_off_runs}")
endif()
execute_process(
    COMMAND "${CMAKE_COMMAND}" ${configure_args} -DTEST_WARNINGS_AS_ERRORS=ON
    RESULT_VARIABLE cfg_on_status
    OUTPUT_VARIABLE cfg_on_stdout
    ERROR_VARIABLE cfg_on_stderr)
if(NOT cfg_on_status EQUAL 0)
    message(FATAL_ERROR "Synthetic ON reconfigure failed (${cfg_on_status}): ${cfg_on_stdout}${cfg_on_stderr}")
endif()
_contract_run_tidy(1 werror_on_fail)
if(NOT "beta.cpp" IN_LIST werror_on_fail)
    message(FATAL_ERROR "Re-enabling WARNINGS_AS_ERRORS=ON reused an OFF stamp instead of failing beta.cpp: ${werror_on_fail}")
endif()
file(REMOVE "${fail_file}")
_contract_run_tidy(0 werror_on_recover)
if(NOT werror_on_recover STREQUAL "beta.cpp")
    message(FATAL_ERROR "Recovery under WARNINGS_AS_ERRORS=ON expected beta.cpp, got: ${werror_on_recover}")
endif()

file(REMOVE_RECURSE "${case_root}")
message(STATUS "clang-tidy content-keyed stamp contract passed")
