# Given: a fixture that prints the required usage but exits with status 2.
set(fixture "${CMAKE_CURRENT_LIST_DIR}/help_failure_fixture.cmake")

# When: the same help assertion checks that fixture.
execute_process(
  COMMAND "${CMAKE_COMMAND}" "-DROOF_PROBE=${CMAKE_COMMAND}"
          "-DROOF_PROBE_ARGUMENTS=-P;${fixture};--"
          -P "${CMAKE_CURRENT_LIST_DIR}/require_help.cmake"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)

# Then: rejection is specifically the nonzero probe exit, despite matching text.
if("${result}" STREQUAL "0")
  message(FATAL_ERROR "help assertion accepted nonzero exit with matching usage")
endif()
string(FIND "${error}" "probe_help_exit=2" exit_position)
string(FIND "${error}" "Usage: rocm-roof-probe --repository-root PATH" usage_position)
if(exit_position EQUAL -1 OR usage_position EQUAL -1)
  message(FATAL_ERROR "failure control did not reach expected rejection\nstdout=${output}\nstderr=${error}")
endif()
message(STATUS "matching usage with probe_help_exit=2 was rejected")
