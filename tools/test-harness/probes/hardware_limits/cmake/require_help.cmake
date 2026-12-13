# Given: the real probe executable (or the explicit failure-control fixture)
# and the exact required usage line.
if(NOT DEFINED ROOF_PROBE OR "${ROOF_PROBE}" STREQUAL "")
  message(FATAL_ERROR "ROOF_PROBE executable is required")
endif()
if(NOT DEFINED REQUIRED_USAGE OR "${REQUIRED_USAGE}" STREQUAL "")
  message(FATAL_ERROR "REQUIRED_USAGE text is required")
endif()

# When: the command-line help route executes without measurement arguments.
execute_process(COMMAND "${ROOF_PROBE}" ${ROOF_PROBE_ARGUMENTS} --help
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)

# Then: usage text never substitutes for a successful process exit.
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "probe_help_exit=${result}\nstdout=${output}\nstderr=${error}")
endif()
string(FIND "${output}" "${REQUIRED_USAGE}" usage_position)
if(usage_position EQUAL -1)
  message(FATAL_ERROR "probe help omitted required usage\nstdout=${output}\nstderr=${error}")
endif()
message(STATUS "probe_help_exit=0; ${REQUIRED_USAGE}")
