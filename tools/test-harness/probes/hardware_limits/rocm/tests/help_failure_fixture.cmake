cmake_minimum_required(VERSION 3.29)

# Given matching help text, when the process fails, then it must be rejected.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E echo
          "Usage: rocm-roof-probe --repository-root PATH --evidence-root PATH --report PATH --session-id ID [options]"
  COMMAND_ERROR_IS_FATAL ANY)
cmake_language(EXIT 2)
