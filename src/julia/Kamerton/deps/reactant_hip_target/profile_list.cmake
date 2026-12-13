# Sorted input list for the existing llvm-profdata command, not a profiler.
# The existing C++ lifecycle's staging function fixes the C++ family directory;
# it cannot stage this independently owned Reactant profile directory.
get_filename_component(kamerton_repository_root
    "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
set(kamerton_profile_directory
    "${kamerton_repository_root}/build/coverage/julia-reactant-bridge/profiles")
set(kamerton_profile_list
    "${kamerton_repository_root}/build/coverage/julia-reactant-bridge/profile-list.txt")
if(IS_SYMLINK "${kamerton_profile_directory}" OR
   NOT IS_DIRECTORY "${kamerton_profile_directory}")
    message(FATAL_ERROR "Reactant bridge profile directory is absent or aliased")
endif()
get_filename_component(kamerton_real_profile_directory
    "${kamerton_profile_directory}" REALPATH)
if(NOT kamerton_real_profile_directory STREQUAL kamerton_profile_directory)
    message(FATAL_ERROR "Reactant bridge profile directory has an aliased ancestor")
endif()
if(EXISTS "${kamerton_profile_list}" OR IS_SYMLINK "${kamerton_profile_list}")
    message(FATAL_ERROR "Reactant bridge profile list already exists")
endif()
file(GLOB kamerton_profiles LIST_DIRECTORIES false
    "${kamerton_profile_directory}/*.profraw")
if(NOT kamerton_profiles)
    message(FATAL_ERROR "Reactant bridge raw profiles are absent")
endif()
list(SORT kamerton_profiles)
set(kamerton_profile_text "")
foreach(kamerton_profile IN LISTS kamerton_profiles)
    if(IS_SYMLINK "${kamerton_profile}")
        message(FATAL_ERROR "Reactant bridge raw profile is aliased")
    endif()
    string(APPEND kamerton_profile_text "${kamerton_profile}\n")
endforeach()
file(WRITE "${kamerton_profile_list}" "${kamerton_profile_text}")
