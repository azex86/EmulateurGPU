# Bibliothèque statique commune : profils, configuration, état partagé, journalisation.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/profiles/gpus.json)
file(READ ${CMAKE_SOURCE_DIR}/profiles/gpus.json GPUEMU_JSON)
configure_file(builtin_profiles.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/builtin_profiles.cpp @ONLY)

add_library(gpuemu_core STATIC
  common.cpp
  json.cpp
  profile.cpp
  devices.cpp
  shared_state.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/builtin_profiles.cpp)
target_include_directories(gpuemu_core PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(gpuemu_core PUBLIC Threads::Threads)
