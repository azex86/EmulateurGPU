# gpuemu — implémentation OpenCL complète : libOpenCL.so.1
#
# La bibliothèque REMPLACE le chargeur ICD (trouvée via LD_LIBRARY_PATH) et
# exporte directement toutes les fonctions cl* (mêmes nœuds de version que
# ocl-icd : OPENCL_1.0 ... OPENCL_3.0). Elle reste aussi utilisable comme
# pilote ICD (clIcdGetPlatformIDsKHR + table de répartition dans chaque objet).

set(GPUEMU_OCL_SOURCES
  ocl_platform.cpp
  ocl_queue.cpp
  ocl_memory.cpp
  ocl_program.cpp
  ocl_kernel.cpp
  ocl_dispatch.cpp)

if(NOT TARGET gpuemu_ptx)
  message(WARNING "gpuemu OpenCL : cible gpuemu_ptx (moteur PTX) absente, libOpenCL.so.1 non construite")
  return()
endif()

add_library(gpuemu_opencl SHARED ${GPUEMU_OCL_SOURCES})
set_target_properties(gpuemu_opencl PROPERTIES
  OUTPUT_NAME OpenCL
  SOVERSION 1
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/libOpenCL.map)
target_include_directories(gpuemu_opencl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(gpuemu_opencl PRIVATE
  GPUEMU_OPENCL_SOURCE_HEADER_DIR="${CMAKE_SOURCE_DIR}/share/opencl")
target_link_libraries(gpuemu_opencl PRIVATE gpuemu_core gpuemu_ptx Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(gpuemu_opencl PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libOpenCL.map)
gpuemu_stage_library(gpuemu_opencl ${GPUEMU_STAGE_OPENCL})

# En-tête des fonctions intégrées OpenCL C, copié dans le stage avec la bibliothèque
# (la cible globale gpuemu_share le fait aussi ; celle-ci suffit pour « ninja gpuemu_opencl »).
add_custom_target(gpuemu_opencl_header
  COMMAND ${CMAKE_COMMAND} -E make_directory ${GPUEMU_STAGE_SHARE}/opencl
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/share/opencl/gpuemu_opencl.h
          ${GPUEMU_STAGE_SHARE}/opencl/gpuemu_opencl.h
  COMMENT "Copie de gpuemu_opencl.h")
add_dependencies(gpuemu_opencl gpuemu_opencl_header)

# ---------------------------------------------------------------------------
# Programmes de test (tests/opencl/ocl_*.c). Sans RPATH : on les lance avec
#   GPUEMU_GPUS=... LD_LIBRARY_PATH=<build>/stage/lib/gpuemu/opencl ./ocl_xxx
# ce qui vérifie le scénario « remplacement du chargeur ».
# ---------------------------------------------------------------------------
file(GLOB GPUEMU_OCL_TESTS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/opencl/ocl_*.c)
set(GPUEMU_OCL_TEST_TARGETS)
foreach(src ${GPUEMU_OCL_TESTS})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/tests/opencl)
  target_link_libraries(${name} PRIVATE gpuemu_opencl m)
  set_target_properties(${name} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests/opencl
    SKIP_BUILD_RPATH ON)
  list(APPEND GPUEMU_OCL_TEST_TARGETS ${name})
endforeach()
add_custom_target(opencl_tests DEPENDS ${GPUEMU_OCL_TEST_TARGETS})
