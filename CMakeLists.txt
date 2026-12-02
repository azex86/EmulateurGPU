cmake_minimum_required(VERSION 3.20)
project(gpuemu VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# ---------------------------------------------------------------------------
# Le dossier "stage" du build reproduit EXACTEMENT l'arborescence installée :
#   bin/                     gpuemu, gpuemu-cc
#   lib/gpuemu/              libgpuemu_preload.so
#   lib/gpuemu/nvidia/       libcuda.so.1, libcudart.so.12, libnvidia-ml.so.1
#   lib/gpuemu/amd/          libamdhip64.so.7 (+ .so.6), librocm_smi64.so.1
#   lib/gpuemu/opencl/       libOpenCL.so.1
#   lib/gpuemu/bin/          nvidia-smi, rocm-smi, ... (ajoutés au PATH en mode émulé)
#   share/gpuemu/            gpus.json, toolchain CUDA (headers + faux ptxas/fatbinary)
# ---------------------------------------------------------------------------
set(GPUEMU_STAGE ${CMAKE_BINARY_DIR}/stage)
set(GPUEMU_STAGE_BIN     ${GPUEMU_STAGE}/bin)
set(GPUEMU_STAGE_LIB     ${GPUEMU_STAGE}/lib/gpuemu)
set(GPUEMU_STAGE_NVIDIA  ${GPUEMU_STAGE}/lib/gpuemu/nvidia)
set(GPUEMU_STAGE_AMD     ${GPUEMU_STAGE}/lib/gpuemu/amd)
set(GPUEMU_STAGE_OPENCL  ${GPUEMU_STAGE}/lib/gpuemu/opencl)
set(GPUEMU_STAGE_TOOLS   ${GPUEMU_STAGE}/lib/gpuemu/bin)
set(GPUEMU_STAGE_SHARE   ${GPUEMU_STAGE}/share/gpuemu)

add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
                    -fvisibility=hidden -fno-strict-aliasing)

# Les bibliothèques partagées exportent uniquement les symboles marqués GPUEMU_EXPORT.
set(GPUEMU_SHARED_LINK_OPTS -Wl,--no-undefined -Wl,-Bsymbolic-functions)

find_package(Threads REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

# Helper : place une bibliothèque partagée dans un dossier du stage
function(gpuemu_stage_library target dir)
  set_target_properties(${target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${dir}
    RUNTIME_OUTPUT_DIRECTORY ${dir})
  target_link_options(${target} PRIVATE ${GPUEMU_SHARED_LINK_OPTS})
endfunction()

function(gpuemu_stage_tool target dir)
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${dir})
endfunction()

add_subdirectory(src/core)
add_subdirectory(src/ptx)
add_subdirectory(src/cuda)
add_subdirectory(src/nvml)
add_subdirectory(src/nccl)
add_subdirectory(src/opencl)
add_subdirectory(src/hip)
add_subdirectory(src/preload)
add_subdirectory(src/vulkan)
add_subdirectory(src/tools)

# Données partagées (profils + toolchain CUDA de substitution + en-têtes OpenCL)
file(MAKE_DIRECTORY ${GPUEMU_STAGE_SHARE})
add_custom_target(gpuemu_share ALL
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/profiles/gpus.json ${GPUEMU_STAGE_SHARE}/gpus.json
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/share/cuda ${GPUEMU_STAGE_SHARE}/cuda
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/share/opencl ${GPUEMU_STAGE_SHARE}/opencl
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/share/python ${GPUEMU_STAGE_SHARE}/python
  COMMAND ${CMAKE_COMMAND} -E create_symlink ../../../lib/gpuemu/nvidia ${GPUEMU_STAGE_SHARE}/cuda/lib64
  COMMENT "Copie des données partagées gpuemu")

install(DIRECTORY ${GPUEMU_STAGE}/ DESTINATION . USE_SOURCE_PERMISSIONS)

enable_testing()
if(EXISTS ${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt)
  add_subdirectory(tests)
endif()
