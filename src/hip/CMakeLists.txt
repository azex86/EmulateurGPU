# gpuemu — pile HIP / ROCm émulée
#   libamdhip64.so.7 (+ liens .so.6 et .so)  -> ${GPUEMU_STAGE_AMD}
#   rocm-smi, amd-smi, hipcc (lien)          -> ${GPUEMU_STAGE_TOOLS}
#   gpuemu-hipcc                              -> ${GPUEMU_STAGE_BIN}
#   en-têtes HIP de substitution              -> ${GPUEMU_STAGE_SHARE}/hip/include

set(GPUEMU_HIP_GEN_INC ${CMAKE_CURRENT_BINARY_DIR}/include)
# Source unique des types HIP : copiée sous le nom attendu par <hip/hip_runtime_api.h>
configure_file(hip_types.h ${GPUEMU_HIP_GEN_INC}/hip/gpuemu_hip_types.h COPYONLY)

# --- Données partagées (en-têtes + script de compilation) ------------------------
file(GLOB_RECURSE GPUEMU_HIP_SHARE_FILES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/share/hip/*)
set(GPUEMU_HIP_STAMP ${CMAKE_CURRENT_BINARY_DIR}/hip_share.stamp)
add_custom_command(
  OUTPUT ${GPUEMU_HIP_STAMP}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${GPUEMU_STAGE_SHARE}/hip ${GPUEMU_STAGE_BIN} ${GPUEMU_STAGE_TOOLS}
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/share/hip ${GPUEMU_STAGE_SHARE}/hip
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/hip_types.h
          ${GPUEMU_STAGE_SHARE}/hip/include/hip/gpuemu_hip_types.h
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/gpuemu-hipcc ${GPUEMU_STAGE_BIN}/gpuemu-hipcc
  COMMAND ${CMAKE_COMMAND} -E create_symlink ../../../bin/gpuemu-hipcc ${GPUEMU_STAGE_TOOLS}/hipcc
  COMMAND ${CMAKE_COMMAND} -E touch ${GPUEMU_HIP_STAMP}
  DEPENDS ${GPUEMU_HIP_SHARE_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/hip_types.h ${CMAKE_CURRENT_SOURCE_DIR}/gpuemu-hipcc
  COMMENT "Copie des en-têtes HIP et de gpuemu-hipcc")
add_custom_target(gpuemu_hip_share ALL DEPENDS ${GPUEMU_HIP_STAMP})

# --- libamdhip64.so.7 -----------------------------------------------------------
set(GPUEMU_HIP_SOURCES
  hip_device.cpp
  hip_memory.cpp
  hip_stream.cpp
  hip_module.cpp
  hip_spt.cpp
  hip_stubs.cpp)
if(NOT TARGET gpuemu_ptx)
  message(FATAL_ERROR "gpuemu: la cible gpuemu_ptx (moteur PTX, src/ptx) est requise par libamdhip64")
endif()

add_library(gpuemu_hip SHARED ${GPUEMU_HIP_SOURCES})
target_include_directories(gpuemu_hip PRIVATE
  ${CMAKE_SOURCE_DIR}/share/hip/include
  ${GPUEMU_HIP_GEN_INC}
  ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_hip PRIVATE gpuemu_ptx gpuemu_core Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(gpuemu_hip PROPERTIES
  OUTPUT_NAME amdhip64
  VERSION 7.1.52801
  SOVERSION 7
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/libamdhip64.map)
gpuemu_stage_library(gpuemu_hip ${GPUEMU_STAGE_AMD})
# Nœuds de versions identiques à ROCm 7.1 (hip_4.2 ... hip_7.2)
target_link_options(gpuemu_hip PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libamdhip64.map)
add_dependencies(gpuemu_hip gpuemu_hip_share)
# Compatibilité ROCm 6.x : libamdhip64.so.6 -> libamdhip64.so.7
add_custom_command(TARGET gpuemu_hip POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink libamdhip64.so.7 ${GPUEMU_STAGE_AMD}/libamdhip64.so.6
  VERBATIM)

# --- Outils de supervision ---------------------------------------------------------
add_executable(rocm-smi rocm_smi.cpp smi_common.cpp)
target_link_libraries(rocm-smi PRIVATE gpuemu_core)
gpuemu_stage_tool(rocm-smi ${GPUEMU_STAGE_TOOLS})

add_executable(amd-smi amd_smi.cpp smi_common.cpp)
target_link_libraries(amd-smi PRIVATE gpuemu_core)
gpuemu_stage_tool(amd-smi ${GPUEMU_STAGE_TOOLS})
