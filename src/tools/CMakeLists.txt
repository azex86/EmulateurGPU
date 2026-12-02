# Outil en ligne de commande gpuemu + compilateur CUDA gpuemu-cc
add_executable(gpuemu_cli gpuemu.cpp)
target_link_libraries(gpuemu_cli PRIVATE gpuemu_core gpuemu_fakefs)
set_target_properties(gpuemu_cli PROPERTIES OUTPUT_NAME gpuemu RUNTIME_OUTPUT_DIRECTORY ${GPUEMU_STAGE_BIN})

add_custom_target(gpuemu_cc ALL
  COMMAND ${CMAKE_COMMAND} -E make_directory ${GPUEMU_STAGE_BIN} ${GPUEMU_STAGE_SHARE}/cuda/bin
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/gpuemu-cc ${GPUEMU_STAGE_BIN}/gpuemu-cc
  # « nvcc » de la boîte à outils de substitution (pour CUDA_HOME / les systèmes de build)
  COMMAND ${CMAKE_COMMAND} -E create_symlink ../../../../bin/gpuemu-cc ${GPUEMU_STAGE_SHARE}/cuda/bin/nvcc
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gpuemu-cc gpuemu_share
  COMMENT "Installation de gpuemu-cc")
