# libcuda.so.1 (API driver) et libcudart.so.12 (API runtime) émulées,
# + l'outil « fatbinary » de la boîte à outils CUDA de substitution.
set(GPUEMU_CUDA_INC ${CMAKE_SOURCE_DIR}/share/cuda/include)

add_library(gpuemu_cuda SHARED driver.cpp fatbin.cpp)
target_include_directories(gpuemu_cuda PRIVATE ${GPUEMU_CUDA_INC} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_cuda PRIVATE gpuemu_ptx gpuemu_core ${CMAKE_DL_LIBS})
set_target_properties(gpuemu_cuda PROPERTIES OUTPUT_NAME cuda SOVERSION 1)
gpuemu_stage_library(gpuemu_cuda ${GPUEMU_STAGE_NVIDIA})

# Deux variantes du runtime : CUDA 12 (libcudart.so.12) et CUDA 13 (libcudart.so.13, utilisée
# par les wheels PyTorch récentes). Symboles versionnés comme le vrai runtime.
foreach(major 12 13)
  set(GPUEMU_CUDART_SONAME "libcudart.so.${major}")
  configure_file(cudart.map.in ${CMAKE_CURRENT_BINARY_DIR}/cudart${major}.map @ONLY)
  add_library(gpuemu_cudart${major} SHARED runtime.cpp)
  target_compile_definitions(gpuemu_cudart${major} PRIVATE GPUEMU_CUDART_MAJOR=${major})
  target_include_directories(gpuemu_cudart${major} PRIVATE ${GPUEMU_CUDA_INC} ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(gpuemu_cudart${major} PRIVATE gpuemu_cuda gpuemu_core ${CMAKE_DL_LIBS})
  target_link_options(gpuemu_cudart${major} PRIVATE -Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/cudart${major}.map
                      -Wl,-soname,libcudart.so.${major})
  # Pas de SOVERSION (éviterait deux liens libcudart.so concurrents) : suffixe et soname explicites
  set_target_properties(gpuemu_cudart${major} PROPERTIES OUTPUT_NAME cudart SUFFIX ".so.${major}" NO_SONAME TRUE
    LINK_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/cudart${major}.map
    BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
  gpuemu_stage_library(gpuemu_cudart${major} ${GPUEMU_STAGE_NVIDIA})
endforeach()
# Le lien de développement libcudart.so pointe vers la variante CUDA 12 (utilisée par gpuemu-cc)
add_custom_target(gpuemu_cudart ALL
  COMMAND ${CMAKE_COMMAND} -E create_symlink libcudart.so.12 ${GPUEMU_STAGE_NVIDIA}/libcudart.so
  DEPENDS gpuemu_cudart12 gpuemu_cudart13)

# Outil fatbinary (appelé par clang via la boîte à outils de substitution)
add_executable(gpuemu_fatbinary fatbin_tool.cpp fatbin.cpp)
target_include_directories(gpuemu_fatbinary PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_fatbinary PRIVATE gpuemu_core)
set_target_properties(gpuemu_fatbinary PROPERTIES OUTPUT_NAME fatbinary
  RUNTIME_OUTPUT_DIRECTORY ${GPUEMU_STAGE_SHARE}/cuda/bin)
add_dependencies(gpuemu_fatbinary gpuemu_share)
add_dependencies(gpuemu_cuda gpuemu_share)
