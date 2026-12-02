# libnccl.so.2 de substitution : collectives NCCL réalisées par le CPU (mémoire partagée entre processus)
add_library(gpuemu_nccl SHARED nccl.cpp)
target_link_libraries(gpuemu_nccl PRIVATE Threads::Threads ${CMAKE_DL_LIBS} rt)
target_compile_options(gpuemu_nccl PRIVATE -fvisibility=hidden -O2)
set_target_properties(gpuemu_nccl PROPERTIES
  OUTPUT_NAME nccl
  SUFFIX ".so.2"
  NO_SONAME ON)
# libstdc++ liée statiquement mais entièrement masquée : la bibliothèque est préchargée avec
# RTLD_GLOBAL avant PyTorch, ses symboles C++ ne doivent pas se substituer à ceux du processus.
target_link_options(gpuemu_nccl PRIVATE -Wl,-soname,libnccl.so.2 -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nccl.map)
set_property(TARGET gpuemu_nccl APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/nccl.map)
gpuemu_stage_library(gpuemu_nccl ${GPUEMU_STAGE_NVIDIA})
