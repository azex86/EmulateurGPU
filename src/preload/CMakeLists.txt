# gpuemu — faux arbre sysfs/procfs/dev + bibliothèque LD_PRELOAD
#
#   gpuemu_fakefs   (statique) : génération et matérialisation de l'arbre émulé
#                                (utilisée aussi par l'outil CLI : fakefs.h)
#   gpuemu_preload  (partagée) : libgpuemu_preload.so, interception libc

add_library(gpuemu_fakefs STATIC
  fakefs_gen.cpp
  fakefs_disk.cpp)
target_include_directories(gpuemu_fakefs PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_fakefs PUBLIC gpuemu_core)

add_library(gpuemu_preload SHARED
  vfs.cpp
  hooks.cpp)
set_target_properties(gpuemu_preload PROPERTIES OUTPUT_NAME gpuemu_preload)
# Cette bibliothèque DÉFINIT open/readlink/realpath... : la fortification des
# en-têtes doit être désactivée, et les attributs nonnull des déclarations libc
# ne doivent pas permettre au compilateur de supprimer nos tests de nullité.
target_compile_options(gpuemu_preload PRIVATE
  -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0
  -fno-delete-null-pointer-checks
  -Wno-nonnull-compare -Wno-deprecated-declarations)
target_link_libraries(gpuemu_preload PRIVATE gpuemu_fakefs gpuemu_core ${CMAKE_DL_LIBS} Threads::Threads)
# libstdc++/libgcc liées statiquement et masquées : la bibliothèque est injectée
# dans des processus qui peuvent embarquer leur propre libstdc++ (conda, etc.).
target_link_options(gpuemu_preload PRIVATE
  -static-libstdc++ -static-libgcc
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/preload.map
  -Wl,-z,nodelete)
set_property(TARGET gpuemu_preload APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/preload.map)
gpuemu_stage_library(gpuemu_preload ${GPUEMU_STAGE_LIB})
