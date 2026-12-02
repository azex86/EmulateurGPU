# Moteur d'exécution PTX (bibliothèque statique, liée dans libcuda, libOpenCL, libamdhip64...)
add_library(gpuemu_ptx STATIC
  parser.cpp
  exec.cpp
  builtins.cpp
  memcheck.cpp)
target_include_directories(gpuemu_ptx PUBLIC ${CMAKE_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_ptx PUBLIC gpuemu_core Threads::Threads m)
# Les modes d'arrondi PTX (.rz/.rm/.rp) utilisent fesetround : interdire au compilateur
# de supposer l'arrondi par défaut. Le moteur est le chemin chaud : -O3.
set_source_files_properties(exec.cpp PROPERTIES COMPILE_OPTIONS "-frounding-math;-O3")
set_source_files_properties(builtins.cpp PROPERTIES COMPILE_OPTIONS "-frounding-math")

# Petit outil de test : exécute un noyau PTX depuis la ligne de commande
add_executable(gpuemu-ptxrun ptxrun.cpp)
target_link_libraries(gpuemu-ptxrun PRIVATE gpuemu_ptx)
set_target_properties(gpuemu-ptxrun PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/test-bin)
