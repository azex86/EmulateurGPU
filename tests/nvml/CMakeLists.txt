# Tests de la NVML émulée et de nvidia-smi.
# À activer depuis tests/CMakeLists.txt avec : add_subdirectory(nvml)
# (ou à la main : tests/nvml/run_tests.sh <dossier_de_build>)

# Application tierce qui charge libnvidia-ml.so.1 par dlopen (aucun lien direct)
add_executable(test_nvml_dlopen test_nvml_dlopen.c)
target_include_directories(test_nvml_dlopen PRIVATE ${CMAKE_SOURCE_DIR}/src/nvml)
target_link_libraries(test_nvml_dlopen PRIVATE ${CMAKE_DL_LIBS})

# Processus factice inscrit dans le segment partagé (comme une appli CUDA émulée)
add_executable(nvml_fake_workload fake_workload.cpp)
target_link_libraries(nvml_fake_workload PRIVATE gpuemu_core)

add_test(NAME nvml_suite
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_tests.sh ${CMAKE_BINARY_DIR}
          $<TARGET_FILE:test_nvml_dlopen> $<TARGET_FILE:nvml_fake_workload>)
set_tests_properties(nvml_suite PROPERTIES TIMEOUT 120)
