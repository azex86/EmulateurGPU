# gpuemu — tests de la pile HIP (à inclure depuis tests/CMakeLists.txt : add_subdirectory(hip))
# Les tests compilent leurs programmes avec gpuemu-hipcc à l'exécution (run_tests.sh).
set(GPUEMU_HIP_TESTS abi_probe hip_query vecadd reduce_atomics printf_math fp16_warp multitu module_test
    ipc amdgpu_reject rocm_smi amd_smi)
foreach(t ${GPUEMU_HIP_TESTS})
  add_test(NAME hip_${t} COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_tests.sh ${CMAKE_BINARY_DIR} ${t})
  set_tests_properties(hip_${t} PROPERTIES ENVIRONMENT "GPUEMU_GPUS=mi300x:2,rx7900xtx" TIMEOUT 300)
endforeach()
