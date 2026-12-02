add_test(NAME cuda_end_to_end COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_tests.sh ${CMAKE_BINARY_DIR})
set_tests_properties(cuda_end_to_end PROPERTIES TIMEOUT 600)
