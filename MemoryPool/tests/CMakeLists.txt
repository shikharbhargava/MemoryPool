add_executable(MemoryPool_tests
  scenario_test.cpp
  ownership_test.cpp
  examples_test.cpp
)
target_link_libraries(MemoryPool_tests PRIVATE MemoryPool Examples gtest gtest_main)
target_compile_features(MemoryPool_tests PRIVATE cxx_std_17)

add_executable(MemoryPool_heap_tests heap_test.cpp)
target_link_libraries(MemoryPool_heap_tests PRIVATE MemoryPool gtest gtest_main)

include(GoogleTest)
gtest_discover_tests(MemoryPool_tests DISCOVERY_MODE PRE_TEST)
gtest_discover_tests(MemoryPool_heap_tests DISCOVERY_MODE PRE_TEST)

# MemoryPool<bool> must not compile.
configure_file(compile_fail_bool.cpp.in compile_fail_bool.cpp COPYONLY)
add_library(compile_fail_bool OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_BINARY_DIR}/compile_fail_bool.cpp)
target_link_libraries(compile_fail_bool PRIVATE MemoryPool)
add_test(NAME CompileFail.MemoryPoolBool
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target compile_fail_bool)
set_tests_properties(CompileFail.MemoryPoolBool PROPERTIES WILL_FAIL TRUE)

install(TARGETS MemoryPool_tests MemoryPool_heap_tests
  DESTINATION tests/bin
)