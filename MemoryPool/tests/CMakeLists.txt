cmake_minimum_required(VERSION 3.12)

file(GLOB_RECURSE TEST_SOURCES *.cpp)

add_executable(MemoryPool_tests ${TEST_SOURCES})

target_include_directories(MemoryPool_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(MemoryPool_tests PRIVATE MemoryPool gtest gtest_main)

target_compile_features(MemoryPool_tests PRIVATE cxx_std_17)

add_test(NAME MemoryPool_Tests COMMAND MemoryPool_tests)
