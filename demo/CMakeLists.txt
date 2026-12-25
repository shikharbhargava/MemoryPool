cmake_minimum_required(VERSION 3.12)

file(GLOB DEMO_SOURCES *.cpp)

add_executable(demo ${DEMO_SOURCES})
target_include_directories(demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../MemoryPool/include)
target_link_libraries(demo PRIVATE MemoryPool)
target_compile_features(demo PRIVATE cxx_std_17)
