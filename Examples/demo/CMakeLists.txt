cmake_minimum_required(VERSION 3.12)

file(GLOB DEMO_SOURCES *.cpp)
file(GLOB EXAMPLE_SOURCES ../src/*.cpp)

add_executable(demo ${DEMO_SOURCES} ${EXAMPLE_SOURCES})
target_include_directories(demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_include_directories(demo PRIVATE ${CMAKE_SOURCE_DIR}/MemoryPool/include)
target_link_libraries(demo PRIVATE MemoryPool)
target_compile_features(demo PRIVATE cxx_std_17)

