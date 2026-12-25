file(GLOB_RECURSE MEMORY_POOL_SOURCES src/*.cpp)

# Find OpenCV package
find_package(OpenCV REQUIRED)

add_library(MemoryPool SHARED ${MEMORY_POOL_SOURCES})

target_include_directories(MemoryPool PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(MemoryPool PUBLIC ${OpenCV_LIBS})

target_compile_features(MemoryPool PUBLIC cxx_std_17)

# add_subdirectory(tests)