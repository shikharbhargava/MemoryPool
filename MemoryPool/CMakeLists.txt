# Find OpenCV package
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_library(MemoryPool SHARED
  src/MemoryBackend.cpp
  src/PoolCore.cpp
  src/ScratchScope.cpp
)

target_include_directories(MemoryPool PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(MemoryPool PUBLIC ${OpenCV_LIBS} Threads::Threads)
target_compile_features(MemoryPool PUBLIC cxx_std_17)
target_compile_options(MemoryPool PRIVATE -Wall -Wextra)

install(TARGETS MemoryPool
  DESTINATION MemoryPool/lib
)
install(DIRECTORY include/
  DESTINATION MemoryPool/include
)