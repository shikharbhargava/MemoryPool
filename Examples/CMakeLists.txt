# Examples module
find_package(OpenCV REQUIRED)

add_library(Examples STATIC src/Examples.cpp)
target_include_directories(Examples PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(Examples PUBLIC MemoryPool ${OpenCV_LIBS})

add_subdirectory(demo)
