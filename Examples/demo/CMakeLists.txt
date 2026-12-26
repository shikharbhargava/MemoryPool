add_executable(demo demo.cpp)
target_link_libraries(demo PRIVATE Examples ArgParser)

install(TARGETS demo
  DESTINATION demo/bin
)