cmake_minimum_required(VERSION 3.15...3.31)

find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

add_executable(test_onnx_runtime test_onnx_runtime.cpp)
target_compile_features(test_onnx_runtime PRIVATE cxx_std_23)
target_link_libraries(test_onnx_runtime PRIVATE
  onnx_runtime::onnx_runtime
  Logger::logger
  GTest::gtest_main
)
gtest_discover_tests(test_onnx_runtime)
