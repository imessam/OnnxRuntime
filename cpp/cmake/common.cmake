include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED)
include(${CMAKE_CURRENT_LIST_DIR}/find_onnxruntime.cmake)
