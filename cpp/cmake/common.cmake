include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

include(${CMAKE_CURRENT_LIST_DIR}/find_onnxruntime.cmake)


# OpenCV
find_package(OpenCV 4.0 REQUIRED)
if (OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    include_directories(${OpenCV_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "OpenCV 4.0 not found")
endif ()
# !OpenCV

# Logger
find_package(Logger REQUIRED)
if (Logger_FOUND)
    message(STATUS "Logger version: ${Logger_VERSION}")
    include_directories(${Logger_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "Logger not found")
endif ()
# !Logger

# Threads
find_package(Threads REQUIRED)
if (Threads_FOUND)
    message(STATUS "Threads found")
else()
    message(FATAL_ERROR "Threads not found")
endif ()
# !Threads