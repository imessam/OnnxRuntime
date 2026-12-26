include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

set(ONNXRUNTIME_POSSIBLE_PATHS
  /opt/onnxruntime
  /usr/local/onnxruntime
  ${CMAKE_SOURCE_DIR}/../third_party/onnxruntime
  ${CMAKE_SOURCE_DIR}/../../third_party/onnxruntime
  ${CMAKE_SOURCE_DIR}/third_party/onnxruntime
)

set(ONNXRUNTIME_ROOT_DIR "" CACHE PATH "Path to ONNX Runtime installation")
set(onnxruntime_FOUND FALSE)

if(NOT ONNXRUNTIME_ROOT_DIR STREQUAL "" AND EXISTS "${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime_c_api.h")
  set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
  find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT_DIR}/lib"
    NO_DEFAULT_PATH
  )
  if(ONNXRUNTIME_LIBRARY)
    set(onnxruntime_FOUND TRUE)
    message(STATUS "OnnxRuntime: using ONNX Runtime ${ONNXRUNTIME_LIBRARY}")
  else()
    message(FATAL_ERROR "ONNX Runtime library not found in ${ONNXRUNTIME_ROOT_DIR}/lib")
  endif()
else()
  foreach(ONNXRUNTIME_PATH IN LISTS ONNXRUNTIME_POSSIBLE_PATHS)
    if(EXISTS "${ONNXRUNTIME_PATH}/include/onnxruntime_c_api.h")
      set(ONNXRUNTIME_ROOT_DIR "${ONNXRUNTIME_PATH}" CACHE PATH "ONNX Runtime directory" FORCE)
      set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
      find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS "${ONNXRUNTIME_ROOT_DIR}/lib"
        NO_DEFAULT_PATH
      )
      if(ONNXRUNTIME_LIBRARY)
        set(onnxruntime_FOUND TRUE)
        message(STATUS "OnnxRuntime: discovered ONNX Runtime ${ONNXRUNTIME_LIBRARY}")
        break()
      endif()
    endif()
  endforeach()
endif()

if(NOT onnxruntime_FOUND)
  message(FATAL_ERROR "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT_DIR=<path/to/onnxruntime>.")
endif()

if(NOT TARGET onnxruntime::onnxruntime)
  add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
  )
endif()
