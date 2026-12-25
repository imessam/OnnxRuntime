cmake_minimum_required(VERSION 3.15...3.31)

get_filename_component(_ort_wrapper_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include(${_ort_wrapper_root}/libs/CMakeLists.txt)

if(NOT TARGET onnx_runtime_wrapper)
  find_package(Threads REQUIRED)
  find_package(OpenCV REQUIRED)

  include(${_ort_wrapper_root}/cpp/cmake/find_onnxruntime.cmake)

  add_library(onnx_runtime_wrapper STATIC
    ${CMAKE_CURRENT_LIST_DIR}/onnx_types.cpp
    ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  )
  add_library(onnx_runtime::onnx_runtime ALIAS onnx_runtime_wrapper)

  target_compile_features(onnx_runtime_wrapper PUBLIC cxx_std_20)

  target_include_directories(onnx_runtime_wrapper PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${OpenCV_INCLUDE_DIRS}>
    $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(onnx_runtime_wrapper PUBLIC
    Logger::logger
    ${ONNXRUNTIME_LIBRARY}
    ${OpenCV_LIBS}
    Threads::Threads
  )

  if(ONNXRUNTIME_WRAPPER_IS_STANDALONE)
    set(_ort_install_targets onnx_runtime_wrapper)
    if(TARGET external_logger)
      list(APPEND _ort_install_targets external_logger)
    endif()
    install(TARGETS ${_ort_install_targets}
      EXPORT OnnxRuntimeWrapperTargets
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib
      RUNTIME DESTINATION bin
      INCLUDES DESTINATION include
    )
    install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
      DESTINATION include
    )
  endif()
endif()
