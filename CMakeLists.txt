cmake_minimum_required(VERSION 3.15...3.31)

project(OnnxRuntimeWrapper VERSION 1.0.0
                           DESCRIPTION "Unified C++20 and Python ONNX Runtime wrapper"
                           LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(ONNXRUNTIME_WRAPPER_IS_STANDALONE TRUE)

option(ENABLE_TESTS "Enable C++ tests" OFF)

include(CTest)
include(CMakePackageConfigHelpers)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cpp/src)

if(ENABLE_TESTS)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cpp/tests)
endif()

set(ONNXRUNTIME_WRAPPER_CMAKE_DIR lib/cmake/OnnxRuntimeWrapper)

install(EXPORT OnnxRuntimeWrapperTargets
  NAMESPACE onnx_runtime::
  DESTINATION ${ONNXRUNTIME_WRAPPER_CMAKE_DIR}
)

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cpp/cmake/OnnxRuntimeWrapperConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/OnnxRuntimeWrapperConfig.cmake
  INSTALL_DESTINATION ${ONNXRUNTIME_WRAPPER_CMAKE_DIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/OnnxRuntimeWrapperConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/OnnxRuntimeWrapperConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/OnnxRuntimeWrapperConfigVersion.cmake
  DESTINATION ${ONNXRUNTIME_WRAPPER_CMAKE_DIR}
)
