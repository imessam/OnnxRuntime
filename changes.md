# Changelog

## Unreleased (`feat/initial-onnx-runtime`)

- Initial standalone repository extracted from `ComputerVision-core`.
- Consumes `imessam/Logger` directly via `libs/Logger` submodule with guarded `Logger::logger` alias.
- Provides `onnx_runtime::onnx_runtime` CMake target (`onnx_rt` namespace, `onnx_runtime/onnx_runtime.hpp`, `onnx_runtime/onnx_types.hpp`) and Python `onnx_runtime_wrapper` package.
- Adds GTest suite, pytest suite, `clang-tidy`, MkDocs docs, and GitHub Actions CI.
