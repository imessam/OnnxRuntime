# Changelog

## Unreleased (`feat/initial-onnx-runtime`)

- Initial standalone repository extracted from `ComputerVision-core`.
- Provides `onnx_runtime::onnx_runtime` CMake target (`onnx_rt` namespace) and Python `onnx_runtime_wrapper` package using `imessam/Logger`.
- **refactor:** upgrade to C++23 (`cxx_std_23`), restore `cpp/cmake/common.cmake`, introduce `enum class OnnxError` and `OnnxUtils`, switch `OnnxRuntimeSession` to `create()` / `std::expected` with zero exceptions, zero mutable out-parameters, and zero anonymous namespaces.
