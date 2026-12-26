# C++ API

Include `onnx_runtime/onnx_runtime.hpp` and `onnx_runtime/onnx_types.hpp` (namespace `onnx_rt`, CMake target `onnx_runtime::onnx_runtime`).

- `Provider`: `AUTO`, `TensorRT`, `CUDA`, `CPU` (`OnnxUtils::providerFromString` returning `std::expected<Provider, OnnxError>`, `OnnxUtils::providerToString`)
- `OnnxError`: `enum class` returned by `OnnxRuntimeSession::create()`, `warmup()`, `run()`, and `OnnxUtils::providerFromString()`
- `TrtProfileConfig`: dynamic-batch optimization profiles for TensorRT V2
- `OnnxRuntimeSession`: `create()`, thread-safe `run()`, `warmup()`, FP16/FP32 I/O, TensorRT engine caching (zero exceptions, zero mutable out-parameters)
- `OnnxUtils`: `errorToString()`, `tensorTypeToString()`, `shapeToString()`
