# C++ API

Include `onnx_runtime/onnx_runtime.hpp` and `onnx_runtime/onnx_types.hpp` (namespace `onnx_rt`, CMake target `onnx_runtime::onnx_runtime`).

- `Provider`: `AUTO`, `TensorRT`, `CUDA`, `CPU` (`providerFromString`, `providerToString`)
- `TrtProfileConfig`: dynamic-batch optimization profiles for TensorRT V2
- `OnnxRuntimeSession`: thread-safe `run()`, `warmup()`, FP16/FP32 I/O, TensorRT engine caching
- Helpers: `tensor_type_to_string()`, `shape_to_string()`
