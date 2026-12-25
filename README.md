# OnnxRuntime

Unified **C++23** (`onnx_rt::OnnxRuntimeSession`, `onnx_rt::OnnxUtils`, `onnx_rt::OnnxError` with `std::expected`) and **Python** (`onnx_runtime_wrapper.OnnxRuntimeSession`) ONNX Runtime inference wrapper supporting TensorRT V2 dynamic-batch profiles, FP16 engine caching, CUDA/CPU fallback, and zero-cast FP16 I/O. Uses [`imessam/Logger`](https://github.com/imessam/Logger) as a git submodule.

## CMake Submodule Usage

```cmake
include(${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime/cpp/src/CMakeLists.txt)
target_link_libraries(my_target PUBLIC onnx_runtime::onnx_runtime)
```

Headers: `#include "onnx_runtime/onnx_runtime.hpp"`, `#include "onnx_runtime/onnx_types.hpp"`.

## Standalone Build & Test

```bash
git clone --recursive https://github.com/imessam/OnnxRuntime.git
cd OnnxRuntime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
pytest
```
