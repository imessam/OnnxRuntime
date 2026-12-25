#include "onnx_runtime/onnx_types.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>

namespace onnx_rt {

namespace {

class TypesDetail {
public:
  [[nodiscard]] static auto toLower(std::string_view input) -> std::string {
    std::string out(input);
    std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return out;
  }
};

} // namespace

auto providerFromString(std::string_view provider) -> Provider {
  const std::string lower = TypesDetail::toLower(provider);
  if (lower == "auto" || lower.empty()) {
    return Provider::AUTO;
  }
  if (lower == "tensorrt" || lower == "trt") {
    return Provider::TensorRT;
  }
  if (lower == "cuda" || lower == "gpu") {
    return Provider::CUDA;
  }
  if (lower == "cpu") {
    return Provider::CPU;
  }
  throw std::invalid_argument("Unsupported provider '" + std::string(provider) +
                              "'. Expected auto, tensorrt, cuda, or cpu.");
}

auto providerToString(Provider provider) -> std::string_view {
  switch (provider) {
  case Provider::AUTO:
    return "auto";
  case Provider::TensorRT:
    return "tensorrt";
  case Provider::CUDA:
    return "cuda";
  case Provider::CPU:
    return "cpu";
  }
  return "auto";
}

auto tensor_type_to_string(ONNXTensorElementDataType type) -> const char * {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return "float32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    return "float16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    return "float64";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    return "uint8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return "int8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return "int16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return "int32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return "int64";
  default:
    return "unknown";
  }
}

auto shape_to_string(const std::vector<int64_t> &shape) -> std::string {
  std::ostringstream stream;
  stream << "[";
  for (size_t idx = 0U; idx < shape.size(); ++idx) {
    if (idx > 0U) {
      stream << ", ";
    }
    stream << shape[idx];
  }
  stream << "]";
  return stream.str();
}

} // namespace onnx_rt
