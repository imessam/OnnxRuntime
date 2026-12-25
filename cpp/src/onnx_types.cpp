#include "onnx_runtime/onnx_types.hpp"

#include <logger.h>

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>

namespace onnx_rt {

auto OnnxUtils::toLowerAscii(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto OnnxUtils::providerFromString(std::string_view provider)
    -> std::expected<Provider, OnnxError> {
  const std::string lower = toLowerAscii(provider);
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
  logger::err("OnnxUtils") << "Unsupported provider '" << provider
                           << "'. Expected auto, tensorrt, cuda, or cpu.";
  return std::unexpected(OnnxError::InvalidProvider);
}

auto OnnxUtils::providerToString(Provider provider) noexcept
    -> std::string_view {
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

auto OnnxUtils::tensorTypeToString(ONNXTensorElementDataType type) noexcept
    -> std::string_view {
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

auto OnnxUtils::shapeToString(std::span<const int64_t> shape) -> std::string {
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
