#pragma once

#include <cstdint>
#include <expected>
#include <onnxruntime_c_api.h>
#include <span>
#include <string>
#include <string_view>

namespace onnx_rt {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

/**
 * @brief Error codes returned by OnnxUtils and OnnxRuntimeSession.
 */
enum class OnnxError : std::uint8_t {
  InvalidProvider,
  InvalidDevice,
  ModelNotFound,
  SessionInitFailed,
  NoProvidersAvailable,
  EmptyInput,
  InvalidInputType,
  InvalidInputDims,
  InferenceFailed,
  UnsupportedOutputType,
  WarmupFailed,
};

/**
 * @brief Dynamic-batch optimization profile passed to TensorRT V2 provider.
 */
struct TrtProfileConfig {
  int min_batch{1};
  int opt_batch{16};
  int max_batch{32};
  int channels{3};
  int height{0};
  int width{0};
  std::string input_name{"input"};
};

/**
 * @brief Utility class for ONNX Runtime error, provider, and tensor helpers.
 */
class OnnxUtils {
public:
  [[nodiscard]] static constexpr auto errorToString(OnnxError error) noexcept
      -> std::string_view {
    switch (error) {
    case OnnxError::InvalidProvider:
      return "Unsupported ONNX Runtime provider";
    case OnnxError::InvalidDevice:
      return "Unsupported device (expected 'gpu' or 'cpu')";
    case OnnxError::ModelNotFound:
      return "ONNX model file not found";
    case OnnxError::SessionInitFailed:
      return "Failed to initialize ONNX Runtime session";
    case OnnxError::NoProvidersAvailable:
      return "No usable ONNX Runtime execution providers available";
    case OnnxError::EmptyInput:
      return "Input tensor is empty";
    case OnnxError::InvalidInputType:
      return "Input tensor must have CV_32F element type";
    case OnnxError::InvalidInputDims:
      return "Input tensor must have at least 2 dimensions";
    case OnnxError::InferenceFailed:
      return "ONNX Runtime inference failed";
    case OnnxError::UnsupportedOutputType:
      return "Unsupported ONNX Runtime output tensor element type";
    case OnnxError::WarmupFailed:
      return "ONNX Runtime warmup failed";
    }
    return "Unknown ONNX Runtime error";
  }

  [[nodiscard]] static auto providerFromString(std::string_view provider)
      -> std::expected<Provider, OnnxError>;
  [[nodiscard]] static auto providerToString(Provider provider) noexcept
      -> std::string_view;

  [[nodiscard]] static auto
  tensorTypeToString(ONNXTensorElementDataType type) noexcept
      -> std::string_view;
  [[nodiscard]] static auto shapeToString(std::span<const int64_t> shape)
      -> std::string;

private:
  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;
};

} // namespace onnx_rt
