#pragma once

#include <cstdint>
#include <onnxruntime_c_api.h>
#include <string>
#include <string_view>
#include <vector>

namespace onnx_rt {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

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

[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;

[[nodiscard]] auto tensor_type_to_string(ONNXTensorElementDataType type)
    -> const char *;
[[nodiscard]] auto shape_to_string(const std::vector<int64_t> &shape)
    -> std::string;

} // namespace onnx_rt
