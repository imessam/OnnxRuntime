#pragma once

#include "onnx_runtime/onnx_types.hpp"
#include <cstdint>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace onnx_rt {

/**
 * @brief Unified ONNX Runtime inference session across detectors, extractors,
 * and depth models.
 *
 * Supports automatic provider fallback (TensorRT V2 with dynamic-batch
 * optimization profiles & FP16 engine cache -> CUDA -> CPU), thread-safe
 * Run() execution, N-D CV_32F input tensors, and zero-cast FP16 I/O.
 */
class OnnxRuntimeSession {
public:
  explicit OnnxRuntimeSession(std::string_view model_path,
                              std::string_view device = "gpu",
                              Provider try_provider = Provider::AUTO,
                              std::string_view trt_cache_path = "",
                              TrtProfileConfig trt_profile = {});

  void warmup(bool run_on_cpu = false);
  void run(const cv::Mat &input_data, std::vector<cv::Mat> &outputs);

  [[nodiscard]] auto getInputShape() const -> std::vector<int64_t>;
  [[nodiscard]] auto getInputName() const -> std::string;
  [[nodiscard]] auto getInputType() const noexcept -> ONNXTensorElementDataType;
  [[nodiscard]] auto getOutputNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto getActiveProvider() const -> std::string;
  [[nodiscard]] auto hasStaticBatchOne() const noexcept -> bool;

private:
  [[nodiscard]] auto getBestProviders(std::string_view device) const
      -> std::vector<std::string>;

  void cacheModelMetadata();
  void appendTensorRtProvider(Ort::SessionOptions &session_options) const;

  [[nodiscard]] static auto resolveDim(int64_t model_dim, int profile_dim,
                                       int fallback_dim) noexcept -> int;

  [[nodiscard]] auto createInputTensor(float *data_f32, size_t element_count,
                                       const std::vector<int64_t> &shape,
                                       std::vector<uint16_t> &fp16_buf) const
      -> Ort::Value;

  std::string my_name_ = "OnnxRuntimeSession";
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_;

  Provider try_provider_{Provider::AUTO};
  std::string trt_cache_path_;
  TrtProfileConfig trt_profile_;
  std::string active_provider_;

  std::vector<int64_t> input_shape_;
  std::string input_name_;
  ONNXTensorElementDataType input_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  std::vector<std::string> output_names_;
  std::vector<const char *> output_name_ptrs_;
  size_t num_outputs_{0};

  static constexpr int DEFAULT_WARMUP_BATCH = 1;
  static constexpr int DEFAULT_FALLBACK_CHANNELS = 3;
  static constexpr int DEFAULT_FALLBACK_SIZE = 224;
  static constexpr int FP16_ELEM_SIZE = 2;
  static constexpr int MIN_INPUT_DIMS = 2;
  static constexpr size_t TENSOR_DIMS_4D = 4U;
  static constexpr size_t BATCH_DIM_IDX = 0U;
  static constexpr size_t CHANNEL_DIM_IDX = 1U;
  static constexpr size_t HEIGHT_DIM_IDX = 2U;
  static constexpr size_t WIDTH_DIM_IDX = 3U;
  static constexpr int MIN_STATIC_BATCH = 1;
  static constexpr const char *TRT_EP_NAME = "TensorrtExecutionProvider";
  static constexpr const char *CUDA_EP_NAME = "CUDAExecutionProvider";
  static constexpr const char *CPU_EP_NAME = "CPUExecutionProvider";
};

} // namespace onnx_rt
