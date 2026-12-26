#include "onnx_runtime/onnx_runtime.hpp"

#include <logger.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <exception>
#include <filesystem>
#include <thread>
#include <utility>

namespace onnx_rt {

OnnxRuntimeSession::OnnxRuntimeSession(PrivateTag /*tag*/,
                                       Provider try_provider,
                                       std::string_view trt_cache_path,
                                       TrtProfileConfig trt_profile)
    : memory_info_(
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      try_provider_(try_provider), trt_cache_path_(trt_cache_path),
      trt_profile_(std::move(trt_profile)) {}

auto OnnxRuntimeSession::create(std::string_view model_path,
                                std::string_view device, Provider try_provider,
                                std::string_view trt_cache_path,
                                TrtProfileConfig trt_profile)
    -> std::expected<std::unique_ptr<OnnxRuntimeSession>, OnnxError> {

  try {
    auto session = std::make_unique<OnnxRuntimeSession>(
        PrivateTag{}, try_provider, trt_cache_path, std::move(trt_profile));

    auto init_res = session->init(model_path, device);

    if (!init_res) {
      return std::unexpected(init_res.error());
    }

    return session;

  } catch (const std::exception &exc) {
    logger::err("OnnxRuntimeSession") << "Failed to construct session for '"
                                      << model_path << "': " << exc.what();
    return std::unexpected(OnnxError::SessionInitFailed);
  }
}

auto OnnxRuntimeSession::init(std::string_view model_path,
                              std::string_view device)
    -> std::expected<void, OnnxError> {

  logger::info(my_name_) << "Creating session for " << model_path << " on "
                         << device;

  const std::string dev_lower = toLowerAscii(device);

  if (dev_lower != "gpu" && dev_lower != "cpu") {
    logger::err(my_name_) << "Unsupported device '" << device
                          << "'. Expected 'gpu' or 'cpu'.";
    return std::unexpected(OnnxError::InvalidDevice);
  }

  if (!std::filesystem::exists(model_path)) {
    logger::err(my_name_) << "Model not found: " << model_path;
    return std::unexpected(OnnxError::ModelNotFound);
  }

  const auto candidates = getBestProviders(dev_lower);
  if (candidates.empty()) {
    logger::err(my_name_) << "No execution providers available";
    return std::unexpected(OnnxError::NoProvidersAvailable);
  }

  const std::string model_path_str(model_path);
  bool initialized = false;
  std::string last_error;

  for (const auto &ep_name : candidates) {
    auto opts_res = buildSessionOptions(ep_name);
    if (!opts_res) {
      last_error = std::string(OnnxUtils::errorToString(opts_res.error()));
      logger::warn(my_name_) << "Provider " << ep_name << " options failed ("
                             << last_error << "); trying next provider";
      continue;
    }

    try {
      session_ = std::make_unique<Ort::Session>(
          sharedOrtEnv(), model_path_str.c_str(), *opts_res);
      active_provider_ = ep_name;
      initialized = true;
      break;
    } catch (const std::exception &exc) {
      last_error = exc.what();
      logger::warn(my_name_) << "Provider " << ep_name << " failed ("
                             << last_error << "); trying next provider";
    }
  }

  if (!initialized) {
    logger::err(my_name_) << "Failed to load model even on CPU: " << last_error;
    return std::unexpected(OnnxError::SessionInitFailed);
  }

  auto meta_res = cacheModelMetadata();
  if (!meta_res) {
    return std::unexpected(meta_res.error());
  }

  logger::info(my_name_) << "Loaded " << model_path_str
                         << " with provider=" << active_provider_
                         << " input=" << input_name_
                         << " shape=" << OnnxUtils::shapeToString(input_shape_)
                         << " type="
                         << OnnxUtils::tensorTypeToString(input_type_);
  return {};
}

auto OnnxRuntimeSession::getBestProviders(std::string_view device) const
    -> std::vector<std::string> {

  logger::info(my_name_) << "Getting best providers for " << device;

  if (device == "cpu" || try_provider_ == Provider::CPU) {
    return {CPU_EP_NAME};
  }

  const auto available = Ort::GetAvailableProviders();
  auto has_provider = [&available](const char *name) -> bool {
    return std::ranges::find(available, std::string(name)) != available.end();
  };

  std::vector<std::string> selected;
  if (try_provider_ == Provider::CUDA) {
    if (has_provider(CUDA_EP_NAME)) {
      selected.emplace_back(CUDA_EP_NAME);
    }
  } else {
    if (has_provider(TRT_EP_NAME)) {
      selected.emplace_back(TRT_EP_NAME);
    }
    if (has_provider(CUDA_EP_NAME)) {
      selected.emplace_back(CUDA_EP_NAME);
    }
  }
  selected.emplace_back(CPU_EP_NAME);

  return selected;
}

auto OnnxRuntimeSession::buildSessionOptions(std::string_view ep_name) const
    -> std::expected<Ort::SessionOptions, OnnxError> {

  logger::info(my_name_) << "Building session options for " << ep_name;

  try {
    Ort::SessionOptions session_options;
    const unsigned int hw_threads = std::thread::hardware_concurrency();
    if (hw_threads > 0U) {
      session_options.SetIntraOpNumThreads(static_cast<int>(hw_threads));
    }
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (ep_name == CUDA_EP_NAME) {
      OrtCUDAProviderOptions cuda_opts{};
      session_options.AppendExecutionProvider_CUDA(cuda_opts);
      return session_options;
    }

    if (ep_name == TRT_EP_NAME) {
      OrtTensorRTProviderOptionsV2 *raw_opts = nullptr;
      if (OrtStatus *create_status =
              Ort::GetApi().CreateTensorRTProviderOptions(&raw_opts);
          create_status != nullptr) {
        logger::err(my_name_) << "CreateTensorRTProviderOptions failed: "
                              << Ort::GetApi().GetErrorMessage(create_status);
        Ort::GetApi().ReleaseStatus(create_status);
        return std::unexpected(OnnxError::SessionInitFailed);
      }

      std::unique_ptr<OrtTensorRTProviderOptionsV2,
                      decltype(&OnnxRuntimeSession::releaseTrtOptions)>
          trt_opts(raw_opts, &OnnxRuntimeSession::releaseTrtOptions);

      std::vector<const char *> keys{"trt_fp16_enable"};
      std::vector<const char *> values{"1"};

      std::string cache_dir;
      if (!trt_cache_path_.empty()) {
        std::filesystem::create_directories(trt_cache_path_);
        cache_dir = trt_cache_path_;
        keys.push_back("trt_engine_cache_enable");
        values.push_back("1");
        keys.push_back("trt_engine_cache_path");
        values.push_back(cache_dir.c_str());
      }

      std::string min_spec;
      std::string opt_spec;
      std::string max_spec;
      if (trt_profile_.height > 0 && trt_profile_.width > 0 &&
          trt_profile_.channels > 0 && !trt_profile_.input_name.empty()) {
        min_spec = formatShapeSpec(
            trt_profile_.input_name, trt_profile_.min_batch,
            trt_profile_.channels, trt_profile_.height, trt_profile_.width);
        opt_spec = formatShapeSpec(
            trt_profile_.input_name, trt_profile_.opt_batch,
            trt_profile_.channels, trt_profile_.height, trt_profile_.width);
        max_spec = formatShapeSpec(
            trt_profile_.input_name, trt_profile_.max_batch,
            trt_profile_.channels, trt_profile_.height, trt_profile_.width);
        keys.push_back("trt_profile_min_shapes");
        values.push_back(min_spec.c_str());
        keys.push_back("trt_profile_opt_shapes");
        values.push_back(opt_spec.c_str());
        keys.push_back("trt_profile_max_shapes");
        values.push_back(max_spec.c_str());
      }

      if (OrtStatus *update_status =
              Ort::GetApi().UpdateTensorRTProviderOptions(
                  trt_opts.get(), keys.data(), values.data(), keys.size());
          update_status != nullptr) {
        logger::err(my_name_) << "UpdateTensorRTProviderOptions failed: "
                              << Ort::GetApi().GetErrorMessage(update_status);
        Ort::GetApi().ReleaseStatus(update_status);
        return std::unexpected(OnnxError::SessionInitFailed);
      }

      session_options.AppendExecutionProvider_TensorRT_V2(*trt_opts);
    }

    return session_options;
  } catch (const std::exception &exc) {
    logger::err(my_name_) << "Session options error for " << ep_name << ": "
                          << exc.what();
    return std::unexpected(OnnxError::SessionInitFailed);
  }
}

auto OnnxRuntimeSession::cacheModelMetadata()
    -> std::expected<void, OnnxError> {

  logger::info(my_name_) << "Caching model metadata";

  try {
    Ort::AllocatorWithDefaultOptions allocator;
#if ORT_API_VERSION <= 11
    input_name_ = session_->GetInputName(0U, allocator);
#else
    auto input_name_alloc = session_->GetInputNameAllocated(0U, allocator);
    input_name_ = input_name_alloc.get();
#endif

    auto input_type_info = session_->GetInputTypeInfo(0U);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = input_tensor_info.GetShape();
    input_type_ = input_tensor_info.GetElementType();

    num_outputs_ = session_->GetOutputCount();
    output_names_.clear();
    output_name_ptrs_.clear();
    output_names_.reserve(num_outputs_);
    output_name_ptrs_.reserve(num_outputs_);

    for (size_t idx = 0U; idx < num_outputs_; ++idx) {
#if ORT_API_VERSION <= 11
      std::string out_name = session_->GetOutputName(idx, allocator);
#else
      auto out_name_alloc = session_->GetOutputNameAllocated(idx, allocator);
      std::string out_name = out_name_alloc.get();
#endif
      output_names_.emplace_back(out_name);
      auto out_type_info = session_->GetOutputTypeInfo(idx);
      auto out_info = out_type_info.GetTensorTypeAndShapeInfo();
      logger::info(my_name_)
          << "Output " << idx << ": name=" << out_name
          << " shape=" << OnnxUtils::shapeToString(out_info.GetShape())
          << " type="
          << OnnxUtils::tensorTypeToString(out_info.GetElementType());
    }
    for (const auto &name : output_names_) {
      output_name_ptrs_.push_back(name.c_str());
    }
    return {};
  } catch (const std::exception &exc) {
    logger::err(my_name_) << "Failed to read model metadata: " << exc.what();
    return std::unexpected(OnnxError::SessionInitFailed);
  }
}

auto OnnxRuntimeSession::prepareBuffers(const cv::Mat &input_data) const
    -> std::expected<PreparedBuffers, OnnxError> {

  logger::info(my_name_) << "Preparing buffers for input tensor";

  if (input_data.empty()) {
    logger::err(my_name_) << "run() received empty input tensor";
    return std::unexpected(OnnxError::EmptyInput);
  }
  if (input_data.dims < MIN_INPUT_DIMS) {
    logger::err(my_name_) << "run() input must have dims >= 2, got "
                          << input_data.dims;
    return std::unexpected(OnnxError::InvalidInputDims);
  }
  if (input_data.type() != CV_32F) {
    logger::err(my_name_) << "run() input must have type CV_32F";
    return std::unexpected(OnnxError::InvalidInputType);
  }

  cv::Mat contiguous =
      input_data.isContinuous() ? input_data : input_data.clone();
  PreparedBuffers buffers;

  buffers.shape.reserve(static_cast<size_t>(contiguous.dims));

  for (int dim_idx = 0; dim_idx < contiguous.dims; ++dim_idx) {
    buffers.shape.push_back(static_cast<int64_t>(contiguous.size[dim_idx]));
  }

  const auto count_res = elementCountFromShape(buffers.shape);
  if (!count_res) {
    return std::unexpected(count_res.error());
  }

  const size_t element_count = *count_res;

  if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    cv::Mat f32_mat(1, static_cast<int>(element_count), CV_32F,
                    contiguous.data);
    cv::Mat fp16_mat;
    cv::convertFp16(f32_mat, fp16_mat);
    buffers.fp16_data.resize(element_count);
    std::memcpy(buffers.fp16_data.data(), fp16_mat.data,
                element_count * static_cast<size_t>(FP16_ELEM_SIZE));
  } else {
    buffers.float_data.resize(element_count);
    std::memcpy(buffers.float_data.data(), contiguous.data,
                element_count * sizeof(float));
  }

  return buffers;
}

auto OnnxRuntimeSession::warmup(bool run_on_cpu)
    -> std::expected<void, OnnxError> {

  logger::info(my_name_) << "Warming up the session";

  if (!run_on_cpu && active_provider_ == CPU_EP_NAME) {
    return {};
  }
  if (input_shape_.size() != TENSOR_DIMS_4D) {
    return {};
  }

  const int channels =
      resolveDim(input_shape_[CHANNEL_DIM_IDX], trt_profile_.channels,
                 DEFAULT_FALLBACK_CHANNELS);
  const int height = resolveDim(input_shape_[HEIGHT_DIM_IDX],
                                trt_profile_.height, DEFAULT_FALLBACK_SIZE);
  const int width = resolveDim(input_shape_[WIDTH_DIM_IDX], trt_profile_.width,
                               DEFAULT_FALLBACK_SIZE);

  const std::array<int, 4> dims{DEFAULT_WARMUP_BATCH, channels, height, width};
  const cv::Mat dummy(4, dims.data(), CV_32F, cv::Scalar(0.0F));
  const auto run_res = run(dummy);

  if (!run_res) {
    logger::err(my_name_) << "Warmup failed: "
                          << OnnxUtils::errorToString(run_res.error());
    return std::unexpected(OnnxError::WarmupFailed);
  }

  return {};
}

auto OnnxRuntimeSession::run(const cv::Mat &input_data) const
    -> std::expected<std::vector<cv::Mat>, OnnxError> {

  logger::info(my_name_) << "Running inference";

  auto buffers_res = prepareBuffers(input_data);
  if (!buffers_res) {
    return std::unexpected(buffers_res.error());
  }

  PreparedBuffers buffers = std::move(*buffers_res);

  try {
    Ort::Value input_tensor{nullptr};

    if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      input_tensor = Ort::Value::CreateTensor(
          memory_info_, static_cast<void *>(buffers.fp16_data.data()),
          buffers.fp16_data.size() * static_cast<size_t>(FP16_ELEM_SIZE),
          buffers.shape.data(), buffers.shape.size(),
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    } else {
      input_tensor = Ort::Value::CreateTensor<float>(
          memory_info_, buffers.float_data.data(), buffers.float_data.size(),
          buffers.shape.data(), buffers.shape.size());
    }

    const char *in_name_ptr = input_name_.c_str();
    auto out_tensors =
        session_->Run(Ort::RunOptions{nullptr}, &in_name_ptr, &input_tensor, 1U,
                      output_name_ptrs_.data(), output_name_ptrs_.size());

    std::vector<cv::Mat> outputs;
    outputs.reserve(out_tensors.size());

    for (const auto &out_val : out_tensors) {

      auto info = out_val.GetTensorTypeAndShapeInfo();
      const auto shape = info.GetShape();
      const auto elem_type = info.GetElementType();

      if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {

        auto mat_res = matFromFp16Output(out_val, shape);
        if (!mat_res) {
          return std::unexpected(mat_res.error());
        }

        outputs.push_back(std::move(*mat_res));

      } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {

        auto mat_res = matFromFloatOutput(out_val, shape);
        if (!mat_res) {
          return std::unexpected(mat_res.error());
        }

        outputs.push_back(std::move(*mat_res));
      } else {
        logger::err(my_name_) << "Unsupported output type: "
                              << OnnxUtils::tensorTypeToString(elem_type);
        return std::unexpected(OnnxError::UnsupportedOutputType);
      }
    }

    return outputs;

  } catch (const std::exception &exc) {
    logger::err(my_name_) << "Inference failed: " << exc.what();
    return std::unexpected(OnnxError::InferenceFailed);
  }
}

auto OnnxRuntimeSession::resolveDim(int64_t model_dim, int profile_dim,
                                    int fallback_dim) noexcept -> int {

  if (model_dim > 0) {
    return static_cast<int>(model_dim);
  }
  if (profile_dim > 0) {
    return profile_dim;
  }
  return fallback_dim;
}

auto OnnxRuntimeSession::toLowerAscii(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto OnnxRuntimeSession::formatShapeSpec(std::string_view input_name,
                                         int batch_size, int channels,
                                         int height, int width) -> std::string {
  return std::string(input_name) + ":" + std::to_string(batch_size) + "x" +
         std::to_string(channels) + "x" + std::to_string(height) + "x" +
         std::to_string(width);
}

auto OnnxRuntimeSession::elementCountFromShape(std::span<const int64_t> shape)
    -> std::expected<size_t, OnnxError> {

  size_t total = 1U;

  for (int64_t dim : shape) {

    if (dim <= 0) {
      logger::err("OnnxRuntimeSession")
          << "Dynamic or invalid tensor dimension: " << dim;
      return std::unexpected(OnnxError::InvalidInputDims);
    }

    total *= static_cast<size_t>(dim);
  }

  return total;
}

auto OnnxRuntimeSession::matFromFloatOutput(const Ort::Value &out_val,
                                            std::span<const int64_t> shape)
    -> std::expected<cv::Mat, OnnxError> {

  const auto total_res = elementCountFromShape(shape);

  if (!total_res) {
    return std::unexpected(total_res.error());
  }

  std::vector<int> sizes;
  sizes.reserve(shape.size());

  for (int64_t dim : shape) {
    sizes.push_back(static_cast<int>(dim));
  }

  cv::Mat result(static_cast<int>(sizes.size()), sizes.data(), CV_32F);
  const auto *src = out_val.GetTensorData<float>();

  std::memcpy(result.data, src, (*total_res) * sizeof(float));

  return result;
}

auto OnnxRuntimeSession::matFromFp16Output(const Ort::Value &out_val,
                                           std::span<const int64_t> shape)
    -> std::expected<cv::Mat, OnnxError> {

  const auto total_res = elementCountFromShape(shape);
  if (!total_res) {
    return std::unexpected(total_res.error());
  }

  const size_t total = *total_res;
  std::vector<uint16_t> fp16_data(total);
  const void *raw_src = out_val.GetTensorRawData();
  std::memcpy(fp16_data.data(), raw_src,
              total * static_cast<size_t>(FP16_ELEM_SIZE));

  cv::Mat fp16_mat(1, static_cast<int>(total), CV_16S, fp16_data.data());
  cv::Mat flat_f32;
  cv::convertFp16(fp16_mat, flat_f32);

  std::vector<int> sizes;
  sizes.reserve(shape.size());
  for (int64_t dim : shape) {
    sizes.push_back(static_cast<int>(dim));
  }

  cv::Mat result(static_cast<int>(sizes.size()), sizes.data(), CV_32F);
  std::memcpy(result.data, flat_f32.data, total * sizeof(float));
  return result;
}

void OnnxRuntimeSession::releaseTrtOptions(
    OrtTensorRTProviderOptionsV2 *opts) noexcept {

  if (opts != nullptr) {
    Ort::GetApi().ReleaseTensorRTProviderOptions(opts);
  }
}

auto OnnxRuntimeSession::sharedOrtEnv() -> Ort::Env & {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "OnnxRuntimeWrapper");
  return env;
}

auto OnnxRuntimeSession::getInputShape() const -> std::vector<int64_t> {
  return input_shape_;
}

auto OnnxRuntimeSession::getInputName() const -> std::string {
  return input_name_;
}

auto OnnxRuntimeSession::getInputType() const noexcept
    -> ONNXTensorElementDataType {
  return input_type_;
}

auto OnnxRuntimeSession::getOutputNames() const
    -> const std::vector<std::string> & {
  return output_names_;
}

auto OnnxRuntimeSession::getActiveProvider() const -> std::string {
  return active_provider_;
}

auto OnnxRuntimeSession::hasStaticBatchOne() const noexcept -> bool {
  return !input_shape_.empty() &&
         input_shape_[BATCH_DIM_IDX] == MIN_STATIC_BATCH;
}

} // namespace onnx_rt
