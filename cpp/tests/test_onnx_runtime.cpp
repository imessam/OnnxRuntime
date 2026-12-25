#include "onnx_runtime/onnx_runtime.hpp"
#include "synthetic_onnx.hpp"
#include <logger.h>

#include <array>
#include <atomic>
#include <filesystem>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

class OnnxRuntimeTest : public ::testing::Test {
protected:
  [[nodiscard]] static auto tempDir() -> std::filesystem::path {
    return std::filesystem::temp_directory_path() / "onnx_rt_cpp_tests";
  }
};

TEST_F(OnnxRuntimeTest, ParsesAndFormatsProviders) {
  using onnx_rt::OnnxError;
  using onnx_rt::OnnxUtils;
  using onnx_rt::Provider;

  EXPECT_EQ(OnnxUtils::providerFromString("auto").value(), Provider::AUTO);
  EXPECT_EQ(OnnxUtils::providerFromString("TensorRT").value(),
            Provider::TensorRT);
  EXPECT_EQ(OnnxUtils::providerFromString("trt").value(), Provider::TensorRT);
  EXPECT_EQ(OnnxUtils::providerFromString("cuda").value(), Provider::CUDA);
  EXPECT_EQ(OnnxUtils::providerFromString("CPU").value(), Provider::CPU);
  EXPECT_EQ(OnnxUtils::providerToString(Provider::TensorRT), "tensorrt");
  EXPECT_EQ(OnnxUtils::providerFromString("rocm").error(),
            OnnxError::InvalidProvider);
  EXPECT_FALSE(OnnxUtils::errorToString(OnnxError::InvalidProvider).empty());
}

TEST_F(OnnxRuntimeTest, RejectsInvalidDeviceAndMissingModel) {
  using onnx_rt::OnnxError;
  using onnx_rt::OnnxRuntimeSession;
  using onnx_rt::Provider;

  const auto bad_dev =
      OnnxRuntimeSession::create("missing.onnx", "tpu", Provider::CPU);
  ASSERT_FALSE(bad_dev.has_value());
  EXPECT_EQ(bad_dev.error(), OnnxError::InvalidDevice);

  const auto missing = OnnxRuntimeSession::create(
      "/tmp/definitely_missing_onnx_rt.onnx", "cpu", Provider::CPU);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error(), OnnxError::ModelNotFound);
}

TEST_F(OnnxRuntimeTest, DynamicFp32AndFp16Inference) {
  using onnx_rt::OnnxRuntimeSession;
  using onnx_rt::Provider;
  using onnx_rt::TrtProfileConfig;

  const auto dir = tempDir();
  const auto path_f32 = fe_test::writeSyntheticOnnx(
      dir / "dyn_f32.onnx", 8, 8, true, false, "Identity", {3, 8, 8});
  const auto path_f16 = fe_test::writeSyntheticOnnx(
      dir / "dyn_f16.onnx", 8, 8, true, true, "Identity", {3, 8, 8});

  TrtProfileConfig profile;
  profile.height = 8;
  profile.width = 8;
  auto sess32_res =
      OnnxRuntimeSession::create(path_f32, "cpu", Provider::CPU, "", profile);
  ASSERT_TRUE(sess32_res.has_value());
  auto &sess32 = *(*sess32_res);
  EXPECT_FALSE(sess32.hasStaticBatchOne());
  EXPECT_EQ(sess32.getActiveProvider(), "CPUExecutionProvider");
  EXPECT_EQ(sess32.getInputName(), "input");
  EXPECT_EQ(sess32.getOutputNames().size(), 1U);
  EXPECT_EQ(sess32.getInputType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_TRUE(sess32.warmup(true).has_value());

  const std::array<int, 4> dims{2, 3, 8, 8};
  const cv::Mat input(4, dims.data(), CV_32F, cv::Scalar(1.5F));
  const auto out32 = sess32.run(input);
  ASSERT_TRUE(out32.has_value());
  ASSERT_EQ(out32->size(), 1U);
  EXPECT_EQ((*out32)[0].type(), CV_32F);
  EXPECT_EQ((*out32)[0].size[0], 2);
  EXPECT_FLOAT_EQ((*out32)[0].ptr<float>()[0], 1.5F);

  auto sess16_res = OnnxRuntimeSession::create(path_f16, "cpu", Provider::CPU);
  ASSERT_TRUE(sess16_res.has_value());
  auto &sess16 = *(*sess16_res);
  EXPECT_EQ(sess16.getInputType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  const auto out16 = sess16.run(input);
  ASSERT_TRUE(out16.has_value());
  ASSERT_EQ(out16->size(), 1U);
  EXPECT_NEAR((*out16)[0].ptr<float>()[0], 1.5F, 1.0e-2F);
}

TEST_F(OnnxRuntimeTest, StaticBatchOneAndMultiThreadSafety) {
  using onnx_rt::OnnxRuntimeSession;
  using onnx_rt::Provider;

  const auto dir = tempDir();
  const auto path = fe_test::writeSyntheticOnnx(
      dir / "static_bs1.onnx", 8, 8, false, false, "Identity", {3, 8, 8});
  auto sess_res = OnnxRuntimeSession::create(path, "cpu", Provider::CPU);
  ASSERT_TRUE(sess_res.has_value());
  auto &sess = *(*sess_res);
  EXPECT_TRUE(sess.hasStaticBatchOne());

  const std::array<int, 4> dims{1, 3, 8, 8};
  const cv::Mat input(4, dims.data(), CV_32F, cv::Scalar(2.0F));
  std::vector<std::thread> threads;
  std::atomic<int> passed{0};
  for (int idx = 0; idx < 4; ++idx) {
    threads.emplace_back([&]() {
      const auto outs = sess.run(input);
      if (outs.has_value() && outs->size() == 1U &&
          (*outs)[0].ptr<float>()[0] == 2.0F) {
        passed.fetch_add(1);
      }
    });
  }
  for (auto &thr : threads) {
    thr.join();
  }
  EXPECT_EQ(passed.load(), 4);
}

TEST_F(OnnxRuntimeTest, LoggerIntegrationSmokeTest) {
  logger::info("OnnxRuntimeTest") << "Logger submodule smoke test OK";
}
