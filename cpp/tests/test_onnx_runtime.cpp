#include <logger.h>
#include "onnx_runtime/onnx_runtime.hpp"
#include "synthetic_onnx.hpp"

#include <array>
#include <atomic>
#include <filesystem>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using namespace onnx_rt;

namespace {

auto testTempDir() -> std::filesystem::path {
  return std::filesystem::temp_directory_path() / "onnx_rt_cpp_tests";
}

} // namespace

TEST(OnnxTypesTest, ParsesAndFormatsProviders) {
  EXPECT_EQ(providerFromString("auto"), Provider::AUTO);
  EXPECT_EQ(providerFromString("TensorRT"), Provider::TensorRT);
  EXPECT_EQ(providerFromString("trt"), Provider::TensorRT);
  EXPECT_EQ(providerFromString("cuda"), Provider::CUDA);
  EXPECT_EQ(providerFromString("CPU"), Provider::CPU);
  EXPECT_EQ(providerToString(Provider::TensorRT), "tensorrt");
  EXPECT_THROW((void)providerFromString("rocm"), std::invalid_argument);
}

TEST(OnnxRuntimeTest, RejectsInvalidDeviceAndMissingModel) {
  EXPECT_THROW(
      OnnxRuntimeSession("missing.onnx", "tpu", Provider::CPU),
      std::invalid_argument);
  EXPECT_THROW(
      OnnxRuntimeSession("/tmp/definitely_missing_onnx_rt.onnx", "cpu",
                         Provider::CPU),
      std::runtime_error);
}

TEST(OnnxRuntimeTest, DynamicFp32AndFp16Inference) {
  const auto dir = testTempDir();
  const auto path_f32 = fe_test::writeSyntheticOnnx(
      dir / "dyn_f32.onnx", 8, 8, true, false, "Identity", {3, 8, 8});
  const auto path_f16 = fe_test::writeSyntheticOnnx(
      dir / "dyn_f16.onnx", 8, 8, true, true, "Identity", {3, 8, 8});

  TrtProfileConfig profile;
  profile.height = 8;
  profile.width = 8;
  OnnxRuntimeSession sess32(path_f32, "cpu", Provider::CPU, "", profile);
  EXPECT_FALSE(sess32.hasStaticBatchOne());
  EXPECT_EQ(sess32.getActiveProvider(), "CPUExecutionProvider");
  EXPECT_EQ(sess32.getInputName(), "input");
  EXPECT_EQ(sess32.getOutputNames().size(), 1U);
  EXPECT_EQ(sess32.getInputType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  sess32.warmup(true);

  const std::array<int, 4> dims{2, 3, 8, 8};
  cv::Mat input(4, dims.data(), CV_32F, cv::Scalar(1.5F));
  std::vector<cv::Mat> out32;
  sess32.run(input, out32);
  ASSERT_EQ(out32.size(), 1U);
  EXPECT_EQ(out32[0].type(), CV_32F);
  EXPECT_EQ(out32[0].size[0], 2);
  EXPECT_FLOAT_EQ(out32[0].ptr<float>()[0], 1.5F);

  OnnxRuntimeSession sess16(path_f16, "cpu", Provider::CPU);
  EXPECT_EQ(sess16.getInputType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  std::vector<cv::Mat> out16;
  sess16.run(input, out16);
  ASSERT_EQ(out16.size(), 1U);
  EXPECT_NEAR(out16[0].ptr<float>()[0], 1.5F, 1.0e-2F);
}

TEST(OnnxRuntimeTest, StaticBatchOneAndMultiThreadSafety) {
  const auto dir = testTempDir();
  const auto path = fe_test::writeSyntheticOnnx(
      dir / "static_bs1.onnx", 8, 8, false, false, "Identity", {3, 8, 8});
  OnnxRuntimeSession sess(path, "cpu", Provider::CPU);
  EXPECT_TRUE(sess.hasStaticBatchOne());

  const std::array<int, 4> dims{1, 3, 8, 8};
  cv::Mat input(4, dims.data(), CV_32F, cv::Scalar(2.0F));
  std::vector<std::thread> threads;
  std::atomic<int> passed{0};
  for (int idx = 0; idx < 4; ++idx) {
    threads.emplace_back([&]() {
      std::vector<cv::Mat> outs;
      sess.run(input, outs);
      if (outs.size() == 1U && outs[0].ptr<float>()[0] == 2.0F) {
        passed.fetch_add(1);
      }
    });
  }
  for (auto &thr : threads) {
    thr.join();
  }
  EXPECT_EQ(passed.load(), 4);
}

TEST(OnnxRuntimeTest, LoggerIntegrationSmokeTest) {
  logger::info("OnnxRuntimeTest") << "Logger submodule smoke test OK";
}
