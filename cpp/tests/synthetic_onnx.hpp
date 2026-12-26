#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fe_test {

// Minimal protobuf wire-format writer producing valid ONNX opset-13 graphs
// without linking libprotobuf.
class PbWriter {
public:
  void writeVarint(uint64_t val) {
    while (val >= 0x80U) {
      buf_.push_back(static_cast<uint8_t>((val & 0x7FU) | 0x80U));
      val >>= 7U;
    }
    buf_.push_back(static_cast<uint8_t>(val));
  }

  void writeTag(uint32_t field, uint32_t wire_type) {
    writeVarint((static_cast<uint64_t>(field) << 3U) | wire_type);
  }

  void writeInt64(uint32_t field, int64_t val) {
    writeTag(field, 0U);
    writeVarint(static_cast<uint64_t>(val));
  }

  void writeBytes(uint32_t field, const std::string &bytes) {
    writeTag(field, 2U);
    writeVarint(bytes.size());
    buf_.insert(buf_.end(), bytes.begin(), bytes.end());
  }

  void writeSub(uint32_t field, const PbWriter &sub) {
    writeTag(field, 2U);
    writeVarint(sub.buf_.size());
    buf_.insert(buf_.end(), sub.buf_.begin(), sub.buf_.end());
  }

  [[nodiscard]] auto data() const -> const std::vector<uint8_t> & {
    return buf_;
  }

private:
  std::vector<uint8_t> buf_;
};

inline auto makeDim(int64_t value, const std::string &param = "") -> PbWriter {
  PbWriter dim;
  if (!param.empty()) {
    dim.writeBytes(2U, param);
  } else {
    dim.writeInt64(1U, value);
  }
  return dim;
}

inline auto makeValueInfo(const std::string &name, int32_t elem_type,
                          const std::vector<PbWriter> &dims) -> PbWriter {
  PbWriter shape;
  for (const auto &dim : dims) {
    shape.writeSub(1U, dim);
  }
  PbWriter tensor_type;
  tensor_type.writeInt64(1U, elem_type);
  tensor_type.writeSub(2U, shape);

  PbWriter type_proto;
  type_proto.writeSub(1U, tensor_type);

  PbWriter vi;
  vi.writeBytes(1U, name);
  vi.writeSub(2U, type_proto);
  return vi;
}

inline auto makeInt64Initializer(const std::string &name,
                                 const std::vector<int64_t> &vals) -> PbWriter {
  PbWriter tensor;
  tensor.writeInt64(1U, static_cast<int64_t>(vals.size()));
  tensor.writeInt64(2U, 7); // INT64
  tensor.writeBytes(8U, name);
  std::string raw(vals.size() * sizeof(int64_t), '\0');
  std::memcpy(raw.data(), vals.data(), raw.size());
  tensor.writeBytes(9U, raw);
  return tensor;
}

inline auto writeSyntheticOnnx(const std::filesystem::path &path,
                               int height, int width, bool dynamic_batch,
                               bool fp16, const std::string &op_type,
                               const std::vector<int64_t> &out_dims,
                               const std::vector<int64_t> &reshape_target = {})
    -> std::string {
  // ONNX TensorProto DataType: FLOAT = 1, FLOAT16 = 10
  const int32_t elem_type = fp16 ? 10 : 1;
  PbWriter batch_dim = dynamic_batch ? makeDim(0, "batch") : makeDim(1);

  std::vector<PbWriter> in_dims;
  in_dims.push_back(batch_dim);
  in_dims.push_back(makeDim(3));
  in_dims.push_back(makeDim(height));
  in_dims.push_back(makeDim(width));

  std::vector<PbWriter> out_shape;
  out_shape.push_back(batch_dim);
  for (int64_t dim : out_dims) {
    out_shape.push_back(makeDim(dim));
  }

  PbWriter node;
  node.writeBytes(1U, "input");
  if (op_type == "Reshape") {
    node.writeBytes(1U, "target_shape");
  }
  node.writeBytes(2U, "output");
  node.writeBytes(4U, op_type);

  PbWriter graph;
  graph.writeSub(1U, node);
  graph.writeBytes(2U, "synthetic_graph");
  if (op_type == "Reshape") {
    graph.writeSub(5U, makeInt64Initializer("target_shape", reshape_target));
  }
  graph.writeSub(11U, makeValueInfo("input", elem_type, in_dims));
  graph.writeSub(12U, makeValueInfo("output", elem_type, out_shape));

  PbWriter opset;
  opset.writeBytes(1U, "");
  opset.writeInt64(2U, 13);

  PbWriter model;
  model.writeInt64(1U, 7); // ir_version
  model.writeSub(7U, graph);
  model.writeSub(8U, opset);

  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot write synthetic ONNX: " + path.string());
  }
  out.write(reinterpret_cast<const char *>(model.data().data()),
            static_cast<std::streamsize>(model.data().size()));
  return path.string();
}

} // namespace fe_test
