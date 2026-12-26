// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// pose_nbg_compiler.cpp - Compile a TVX1 quantized DAG into a Vivante VPMN v1.15 (.nb) binary.
//
// Supported ops:
//   1 = CONV2D    params: [oc, kw, kh, sw, sh, pl, pr, pt, pb, dw, dh, multiplier]
//   2 = RELU      params: []
//   3 = RELU6     params: []
//   4 = MAXPOOL2D params: [kw, kh, sw, sh, pl, pr, pt, pb, round_type(0=FLOOR,1=CEIL)]
//   5 = CONCAT    params: [axis]
//   6 = AVGPOOL2D params: [kw, kh, sw, sh, pl, pr, pt, pb, round_type(0=FLOOR,1=CEIL)]
//   7 = DECONV2D  params: [oc, kw, kh, sw, sh, pl, pr, pt, pb, op_w, op_h, group]
//
// Usage:
//   pose_nbg_compiler --dag model.tvx1 --out model.nb

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops/activations.h"
#include "tim/vx/ops/concat.h"
#include "tim/vx/ops/conv2d.h"
#include "tim/vx/ops/deconv.h"
#include "tim/vx/ops/pool2d.h"
#include "tim/vx/tensor.h"
#include "tim/vx/types.h"

namespace {

constexpr uint32_t kExpectedHwTarget = 0x000000D4;  // VIP9000NANODI_PID0XD4
constexpr uint32_t kMaxAxiSram = 0x00100000;        // 1 MiB
constexpr uint32_t kMaxVipSram = 0x00200000;        // 2 MiB
constexpr size_t kNbAlign = 0x40;

class BinReader {
 public:
  explicit BinReader(const std::vector<uint8_t>& buf) : buf_(buf) {}

  bool ReadBytes(void* dst, size_t n) {
    if (pos_ + n > buf_.size()) return false;
    std::memcpy(dst, buf_.data() + pos_, n);
    pos_ += n;
    return true;
  }

  template <typename T>
  bool Read(T* out) {
    return ReadBytes(out, sizeof(T));
  }

  bool ReadString64(std::string* out) {
    char tmp[65]{};
    if (!ReadBytes(tmp, 64)) return false;
    *out = std::string(tmp);
    return true;
  }

  size_t pos() const { return pos_; }
  size_t size() const { return buf_.size(); }

 private:
  const std::vector<uint8_t>& buf_;
  size_t pos_ = 0;
};

struct DagTensor {
  uint32_t id = 0;
  std::string name;
  uint32_t attr = 0;
  uint32_t dtype = 0;
  uint32_t qtype = 0;
  int32_t channel_dim = -1;
  uint32_t ndim = 0;
  tim::vx::ShapeType dims;
  std::vector<float> scales;
  std::vector<int32_t> zero_points;
  std::vector<uint8_t> data;
};

struct DagOp {
  uint32_t op_type = 0;
  std::vector<uint32_t> in_ids;
  std::vector<uint32_t> out_ids;
  std::vector<int32_t> params;
};

bool MapDataType(uint32_t code, tim::vx::DataType* out) {
  switch (code) {
    case 0: *out = tim::vx::DataType::FLOAT32; return true;
    case 1: *out = tim::vx::DataType::FLOAT16; return true;
    case 2: *out = tim::vx::DataType::UINT8; return true;
    case 3: *out = tim::vx::DataType::INT8; return true;
    case 4: *out = tim::vx::DataType::INT32; return true;
    default: return false;
  }
}

bool MapAttr(uint32_t code, tim::vx::TensorAttribute* out) {
  switch (code) {
    case 0: *out = tim::vx::TensorAttribute::TRANSIENT; return true;
    case 1: *out = tim::vx::TensorAttribute::CONSTANT; return true;
    case 2: *out = tim::vx::TensorAttribute::INPUT; return true;
    case 3: *out = tim::vx::TensorAttribute::OUTPUT; return true;
    default: return false;
  }
}

template <typename T>
T ReadLE(const uint8_t* p) {
  T v{};
  std::memcpy(&v, p, sizeof(T));
  return v;
}

void StampName64(uint8_t* dst, const std::string& name) {
  std::memset(dst, 0, 64);
  std::memcpy(dst, name.data(), std::min<size_t>(63, name.size()));
}

bool StampAndValidateVpmn(std::vector<uint8_t>* nbg,
                          const std::string& network_name,
                          const std::vector<std::string>& in_names,
                          const std::vector<std::string>& out_names) {
  if (nbg->size() < 0x190 || std::memcmp(nbg->data(), "VPMN", 4) != 0) {
    std::cerr << "Emitted buffer is not a valid VPMN binary\n";
    return false;
  }

  // Stamp network name and I/O tensor names matching stock slot metadata
  StampName64(nbg->data() + 12, network_name);

  uint32_t version = ReadLE<uint32_t>(nbg->data() + 4);
  uint32_t hw_target = ReadLE<uint32_t>(nbg->data() + 8);
  uint32_t layer_count = ReadLE<uint32_t>(nbg->data() + 0x4C);
  uint32_t op_count = ReadLE<uint32_t>(nbg->data() + 0x50);
  uint32_t in_count = ReadLE<uint32_t>(nbg->data() + 0x54);
  uint32_t out_count = ReadLE<uint32_t>(nbg->data() + 0x58);
  uint8_t core_count = (*nbg)[0x64];
  uint32_t pool_size = ReadLE<uint32_t>(nbg->data() + 0x15C);
  uint32_t axi_sram = ReadLE<uint32_t>(nbg->data() + 0x16C);
  uint32_t vip_sram = ReadLE<uint32_t>(nbg->data() + 0x174);

  uint32_t in_off = ReadLE<uint32_t>(nbg->data() + 0x178);
  uint32_t in_sz = ReadLE<uint32_t>(nbg->data() + 0x17C);
  uint32_t out_off = ReadLE<uint32_t>(nbg->data() + 0x180);
  uint32_t out_sz = ReadLE<uint32_t>(nbg->data() + 0x184);

  if (in_count != in_names.size() || out_count != out_names.size()) {
    std::cerr << "Compiled VPMN I/O count mismatch: in=" << in_count
              << " out=" << out_count << "\n";
    return false;
  }

  auto stamp_table = [&](uint32_t off, uint32_t sz, const std::vector<std::string>& names) -> bool {
    if (names.empty()) return true;
    if (off + sz > nbg->size() || sz % names.size() != 0) return false;
    uint32_t ent_sz = sz / static_cast<uint32_t>(names.size());
    if (ent_sz < 0x34 + 64) return false;
    for (size_t i = 0; i < names.size(); ++i) {
      StampName64(nbg->data() + off + i * ent_sz + 0x34, names[i]);
    }
    return true;
  };

  if (!stamp_table(in_off, in_sz, in_names) || !stamp_table(out_off, out_sz, out_names)) {
    std::cerr << "Failed to stamp tensor names into VPMN header\n";
    return false;
  }

  std::printf("Compiled VPMN v%u.%u (%zu B) hw=0x%x core=%u pool=0x%x axi=0x%x vip=0x%x L=%u O=%u name=%s\n",
              version >> 16, version & 0xFFFF, nbg->size(), hw_target,
              static_cast<unsigned>(core_count), pool_size, axi_sram, vip_sram,
              layer_count, op_count, network_name.c_str());

  if (hw_target != kExpectedHwTarget) {
    std::cerr << "ERROR: hw_target 0x" << std::hex << hw_target
              << " != expected 0x" << kExpectedHwTarget << std::dec << "\n";
    return false;
  }
  if (core_count != 1) {
    std::cerr << "ERROR: core_count=" << static_cast<unsigned>(core_count) << " != 1\n";
    return false;
  }
  if (axi_sram > kMaxAxiSram) {
    std::cerr << "ERROR: axi_sram_size 0x" << std::hex << axi_sram
              << " exceeds limit 0x" << kMaxAxiSram << std::dec << "\n";
    return false;
  }
  if (vip_sram > kMaxVipSram) {
    std::cerr << "ERROR: vip_sram_size 0x" << std::hex << vip_sram
              << " exceeds limit 0x" << kMaxVipSram << std::dec << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dag_path;
  std::string out_path;
  bool allow_sram_check_skip = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--dag" && i + 1 < argc) {
      dag_path = argv[++i];
    } else if (a == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (a == "--no-validate") {
      allow_sram_check_skip = true;
    } else {
      std::cerr << "Usage: pose_nbg_compiler --dag model.tvx1 --out model.nb\n";
      return 2;
    }
  }
  if (dag_path.empty() || out_path.empty()) {
    std::cerr << "Both --dag and --out are required\n";
    return 2;
  }

  std::ifstream ifs(dag_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::cerr << "Failed to open DAG file: " << dag_path << "\n";
    return 1;
  }
  auto fsz = ifs.tellg();
  std::vector<uint8_t> raw(static_cast<size_t>(fsz));
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsz)) {
    std::cerr << "Failed to read DAG file\n";
    return 1;
  }

  BinReader r(raw);
  char magic[4]{};
  uint32_t version = 0;
  std::string network_name;
  uint32_t num_tensors = 0, num_ops = 0, num_inputs = 0, num_outputs = 0;
  if (!r.ReadBytes(magic, 4) || std::memcmp(magic, "TVX1", 4) != 0 ||
      !r.Read(&version) || version != 1 ||
      !r.ReadString64(&network_name) ||
      !r.Read(&num_tensors) || !r.Read(&num_ops) ||
      !r.Read(&num_inputs) || !r.Read(&num_outputs)) {
    std::cerr << "Invalid TVX1 header\n";
    return 1;
  }

  std::vector<DagTensor> dts(num_tensors);
  std::vector<std::string> in_names, out_names;
  for (uint32_t i = 0; i < num_tensors; ++i) {
    DagTensor dt;
    uint32_t dims[6]{};
    uint32_t num_scales = 0, data_bytes = 0;
    if (!r.Read(&dt.id) || dt.id != i ||
        !r.ReadString64(&dt.name) ||
        !r.Read(&dt.attr) || !r.Read(&dt.dtype) ||
        !r.Read(&dt.qtype) || !r.Read(&dt.channel_dim) ||
        !r.Read(&dt.ndim) || dt.ndim > 6 ||
        !r.ReadBytes(dims, sizeof(dims)) ||
        !r.Read(&num_scales)) {
      std::cerr << "Failed parsing tensor[" << i << "]\n";
      return 1;
    }
    for (uint32_t d = 0; d < dt.ndim; ++d) dt.dims.push_back(dims[d]);
    dt.scales.resize(num_scales);
    dt.zero_points.resize(num_scales);
    if (num_scales > 0) {
      if (!r.ReadBytes(dt.scales.data(), num_scales * sizeof(float)) ||
          !r.ReadBytes(dt.zero_points.data(), num_scales * sizeof(int32_t))) {
        std::cerr << "Failed parsing quant params for tensor[" << i << "]\n";
        return 1;
      }
    }
    if (!r.Read(&data_bytes)) {
      std::cerr << "Failed parsing data_bytes for tensor[" << i << "]\n";
      return 1;
    }
    dt.data.resize(data_bytes);
    if (data_bytes > 0 && !r.ReadBytes(dt.data.data(), data_bytes)) {
      std::cerr << "Failed parsing const data for tensor[" << i << "]\n";
      return 1;
    }
    if (dt.attr == 2) in_names.push_back(dt.name);
    if (dt.attr == 3) out_names.push_back(dt.name);
    dts[i] = std::move(dt);
  }

  if (in_names.size() != num_inputs || out_names.size() != num_outputs) {
    std::cerr << "Header I/O counts mismatch tensor attributes\n";
    return 1;
  }

  std::vector<DagOp> ops(num_ops);
  for (uint32_t i = 0; i < num_ops; ++i) {
    DagOp op;
    uint32_t ni = 0, no = 0, np = 0;
    if (!r.Read(&op.op_type) || !r.Read(&ni)) return 1;
    op.in_ids.resize(ni);
    if (ni && !r.ReadBytes(op.in_ids.data(), ni * sizeof(uint32_t))) return 1;
    if (!r.Read(&no)) return 1;
    op.out_ids.resize(no);
    if (no && !r.ReadBytes(op.out_ids.data(), no * sizeof(uint32_t))) return 1;
    if (!r.Read(&np)) return 1;
    op.params.resize(np);
    if (np && !r.ReadBytes(op.params.data(), np * sizeof(int32_t))) return 1;
    ops[i] = std::move(op);
  }

  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  if (!ctx || !graph) {
    std::cerr << "Failed to create TIM-VX context/graph\n";
    return 1;
  }

  std::vector<std::shared_ptr<tim::vx::Tensor>> tensors(num_tensors);
  for (uint32_t i = 0; i < num_tensors; ++i) {
    const auto& d = dts[i];
    tim::vx::DataType vx_dt;
    tim::vx::TensorAttribute vx_attr;
    if (!MapDataType(d.dtype, &vx_dt) || !MapAttr(d.attr, &vx_attr)) {
      std::cerr << "Unsupported tensor dtype/attr for " << d.name << "\n";
      return 1;
    }
    tim::vx::Quantization q;
    if (d.qtype == 1 && d.scales.size() == 1) {
      q = tim::vx::Quantization(tim::vx::QuantType::ASYMMETRIC, d.scales[0], d.zero_points[0]);
    } else if (d.qtype == 2 && !d.scales.empty()) {
      q = tim::vx::Quantization(tim::vx::QuantType::SYMMETRIC_PER_CHANNEL,
                                d.channel_dim, d.scales, d.zero_points);
    }
    tim::vx::TensorSpec spec(vx_dt, d.dims, vx_attr, q);
    if (d.attr == 1) {
      tensors[i] = graph->CreateTensor(spec, d.data.empty() ? nullptr : d.data.data());
    } else {
      tensors[i] = graph->CreateTensor(spec);
    }
  }

  for (uint32_t i = 0; i < num_ops; ++i) {
    const auto& op = ops[i];
    std::shared_ptr<tim::vx::Operation> vx_op;
    switch (op.op_type) {
      case 1: {  // CONV2D
        if (op.params.size() != 12 || op.in_ids.size() < 2 || op.out_ids.size() != 1) {
          std::cerr << "Invalid CONV2D op[" << i << "]\n";
          return 1;
        }
        int32_t oc = op.params[0];
        std::array<uint32_t, 2> ksize{static_cast<uint32_t>(op.params[1]), static_cast<uint32_t>(op.params[2])};
        std::array<uint32_t, 2> stride{static_cast<uint32_t>(op.params[3]), static_cast<uint32_t>(op.params[4])};
        std::array<uint32_t, 4> pad{
            static_cast<uint32_t>(op.params[5]), static_cast<uint32_t>(op.params[6]),
            static_cast<uint32_t>(op.params[7]), static_cast<uint32_t>(op.params[8])};
        std::array<uint32_t, 2> dil{static_cast<uint32_t>(op.params[9]), static_cast<uint32_t>(op.params[10])};
        int32_t mult = op.params[11];
        vx_op = graph->CreateOperation<tim::vx::ops::Conv2d>(
            oc, tim::vx::PadType::AUTO, ksize, stride, dil, pad, mult,
            tim::vx::DataLayout::WHCN, tim::vx::DataLayout::WHIcOc);
        break;
      }
      case 2:  // RELU
        vx_op = graph->CreateOperation<tim::vx::ops::Relu>();
        break;
      case 3:  // RELU6
        vx_op = graph->CreateOperation<tim::vx::ops::Relu6>();
        break;
      case 4:  // MAXPOOL2D
      case 6: {  // AVGPOOL2D
        if (op.params.size() != 9 || op.in_ids.size() != 1 || op.out_ids.size() != 1) {
          std::cerr << "Invalid POOL2D op[" << i << "]\n";
          return 1;
        }
        auto ptype = (op.op_type == 4) ? tim::vx::PoolType::MAX : tim::vx::PoolType::AVG;
        std::array<uint32_t, 2> ksize{static_cast<uint32_t>(op.params[0]), static_cast<uint32_t>(op.params[1])};
        std::array<uint32_t, 2> stride{static_cast<uint32_t>(op.params[2]), static_cast<uint32_t>(op.params[3])};
        std::array<uint32_t, 4> pad{
            static_cast<uint32_t>(op.params[4]), static_cast<uint32_t>(op.params[5]),
            static_cast<uint32_t>(op.params[6]), static_cast<uint32_t>(op.params[7])};
        auto rtype = op.params[8] ? tim::vx::RoundType::CEILING : tim::vx::RoundType::FLOOR;
        vx_op = graph->CreateOperation<tim::vx::ops::Pool2d>(
            ptype, pad, ksize, stride, rtype, tim::vx::DataLayout::WHCN);
        break;
      }
      case 5: {  // CONCAT
        if (op.params.size() != 1 || op.in_ids.empty() || op.out_ids.size() != 1) {
          std::cerr << "Invalid CONCAT op[" << i << "]\n";
          return 1;
        }
        vx_op = graph->CreateOperation<tim::vx::ops::Concat>(
            static_cast<uint32_t>(op.params[0]), static_cast<int>(op.in_ids.size()));
        break;
      }
      case 7: {  // DECONV2D
        if (op.params.size() != 12 || op.in_ids.size() < 2 || op.out_ids.size() != 1) {
          std::cerr << "Invalid DECONV2D op[" << i << "]\n";
          return 1;
        }
        int32_t oc = op.params[0];
        std::array<uint32_t, 2> ksize{static_cast<uint32_t>(op.params[1]), static_cast<uint32_t>(op.params[2])};
        std::array<uint32_t, 2> stride{static_cast<uint32_t>(op.params[3]), static_cast<uint32_t>(op.params[4])};
        std::array<uint32_t, 4> pad{
            static_cast<uint32_t>(op.params[5]), static_cast<uint32_t>(op.params[6]),
            static_cast<uint32_t>(op.params[7]), static_cast<uint32_t>(op.params[8])};
        std::array<uint32_t, 2> out_pad{static_cast<uint32_t>(op.params[9]), static_cast<uint32_t>(op.params[10])};
        uint32_t group = static_cast<uint32_t>(op.params[11]);
        vx_op = graph->CreateOperation<tim::vx::ops::DeConv2d>(
            oc, tim::vx::PadType::AUTO, ksize, stride, out_pad, pad, group,
            tim::vx::DataLayout::WHCN, tim::vx::DataLayout::WHIcOc);
        break;
      }
      default:
        std::cerr << "Unsupported op_type=" << op.op_type << " at op[" << i << "]\n";
        return 1;
    }

    std::vector<std::shared_ptr<tim::vx::Tensor>> in_t, out_t;
    for (auto id : op.in_ids) in_t.push_back(tensors.at(id));
    for (auto id : op.out_ids) out_t.push_back(tensors.at(id));
    vx_op->BindInputs(in_t).BindOutputs(out_t);
  }

  size_t bin_size = 0;
  if (!graph->CompileToBinary(nullptr, &bin_size) || bin_size == 0) {
    std::cerr << "graph->CompileToBinary(size query) failed\n";
    return 1;
  }
  std::vector<uint8_t> nbg(bin_size);
  if (!graph->CompileToBinary(nbg.data(), &bin_size)) {
    std::cerr << "graph->CompileToBinary(emit) failed\n";
    return 1;
  }
  nbg.resize(bin_size);

  if (!StampAndValidateVpmn(&nbg, network_name, in_names, out_names) && !allow_sram_check_skip) {
    return 1;
  }

  // Pad to 64-byte boundary matching default.nab alignment convention
  size_t rem = nbg.size() % kNbAlign;
  if (rem != 0) nbg.resize(nbg.size() + (kNbAlign - rem), 0);

  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    std::cerr << "Failed to open output NBG path: " << out_path << "\n";
    return 1;
  }
  ofs.write(reinterpret_cast<const char*>(nbg.data()), static_cast<std::streamsize>(nbg.size()));
  if (!ofs.good()) {
    std::cerr << "Failed writing output NBG\n";
    return 1;
  }
  std::printf("OK: wrote %s (%zu B)\n", out_path.c_str(), nbg.size());
  return 0;
}
