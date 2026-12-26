// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// nbg_runner.cpp - Load and execute Vivante VPMN (.nb) binaries via TIM-VX v1.1.34 emulator.
//
// Usage:
//   nbg_runner --nb model.nb [--info-only] [--in input0.bin ...] [--out output0.bin ...]
//
// Environment required before launch:
//   VIVANTE_SDK_DIR=<repo>/third_party/TIM-VX/prebuilt-sdk/x86_64_linux
//   VSIMULATOR_CONFIG=VIP9000NANODI_PID0XD4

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
#include "tim/vx/ops/nbg.h"
#include "tim/vx/tensor.h"
#include "tim/vx/types.h"

namespace {

struct VpmnTensorMeta {
  std::string name;
  uint32_t dim_count = 0;
  tim::vx::ShapeType dims;
  uint32_t data_format = 0;
  uint32_t data_type = 0;
  uint32_t quan_format = 0;
  int32_t fixed_pos = 0;
  float scale = 1.0f;
  int32_t zero_point = 0;
  size_t byte_size = 0;
};

struct VpmnMeta {
  uint32_t version = 0;
  uint32_t hw_target = 0;
  std::string network_name;
  uint32_t layer_count = 0;
  uint32_t op_count = 0;
  uint8_t core_count = 0;
  uint32_t pool_size = 0;
  uint32_t axi_sram_size = 0;
  uint32_t vip_sram_size = 0;
  std::vector<VpmnTensorMeta> inputs;
  std::vector<VpmnTensorMeta> outputs;
};

template <typename T>
T ReadLE(const uint8_t* p) {
  T v{};
  std::memcpy(&v, p, sizeof(T));
  return v;
}

size_t FormatByteSize(uint32_t fmt) {
  switch (fmt) {
    case 0:  // FP32
    case 8:  // INT32
    case 9:  // UINT32
      return 4;
    case 1:  // FP16
    case 4:  // UINT16
    case 5:  // INT16
    case 7:  // BFP16
      return 2;
    case 10:  // INT64
    case 11:  // UINT64
    case 12:  // FP64
      return 8;
    default:  // UINT8, INT8, CHAR
      return 1;
  }
}

bool MapDataType(uint32_t fmt, tim::vx::DataType* out) {
  switch (fmt) {
    case 0: *out = tim::vx::DataType::FLOAT32; return true;
    case 1: *out = tim::vx::DataType::FLOAT16; return true;
    case 2: *out = tim::vx::DataType::UINT8; return true;
    case 3: *out = tim::vx::DataType::INT8; return true;
    case 4: *out = tim::vx::DataType::UINT16; return true;
    case 5: *out = tim::vx::DataType::INT16; return true;
    case 8: *out = tim::vx::DataType::INT32; return true;
    case 9: *out = tim::vx::DataType::UINT32; return true;
    default: return false;
  }
}

bool ParseVpmnTable(const std::vector<uint8_t>& buf, uint32_t off, uint32_t sz,
                    uint32_t cnt, std::vector<VpmnTensorMeta>* out) {
  out->clear();
  if (cnt == 0) return true;
  if (off + sz > buf.size() || sz % cnt != 0) return false;
  const uint32_t ent_sz = sz / cnt;
  if (ent_sz < 0x34) return false;

  for (uint32_t i = 0; i < cnt; ++i) {
    const uint8_t* p = buf.data() + off + i * ent_sz;
    VpmnTensorMeta m;
    m.dim_count = ReadLE<uint32_t>(p);
    if (m.dim_count > 6) return false;
    size_t elem_cnt = 1;
    for (uint32_t d = 0; d < m.dim_count; ++d) {
      uint32_t dv = ReadLE<uint32_t>(p + 4 + d * 4);
      m.dims.push_back(dv);
      elem_cnt *= dv;
    }
    m.data_format = ReadLE<uint32_t>(p + 28);
    m.data_type = ReadLE<uint32_t>(p + 32);
    m.quan_format = ReadLE<uint32_t>(p + 36);
    m.fixed_pos = ReadLE<int32_t>(p + 40);
    m.scale = ReadLE<float>(p + 44);
    m.zero_point = ReadLE<int32_t>(p + 48);
    char name_buf[65]{};
    const size_t nmax = std::min<size_t>(64, ent_sz - 0x34);
    std::memcpy(name_buf, p + 0x34, nmax);
    m.name = std::string(name_buf);
    m.byte_size = elem_cnt * FormatByteSize(m.data_format);
    out->push_back(std::move(m));
  }
  return true;
}

bool ParseVpmnHeader(const std::vector<uint8_t>& buf, VpmnMeta* meta) {
  if (buf.size() < 0x190 || std::memcmp(buf.data(), "VPMN", 4) != 0) {
    return false;
  }
  meta->version = ReadLE<uint32_t>(buf.data() + 4);
  meta->hw_target = ReadLE<uint32_t>(buf.data() + 8);
  char name_buf[65]{};
  std::memcpy(name_buf, buf.data() + 12, 64);
  meta->network_name = std::string(name_buf);
  meta->layer_count = ReadLE<uint32_t>(buf.data() + 0x4C);
  meta->op_count = ReadLE<uint32_t>(buf.data() + 0x50);
  uint32_t in_count = ReadLE<uint32_t>(buf.data() + 0x54);
  uint32_t out_count = ReadLE<uint32_t>(buf.data() + 0x58);
  meta->core_count = buf[0x64];
  meta->pool_size = ReadLE<uint32_t>(buf.data() + 0x15C);
  meta->axi_sram_size = ReadLE<uint32_t>(buf.data() + 0x16C);
  meta->vip_sram_size = ReadLE<uint32_t>(buf.data() + 0x174);

  // On-disk VPMN v1.13/v1.15 section table: +0x178 = input_table, +0x180 = output_table
  uint32_t in_off = ReadLE<uint32_t>(buf.data() + 0x178);
  uint32_t in_sz = ReadLE<uint32_t>(buf.data() + 0x17C);
  uint32_t out_off = ReadLE<uint32_t>(buf.data() + 0x180);
  uint32_t out_sz = ReadLE<uint32_t>(buf.data() + 0x184);

  return ParseVpmnTable(buf, in_off, in_sz, in_count, &meta->inputs) &&
         ParseVpmnTable(buf, out_off, out_sz, out_count, &meta->outputs);
}

bool ReadFileAll(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  auto end = ifs.tellg();
  if (end < 0) return false;
  out->resize(static_cast<size_t>(end));
  ifs.seekg(0, std::ios::beg);
  return ifs.read(reinterpret_cast<char*>(out->data()), end) || end == 0;
}

bool WriteFileAll(const std::string& path, const std::vector<uint8_t>& data) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  return ofs.good();
}

bool BuildSpec(const VpmnTensorMeta& m, tim::vx::TensorAttribute attr,
               tim::vx::TensorSpec* spec) {
  tim::vx::DataType dt;
  if (!MapDataType(m.data_format, &dt)) {
    std::cerr << "Unsupported VPMN data_format=" << m.data_format << " for " << m.name << "\n";
    return false;
  }
  if (m.quan_format == 0) {
    *spec = tim::vx::TensorSpec(dt, m.dims, attr);
  } else if (m.quan_format == 2) {
    tim::vx::Quantization q(tim::vx::QuantType::ASYMMETRIC, m.scale, m.zero_point);
    *spec = tim::vx::TensorSpec(dt, m.dims, attr, q);
  } else {
    std::cerr << "Unsupported VPMN quan_format=" << m.quan_format << " (fixed_pos="
              << m.fixed_pos << ") for " << m.name << "\n";
    return false;
  }
  return true;
}

void PrintMeta(const VpmnMeta& meta) {
  std::printf("VPMN v%u.%u hw=0x%x core=%u pool=0x%x axi=0x%x vip=0x%x L=%u O=%u name=%s\n",
              meta.version >> 16, meta.version & 0xFFFF, meta.hw_target,
              static_cast<unsigned>(meta.core_count), meta.pool_size,
              meta.axi_sram_size, meta.vip_sram_size, meta.layer_count,
              meta.op_count, meta.network_name.c_str());
  for (size_t i = 0; i < meta.inputs.size(); ++i) {
    const auto& t = meta.inputs[i];
    std::printf("  IN[%zu]  %s dims=[", i, t.name.c_str());
    for (size_t d = 0; d < t.dims.size(); ++d) std::printf("%s%u", d ? "," : "", t.dims[d]);
    std::printf("] fmt=%u qfmt=%u scale=%.9g zp=%d bytes=%zu\n",
                t.data_format, t.quan_format, t.scale, t.zero_point, t.byte_size);
  }
  for (size_t i = 0; i < meta.outputs.size(); ++i) {
    const auto& t = meta.outputs[i];
    std::printf("  OUT[%zu] %s dims=[", i, t.name.c_str());
    for (size_t d = 0; d < t.dims.size(); ++d) std::printf("%s%u", d ? "," : "", t.dims[d]);
    std::printf("] fmt=%u qfmt=%u scale=%.9g zp=%d bytes=%zu\n",
                t.data_format, t.quan_format, t.scale, t.zero_point, t.byte_size);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string nb_path;
  std::string batch_path;
  std::vector<std::string> in_paths;
  std::vector<std::string> out_paths;
  bool info_only = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--nb" && i + 1 < argc) {
      nb_path = argv[++i];
    } else if (a == "--batch" && i + 1 < argc) {
      batch_path = argv[++i];
    } else if (a == "--in" && i + 1 < argc) {
      in_paths.emplace_back(argv[++i]);
    } else if (a == "--out" && i + 1 < argc) {
      out_paths.emplace_back(argv[++i]);
    } else if (a == "--info-only") {
      info_only = true;
    } else {
      std::cerr << "Unknown or incomplete argument: " << a << "\n";
      std::cerr << "Usage: nbg_runner --nb model.nb [--info-only] [--batch tsv] [--in file]... [--out file]...\n";
      return 2;
    }
  }

  if (nb_path.empty()) {
    std::cerr << "Missing --nb <path>\n";
    return 2;
  }

  std::vector<uint8_t> nbg_buf;
  if (!ReadFileAll(nb_path, &nbg_buf)) {
    std::cerr << "Failed to read NBG file: " << nb_path << "\n";
    return 1;
  }

  VpmnMeta meta;
  if (!ParseVpmnHeader(nbg_buf, &meta)) {
    std::cerr << "Failed to parse VPMN header in: " << nb_path << "\n";
    return 1;
  }
  PrintMeta(meta);

  if (info_only) {
    return 0;
  }

  if (batch_path.empty()) {
    if (in_paths.size() != meta.inputs.size()) {
      std::cerr << "Input count mismatch: got " << in_paths.size() << ", expected " << meta.inputs.size() << "\n";
      return 2;
    }
    if (out_paths.size() != meta.outputs.size()) {
      std::cerr << "Output count mismatch: got " << out_paths.size() << ", expected " << meta.outputs.size() << "\n";
      return 2;
    }
  }

  auto ctx = tim::vx::Context::Create();
  if (!ctx) {
    std::cerr << "tim::vx::Context::Create() failed\n";
    return 1;
  }
  auto graph = ctx->CreateGraph();
  if (!graph) {
    std::cerr << "ctx->CreateGraph() failed\n";
    return 1;
  }

  std::vector<std::shared_ptr<tim::vx::Tensor>> in_tensors;
  std::vector<std::shared_ptr<tim::vx::Tensor>> out_tensors;

  for (const auto& m : meta.inputs) {
    tim::vx::TensorSpec spec;
    if (!BuildSpec(m, tim::vx::TensorAttribute::INPUT, &spec)) return 1;
    in_tensors.push_back(graph->CreateTensor(spec));
  }
  for (const auto& m : meta.outputs) {
    tim::vx::TensorSpec spec;
    if (!BuildSpec(m, tim::vx::TensorAttribute::OUTPUT, &spec)) return 1;
    out_tensors.push_back(graph->CreateTensor(spec));
  }

  auto nbg_op = graph->CreateOperation<tim::vx::ops::NBG>(
      reinterpret_cast<const char*>(nbg_buf.data()), in_tensors.size(), out_tensors.size());
  nbg_op->BindInputs(in_tensors).BindOutputs(out_tensors);

  if (!graph->Compile()) {
    std::cerr << "graph->Compile() failed for NBG\n";
    return 1;
  }

  auto run_once = [&](const std::vector<std::string>& cur_in,
                      const std::vector<std::string>& cur_out) -> bool {
    for (size_t i = 0; i < in_tensors.size(); ++i) {
      std::vector<uint8_t> raw;
      if (!ReadFileAll(cur_in[i], &raw)) {
        std::cerr << "Failed to read input file: " << cur_in[i] << "\n";
        return false;
      }
      if (raw.size() != meta.inputs[i].byte_size) {
        std::cerr << "Input[" << i << "] size mismatch: got " << raw.size()
                  << ", expected " << meta.inputs[i].byte_size << "\n";
        return false;
      }
      if (!in_tensors[i]->CopyDataToTensor(raw.data(), static_cast<uint32_t>(raw.size()))) {
        std::cerr << "CopyDataToTensor failed for input[" << i << "]\n";
        return false;
      }
    }
    if (!graph->Run()) {
      std::cerr << "graph->Run() failed\n";
      return false;
    }
    for (size_t i = 0; i < out_tensors.size(); ++i) {
      std::vector<uint8_t> raw(meta.outputs[i].byte_size);
      if (!out_tensors[i]->CopyDataFromTensor(raw.data())) {
        std::cerr << "CopyDataFromTensor failed for output[" << i << "]\n";
        return false;
      }
      if (!WriteFileAll(cur_out[i], raw)) {
        std::cerr << "Failed to write output file: " << cur_out[i] << "\n";
        return false;
      }
    }
    return true;
  };

  if (!batch_path.empty()) {
    std::ifstream bf(batch_path);
    if (!bf) {
      std::cerr << "Failed to open batch file: " << batch_path << "\n";
      return 1;
    }
    std::string line;
    size_t count = 0;
    const size_t expected_cols = meta.inputs.size() + meta.outputs.size();
    while (std::getline(bf, line)) {
      if (line.empty()) continue;
      std::vector<std::string> cols;
      size_t start = 0;
      while (true) {
        size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
          cols.push_back(line.substr(start));
          break;
        }
        cols.push_back(line.substr(start, pos - start));
        start = pos + 1;
      }
      if (cols.size() != expected_cols) {
        std::cerr << "Batch line column mismatch: got " << cols.size() << ", expected " << expected_cols << "\n";
        return 2;
      }
      std::vector<std::string> cur_in(cols.begin(), cols.begin() + meta.inputs.size());
      std::vector<std::string> cur_out(cols.begin() + meta.inputs.size(), cols.end());
      if (!run_once(cur_in, cur_out)) return 1;
      ++count;
    }
    std::printf("OK: batch executed %s (%zu items)\n", meta.network_name.c_str(), count);
    return 0;
  }

  if (!run_once(in_paths, out_paths)) return 1;

  std::printf("OK: executed %s (%zu in, %zu out)\n",
              meta.network_name.c_str(), in_tensors.size(), out_tensors.size());
  return 0;
}
