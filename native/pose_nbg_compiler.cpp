// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// pose_nbg_compiler.cpp - Compile a TVX1 quantized DAG into a Vivante VPMN v1.15 (.nb) binary.
//
// Supported ops:
//   1  = CONV2D          params: [oc, kw, kh, sw, sh, pl, pr, pt, pb, dw, dh, multiplier]
//   2  = RELU            params: []
//   3  = RELU6           params: []
//   4  = MAXPOOL2D       params: [kw, kh, sw, sh, pl, pr, pt, pb, round_type(0=FLOOR,1=CEIL)]
//   5  = CONCAT          params: [axis]
//   6  = AVGPOOL2D       params: [kw, kh, sw, sh, pl, pr, pt, pb, round_type(0=FLOOR,1=CEIL)]
//   7  = DECONV2D        params: [oc, kw, kh, sw, sh, pl, pr, pt, pb, op_w, op_h, group]
//   8  = SIGMOID         params: []
//   9  = SOFTMAX         params: [beta_f32_bits, axis]
//   10 = RESHAPE         params: [d0, d1, ...]  (TIM-VX WHCN dims)
//   11 = TRANSPOSE       params: [p0, p1, ...]  (TIM-VX WHCN perm)
//   12 = ADD             params: []  (2 inputs, 1 output)
//   13 = FULLY_CONNECTED params: [axis, weights]  (2 or 3 inputs, 1 output)
//
// Usage:
//   pose_nbg_compiler --dag model.tvx1 --out model.nb

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops/activations.h"
#include "tim/vx/ops/concat.h"
#include "tim/vx/ops/conv2d.h"
#include "tim/vx/ops/deconv.h"
#include "tim/vx/ops/elementwise.h"
#include "tim/vx/ops/fullyconnected.h"
#include "tim/vx/ops/pool2d.h"
#include "tim/vx/ops/reshape.h"
#include "tim/vx/ops/softmax.h"
#include "tim/vx/ops/transpose.h"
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

template <typename T>
void WriteLE(uint8_t* p, T v) {
  std::memcpy(p, &v, sizeof(T));
}

constexpr std::array<uint32_t, 6> kOcbRemapBoilerplate = {
    0x08010E4Eu, 0xFF000000u, 0x08010E4Fu, 0x01000000u, 0x08010E50u, 0x01100000u};
constexpr std::array<uint32_t, 6> kShPipePreamble = {
    0x08015580u, 0x00000002u, 0x08010E02u, 0x00000701u, 0x48000000u, 0x00000701u};

bool MatchesWords6(const uint8_t* p, const std::array<uint32_t, 6>& w) {
  for (size_t i = 0; i < 6; ++i) {
    if (ReadLE<uint32_t>(p + i * 4) != w[i]) return false;
  }
  return true;
}

size_t CountNonInitOcbRemapClobbers(const std::vector<uint8_t>& nbg) {
  if (nbg.size() < 0x1A8) return 0;
  uint32_t dtab_off = ReadLE<uint32_t>(nbg.data() + 0x198);
  uint32_t dtab_sz = ReadLE<uint32_t>(nbg.data() + 0x19C);
  uint32_t cmd_data_off = ReadLE<uint32_t>(nbg.data() + 0x1A0);
  uint32_t init_sz = (dtab_sz >= 8 && static_cast<size_t>(dtab_off) + 8 <= nbg.size())
                         ? ReadLE<uint32_t>(nbg.data() + dtab_off + 4)
                         : 0x40u;
  size_t scan_start = std::min<size_t>(nbg.size(), static_cast<size_t>(cmd_data_off) + init_sz);
  size_t hits = 0;
  size_t pos = scan_start;
  while (pos + 24 <= nbg.size()) {
    if (nbg[pos] == 0x4Eu && nbg[pos + 1] == 0x0Eu && nbg[pos + 2] == 0x01u && nbg[pos + 3] == 0x08u) {
      if (ReadLE<uint32_t>(nbg.data() + pos + 8) == 0x08010E4Fu &&
          ReadLE<uint32_t>(nbg.data() + pos + 16) == 0x08010E50u) {
        ++hits;
      }
      pos += 4;
    } else {
      ++pos;
    }
  }
  return hits;
}

// Losslessly strip TIM-VX's 24-byte GL.OCB_REMAP (0x08010e4e/4f/50) boilerplate from op[1..N-1]
// command buffers (SH/NN/TP), preserving buf[0] INIT_STATES where the driver relocates SRAM remap.
bool SanitizeVpmnOcbRemap(std::vector<uint8_t>* nbg, size_t* out_stripped, size_t* out_shifted) {
  *out_stripped = 0;
  *out_shifted = 0;
  if (CountNonInitOcbRemapClobbers(*nbg) == 0) {
    return true;
  }
  if (nbg->size() < 0x1C8) {
    std::cerr << "ERROR: VPMN too small for OCB_REMAP sanitization\n";
    return false;
  }

  uint32_t s190_off = ReadLE<uint32_t>(nbg->data() + 0x190);
  uint32_t s190_sz = ReadLE<uint32_t>(nbg->data() + 0x194);
  uint32_t dtab_off = ReadLE<uint32_t>(nbg->data() + 0x198);
  uint32_t dtab_sz = ReadLE<uint32_t>(nbg->data() + 0x19C);
  uint32_t data_off = ReadLE<uint32_t>(nbg->data() + 0x1A0);
  uint32_t data_sz = ReadLE<uint32_t>(nbg->data() + 0x1A4);
  uint32_t s1c0_off = ReadLE<uint32_t>(nbg->data() + 0x1C0);
  uint32_t s1c0_sz = ReadLE<uint32_t>(nbg->data() + 0x1C4);

  auto in_bounds = [&](uint32_t off, uint32_t sz) {
    return static_cast<size_t>(off) + static_cast<size_t>(sz) <= nbg->size();
  };
  if (!in_bounds(s190_off, s190_sz) || !in_bounds(dtab_off, dtab_sz) ||
      !in_bounds(data_off, data_sz) || !in_bounds(s1c0_off, s1c0_sz)) {
    std::cerr << "ERROR: VPMN section bounds invalid during OCB_REMAP sanitization\n";
    return false;
  }

  uint32_t n_ops = s190_sz / 24u;
  uint32_t n_dtab = dtab_sz / 8u;
  uint32_t n_patches = s1c0_sz / 28u;

  std::unordered_set<uint32_t> cmd_didxs;
  std::unordered_set<uint32_t> coeff_didxs;
  for (uint32_t oi = 0; oi < n_ops; ++oi) {
    const uint8_t* op_p = nbg->data() + s190_off + static_cast<size_t>(oi) * 24u;
    uint32_t otype = ReadLE<uint32_t>(op_p);
    uint32_t d_idx = ReadLE<uint32_t>(op_p + 12);
    uint32_t p_start = ReadLE<uint32_t>(op_p + 16);
    uint32_t p_cnt = ReadLE<uint32_t>(op_p + 20);
    if (oi > 0 && (otype == 1u || otype == 2u || otype == 3u)) {
      if (d_idx >= n_dtab) {
        std::cerr << "ERROR: op[" << oi << "] d_idx " << d_idx << " out of range\n";
        return false;
      }
      cmd_didxs.insert(d_idx);
    }
    if (static_cast<size_t>(p_start) + p_cnt > n_patches) {
      std::cerr << "ERROR: op[" << oi << "] patch range out of bounds\n";
      return false;
    }
    for (uint32_t k = 0; k < p_cnt; ++k) {
      const uint8_t* pe = nbg->data() + s1c0_off + static_cast<size_t>(p_start + k) * 28u;
      uint32_t pt = ReadLE<uint32_t>(pe);
      uint32_t st = ReadLE<uint32_t>(pe + 8);
      uint32_t idx = ReadLE<uint32_t>(pe + 12);
      if (pt == 1u && (st == 5u || st == 6u || st == 7u) && idx != 0xFFFFFFFFu) {
        coeff_didxs.insert(idx);
      }
    }
  }
  if (cmd_didxs.count(0u)) {
    std::cerr << "ERROR: Non-init op unexpectedly references buf[0] INIT_STATES\n";
    return false;
  }
  for (uint32_t idx : cmd_didxs) {
    if (coeff_didxs.count(idx)) {
      std::cerr << "ERROR: Command buffer dtab[" << idx << "] overlaps coefficient buffer\n";
      return false;
    }
  }

  std::unordered_map<uint32_t, uint32_t> stripped_dtabs;
  size_t patched_p0 = 0;
  for (uint32_t oi = 1; oi < n_ops; ++oi) {
    const uint8_t* op_p = nbg->data() + s190_off + static_cast<size_t>(oi) * 24u;
    uint32_t otype = ReadLE<uint32_t>(op_p);
    uint32_t d_idx = ReadLE<uint32_t>(op_p + 12);
    uint32_t p_start = ReadLE<uint32_t>(op_p + 16);
    uint32_t p_cnt = ReadLE<uint32_t>(op_p + 20);
    if (otype != 1u && otype != 2u && otype != 3u) continue;

    uint8_t* dt_ent = nbg->data() + dtab_off + static_cast<size_t>(d_idx) * 8u;
    uint32_t roff = ReadLE<uint32_t>(dt_ent);
    uint32_t sz = ReadLE<uint32_t>(dt_ent + 4);
    if (static_cast<size_t>(roff) + sz > data_sz) {
      std::cerr << "ERROR: op[" << oi << "] command buffer out of bounds\n";
      return false;
    }
    size_t fo = static_cast<size_t>(data_off) + roff;
    auto it = stripped_dtabs.find(d_idx);
    uint32_t ocb_off = 0;
    if (it == stripped_dtabs.end()) {
      uint8_t* cmd = nbg->data() + fo;
      if (sz >= 24u && MatchesWords6(cmd, kOcbRemapBoilerplate)) {
        ocb_off = 0u;
      } else if (otype == 1u && sz >= 48u && MatchesWords6(cmd, kShPipePreamble) &&
                 MatchesWords6(cmd + 24, kOcbRemapBoilerplate)) {
        ocb_off = 24u;
      } else {
        std::cerr << "ERROR: op[" << oi << "] (otype=" << otype << ") dtab[" << d_idx
                  << "] missing expected 24B OCB_REMAP boilerplate\n";
        return false;
      }
      for (uint32_t scan = ocb_off + 24u; scan + 24u <= sz; ++scan) {
        if (MatchesWords6(cmd + scan, kOcbRemapBoilerplate)) {
          std::cerr << "ERROR: op[" << oi << "] dtab[" << d_idx << "] has multiple OCB_REMAP blocks\n";
          return false;
        }
      }
      if (sz <= ocb_off + 24u || ((sz - 24u) % 8u) != 0u) {
        std::cerr << "ERROR: op[" << oi << "] dtab[" << d_idx << "] unexpected size " << sz << "\n";
        return false;
      }
      std::memmove(cmd + ocb_off, cmd + ocb_off + 24u, sz - ocb_off - 24u);
      std::memset(cmd + sz - 24u, 0, 24u);
      WriteLE<uint32_t>(dt_ent + 4, sz - 24u);
      stripped_dtabs[d_idx] = ocb_off;
    } else {
      ocb_off = it->second;
    }

    for (uint32_t k = 0; k < p_cnt; ++k) {
      uint8_t* pe = nbg->data() + s1c0_off + static_cast<size_t>(p_start + k) * 28u;
      uint32_t pt = ReadLE<uint32_t>(pe);
      uint32_t doff = ReadLE<uint32_t>(pe + 4);
      if (pt == 0u) {
        if (doff < ocb_off + 24u) {
          std::cerr << "ERROR: op[" << oi << "] PATCH_TYPE_COMMAND dest_off 0x" << std::hex << doff
                    << " precedes stripped OCB block" << std::dec << "\n";
          return false;
        }
        uint32_t new_doff = doff - 24u;
        if (new_doff < 4u || fo + new_doff > nbg->size()) {
          std::cerr << "ERROR: op[" << oi << "] shifted dest_off out of bounds\n";
          return false;
        }
        uint32_t cmd_word = ReadLE<uint32_t>(nbg->data() + fo + new_doff - 4u);
        bool valid_cmd = false;
        if (otype == 2u) {
          valid_cmd = (cmd_word == 0x08010428u);
        } else if (otype == 3u) {
          valid_cmd = (cmd_word == 0x0801042Eu);
        } else {
          uint32_t lo = cmd_word & 0xFFFFu;
          valid_cmd = (cmd_word == 0x0801040Au) ||
                      (((cmd_word & 0xFFFF0000u) == 0x08040000u) && lo >= 0xD800u && lo <= 0xD8FFu);
        }
        if (!valid_cmd) {
          std::cerr << "ERROR: op[" << oi << "] (otype=" << otype << ") unexpected cmd_word 0x"
                    << std::hex << cmd_word << std::dec << " after shift\n";
          return false;
        }
        WriteLE<uint32_t>(pe + 4, new_doff);
        ++patched_p0;
      }
    }
  }

  size_t remaining = CountNonInitOcbRemapClobbers(*nbg);
  if (remaining != 0) {
    std::cerr << "ERROR: Post-sanitize check still found " << remaining << " GL.OCB_REMAP loads\n";
    return false;
  }
  *out_stripped = stripped_dtabs.size();
  *out_shifted = patched_p0;
  return true;
}

void StampName64(uint8_t* dst, const std::string& name) {
  std::memset(dst, 0, 64);
  std::memcpy(dst, name.data(), std::min<size_t>(63, name.size()));
}

void PrintShape(std::ostream& os, const tim::vx::ShapeType& dims) {
  os << "[";
  for (size_t d = 0; d < dims.size(); ++d) {
    if (d) os << ",";
    os << dims[d];
  }
  os << "]";
}

bool StampAndValidateVpmn(std::vector<uint8_t>* nbg,
                          const std::string& network_name,
                          const std::vector<std::string>& in_names,
                          const std::vector<std::string>& out_names,
                          const std::vector<tim::vx::ShapeType>& expected_out_dims,
                          bool allow_sram_check_skip,
                          bool sanitize_ocb_remap,
                          uint32_t expected_hw_target = kExpectedHwTarget) {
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

  if (in_count != in_names.size() || out_count != out_names.size() ||
      expected_out_dims.size() != out_names.size()) {
    std::cerr << "Compiled VPMN I/O count mismatch: in=" << in_count
              << " (expected " << in_names.size() << ") out=" << out_count
              << " (expected " << out_names.size() << ")\n";
    return false;
  }

  auto stamp_table = [&](uint32_t off, uint32_t sz, const std::vector<std::string>& names,
                         const std::vector<tim::vx::ShapeType>* expected_dims) -> bool {
    if (names.empty()) return true;
    if (off + sz > nbg->size() || sz % names.size() != 0) return false;
    uint32_t ent_sz = sz / static_cast<uint32_t>(names.size());
    if (ent_sz < 0x34 + 64) return false;
    for (size_t i = 0; i < names.size(); ++i) {
      uint8_t* ent = nbg->data() + off + i * ent_sz;
      if (expected_dims != nullptr) {
        uint32_t dim_count = ReadLE<uint32_t>(ent);
        if (dim_count > 6) {
          std::cerr << "ERROR: VPMN output[" << i << "] (" << names[i]
                    << ") has invalid dim_count=" << dim_count << "\n";
          return false;
        }
        tim::vx::ShapeType actual_dims;
        actual_dims.reserve(dim_count);
        for (uint32_t d = 0; d < dim_count; ++d) {
          actual_dims.push_back(ReadLE<uint32_t>(ent + 4 + d * 4));
        }
        if (actual_dims != (*expected_dims)[i]) {
          std::cerr << "ERROR: VPMN output[" << i << "] (" << names[i]
                    << ") shape mismatch (possible TIM-VX output reorder): actual=";
          PrintShape(std::cerr, actual_dims);
          std::cerr << " expected=";
          PrintShape(std::cerr, (*expected_dims)[i]);
          std::cerr << "\n";
          return false;
        }
      }
      StampName64(ent + 0x34, names[i]);
    }
    return true;
  };

  if (!stamp_table(in_off, in_sz, in_names, nullptr) ||
      !stamp_table(out_off, out_sz, out_names, &expected_out_dims)) {
    std::cerr << "Failed to validate/stamp tensor metadata into VPMN header\n";
    return false;
  }

  size_t ocb_stripped = 0;
  size_t ocb_shifted = 0;
  if (sanitize_ocb_remap) {
    if (!SanitizeVpmnOcbRemap(nbg, &ocb_stripped, &ocb_shifted)) {
      return false;
    }
  }

  std::printf("Compiled VPMN v%u.%u (%zu B) hw=0x%x core=%u pool=0x%x axi=0x%x vip=0x%x L=%u O=%u ocb_stripped=%zu name=%s\n",
              version >> 16, version & 0xFFFF, nbg->size(), hw_target,
              static_cast<unsigned>(core_count), pool_size, axi_sram, vip_sram,
              layer_count, op_count, ocb_stripped, network_name.c_str());

  if (allow_sram_check_skip) {
    return true;
  }
  if (hw_target != expected_hw_target) {
    std::cerr << "ERROR: hw_target 0x" << std::hex << hw_target
              << " != expected 0x" << expected_hw_target << std::dec << "\n";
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
  bool sanitize_ocb_remap = true;
  uint32_t expected_hw_target = kExpectedHwTarget;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--dag" && i + 1 < argc) {
      dag_path = argv[++i];
    } else if (a == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (a == "--hw-target" && i + 1 < argc) {
      expected_hw_target = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
    } else if (a == "--no-validate") {
      allow_sram_check_skip = true;
    } else if (a == "--no-sanitize-ocb") {
      sanitize_ocb_remap = false;
    } else {
      std::cerr << "Usage: pose_nbg_compiler --dag model.tvx1 --out model.nb "
                   "[--hw-target 0xd4] [--no-validate] [--no-sanitize-ocb]\n";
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
  std::vector<tim::vx::ShapeType> expected_out_dims;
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
    if (dt.attr == 3) {
      out_names.push_back(dt.name);
      expected_out_dims.push_back(dt.dims);
    }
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
    if (!tensors[i]) {
      std::cerr << "Failed to create TIM-VX tensor[" << i << "] " << d.name << "\n";
      return 1;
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
      case 8: {  // SIGMOID
        if (!op.params.empty() || op.in_ids.size() != 1 || op.out_ids.size() != 1) {
          std::cerr << "Invalid SIGMOID op[" << i << "]\n";
          return 1;
        }
        vx_op = graph->CreateOperation<tim::vx::ops::Sigmoid>();
        break;
      }
      case 9: {  // SOFTMAX: params=[beta_f32_bits, axis]
        if (op.params.size() != 2 || op.in_ids.size() != 1 || op.out_ids.size() != 1) {
          std::cerr << "Invalid SOFTMAX op[" << i << "]\n";
          return 1;
        }
        float beta = 0.0f;
        std::memcpy(&beta, &op.params[0], sizeof(float));
        int32_t axis = op.params[1];
        vx_op = graph->CreateOperation<tim::vx::ops::Softmax>(beta, axis);
        break;
      }
      case 10: {  // RESHAPE: params=[d0, d1, ...] (TIM-VX WHCN dims)
        if (op.params.empty() || op.params.size() > 6 || op.in_ids.size() != 1 ||
            op.out_ids.size() != 1) {
          std::cerr << "Invalid RESHAPE op[" << i << "]\n";
          return 1;
        }
        std::vector<uint32_t> sz;
        sz.reserve(op.params.size());
        for (int32_t dv : op.params) {
          if (dv <= 0) {
            std::cerr << "Invalid RESHAPE dim " << dv << " at op[" << i << "]\n";
            return 1;
          }
          sz.push_back(static_cast<uint32_t>(dv));
        }
        vx_op = graph->CreateOperation<tim::vx::ops::Reshape>(sz);
        break;
      }
      case 11: {  // TRANSPOSE: params=[p0, p1, ...] (TIM-VX WHCN perm)
        if (op.params.empty() || op.params.size() > 6 || op.in_ids.size() != 1 ||
            op.out_ids.size() != 1) {
          std::cerr << "Invalid TRANSPOSE op[" << i << "]\n";
          return 1;
        }
        std::vector<uint32_t> perm;
        perm.reserve(op.params.size());
        for (int32_t pv : op.params) {
          if (pv < 0) {
            std::cerr << "Invalid TRANSPOSE perm " << pv << " at op[" << i << "]\n";
            return 1;
          }
          perm.push_back(static_cast<uint32_t>(pv));
        }
        vx_op = graph->CreateOperation<tim::vx::ops::Transpose>(perm);
        break;
      }
      case 12: {  // ADD: params=[] (2 inputs, 1 output)
        if (!op.params.empty() || op.in_ids.size() != 2 || op.out_ids.size() != 1) {
          std::cerr << "Invalid ADD op[" << i << "]\n";
          return 1;
        }
        vx_op = graph->CreateOperation<tim::vx::ops::Add>();
        break;
      }
      case 13: {  // FULLY_CONNECTED: params=[axis, weights] (2 or 3 inputs, 1 output)
        if (op.params.size() != 2 || (op.in_ids.size() != 2 && op.in_ids.size() != 3) ||
            op.out_ids.size() != 1) {
          std::cerr << "Invalid FULLY_CONNECTED op[" << i << "]\n";
          return 1;
        }
        if (op.params[0] < 0 || op.params[1] < 0) {
          std::cerr << "Invalid FULLY_CONNECTED params at op[" << i << "]\n";
          return 1;
        }
        uint32_t axis = static_cast<uint32_t>(op.params[0]);
        uint32_t weights = static_cast<uint32_t>(op.params[1]);
        vx_op = graph->CreateOperation<tim::vx::ops::FullyConnected>(axis, weights);
        break;
      }
      default:
        std::cerr << "Unsupported op_type=" << op.op_type << " at op[" << i << "]\n";
        return 1;
    }
    if (!vx_op) {
      std::cerr << "Failed to create TIM-VX op_type=" << op.op_type << " at op[" << i << "]\n";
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

  if (!StampAndValidateVpmn(&nbg, network_name, in_names, out_names, expected_out_dims,
                              allow_sram_check_skip, sanitize_ocb_remap, expected_hw_target)) {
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
