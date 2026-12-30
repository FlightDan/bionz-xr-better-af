<div align="center">

# Better AI AF for BIONZ XR (Unofficial)

**Third-Party `FurNet` Human/Fursuit Pose & Wildlife AF Models and Vivante NPU Compilation Toolchain for BIONZ XR Cameras**

<p>
  <a href="#1-overview"><img src="https://img.shields.io/badge/Models-FurNet%20v5.0%20%26%20v5.1--Wild-3D6599?style=flat-square" alt="Models: FurNet v5.0 & v5.1-Wild" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-B54D4D?style=flat-square" alt="License: MITNC-1.0" /></a>
</p>

**[简体中文](README.md)** · **[Benchmarks](#2-quantitative-benchmarks)** · **[Wildlife AF](#24-wildlife--bird-two-stage-af-evaluation)** · **[Architecture](#3-architecture--training-pipeline)** · **[Usage](#4-usage--fine-tuning)** · **[Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)** · **[Roadmap](#45-roadmap)**

</div>

> **Research Goal & Tested Hardware**: This project investigates whether modern training, distillation, and quantization techniques bring substantial accuracy and efficiency gains to legacy embedded NPUs. Verified on **Sony α7CR Ver. 2.01**.
>
> **Independence Notice**: This is an independent, unofficial research project with no affiliation, sponsorship, or endorsement from Sony Group Corporation. Neither this repository nor its accompanying release artifacts **contain any source code, firmware binaries, stock model weights, or decryption keys copyrighted or owned under other intellectual property rights by Sony Group Corporation or its affiliates**.

---

## 1. Overview

The stock subject-recognition graphs in α7CR firmware are built on legacy architectures that struggle with extreme poses, foreground occlusion (chain-link fences, branches, tall grass), fursuits, and tropical species. This project provides the from-scratch **`FurNet v5` model family** and a complete local compilation toolchain outputting contract-compliant `VPMN v1.15` binaries:

- **Higher Accuracy at Lower Hardware Cost**: All four upgraded slots (`#07 / #08 / #12 / #13`) achieve **`100%` on-chip VIP SRAM residency**. Human/pose slots `#12 / #13` reduce depth from `139` to `47` layers and eliminate off-chip buffer spill; wildlife detector `#08` shrinks binary size by `37.7%` and cuts steady-state NPU simulation latency by **`45.1%`**, with the combined `#07 + #08` pair **`24.6%` smaller** than stock.
- **Zero-Invasion & Selective Replacement**: Neither `adam_app.bin` nor any `*.rsc` metadata is modified, reusing the camera's built-in tracking state machine and neck-based occluded-eye fallback; slots can be replaced individually on demand.
- **Customizable `FurNet v5` Model Family**:
  - **`FurNet-v5.0-human` (Slots `#12 / #13`)**: Trained from scratch on COCO `train2017` and pure empty-scene negatives, advancing both landscape (`#12` instance recall `84.5% → 98.2%`) and portrait (`#13` portrait eyes `63.6% →` **`89.3%`**).
  - **`FurNet-v5.0-fursuit` (Slots `#12 / #13`)**: Fine-tuned for multi-style fursuit tracking while outperforming stock on humans, lifting unseen fursuit eye `PCK@20` from `30.2%` to **`81.6%`** and occluded fursuit eyes from `26.9%` to **`87.5%`**.
  - **`FurNet-v5.1-Wild` (Slots `#08 → #07`)**: Native two-stage wildlife & bird AF upgrade (`#08` head detection + `#07` sub-pixel eye recognition) raising live `mVal-90` end-to-end eye lock from `71.7%` to **`83.3%`**, and significantly enhancing recognition of tropical birds and wildlife.

---

## 2. Quantitative Benchmarks

**Evaluation Protocol**:
- **Human / Fursuit Pose (`#12` `416×288` landscape, `#13` `288×416` portrait)**: Unified `RGB UINT8` letterbox contract with identical OpenPose PAF + `3×3` NMS decoding (`peak_thresh = 0.20`, `paf_thresh = 0.15`, `min_kps = 3`), measured via `PCK@20`.
- **Wildlife / Bird Two-Stage (`#08` `320×320` → `#07` `128×128`)**: Executed directly on compiled `VPMN v1.15` binaries using the Vivante `VIP9000NANODI_PID0XD4` emulator under unified cascade thresholds (`#08 score >= 0.35`, `obj >= 0.50`, ROI `expand = 1.35`, `#07 eye_peak >= 0.25`).

### 2.1 Human Pose Accuracy Benchmark (Slots `#12` & `#13`, Stock vs `FurNet-v5.0-human`)

![Figure 1: Human Pose Accuracy Benchmark (Slots #12 & #13)](docs/assets/benchmark_human_v5_0.png)

### 2.2 Held-Out Fursuit & Human Eye-Lock Parity Benchmark (Slots `#12` & `#13`)

Strictly zero-overlap held-out split covering diverse fursuit styles, profiles, low-light, multi-subject scenes, and occlusion:

![Figure 2: Unseen Fursuit Held-Out Evaluation & Human Eye Lock Parity (Slots #12 & #13)](docs/assets/benchmark_fursuit_v5_0.png)

### 2.3 Human & Fursuit Qualitative Comparisons

All qualitative plates below are rendered directly from compiled `slot_12.nb` binaries executed live on the `VIP9000NANODI_PID0XD4` `INT8` emulator with identical decoding thresholds.

#### 2.3.1 Challenging Human Scenes Wireframe Comparison (COCO `val2017`)

![Figure 3: Qualitative Wireframe Comparison on Real COCO val2017 Test Scenes](docs/assets/qual_coco_v5_0.png)

#### 2.3.2 Diverse Real-World Fursuit Wireframe Comparison

![Figure 4: Qualitative Wireframe Comparison on Diverse Real-World Fursuit Photography](docs/assets/qual_fursuit_v5_0.png)

---

### 2.4 Wildlife & Bird Two-Stage AF Evaluation

#### 2.4.1 General Wildlife Capability & NPU Efficiency (`FurNet-v5.1-Wild`, Slots `#08 → #07`)

![Figure 5: General Wildlife & Bird AF Capability and Live NPU Speed (Slots #08 -> #07)](docs/assets/benchmark_wildlife_general_v5_1.png)

![Figure 6: Qualitative Two-Stage Comparison on General Real-World Wildlife Scenes](docs/assets/qual_wildlife_general_v5_1.png)

#### 2.4.2 Hard Scenes: Tropical Birds/Parrots, Heavy Natural Occlusion & False-Alarm Control

![Figure 7: Challenging Wildlife Scenes: Natural Occlusion, Tropical/Exotic Species & False-Alarm Rate](docs/assets/benchmark_wildlife_hard_v5_1.png)

![Figure 8: Qualitative Two-Stage Comparison on Tropical Parrots/Birds & Heavy Natural Occlusion](docs/assets/qual_wildlife_hard_v5_1.png)

---

## 3. Architecture & Training Pipeline

### 3.1 Core Architecture Comparison

Pipeline: `PyTorch` (`FP16 AMP` + `ModelEMA`) → frozen `DINOv2-Large` cross-species distillation → folded-graph tail `QAT` & `QAT Soup` → static `8-bit` per-channel weights + `MSE` activation quantization → `VeriSilicon TIM-VX v1.1.34` (`VPMN v1.15`) compilation & live integer parity verification.

| Dimension | Stock Baseline (`ILCE-7CR v2.01`) | **`FurNet v5.0 / v5.1-Wild`** | Key Improvements |
|---|---|---|---|
| **Backbone & Re-Param** | `#12/#13`: 139 layers; `#08`: 87-layer SSD | **`QARepVGG + DBB`** (`1×3 / 3×1` anti-occlusion branches, losslessly folded to single `3×3 Conv`) | `#12/#13` reduced to 47 layers, `#08` to 67 layers & `37.7%` smaller with zero extra NPU ops |
| **Multi-Scale & Heads** | Local `stride-8` / static SSD | `#12/#13` `Deconv FPN`; `#08` **`RepBiFPN` + tight-head `TAL`**; `#07` **local `5×5` `DSNT`** | Eliminates bloated boxes & close-up fragmentation; sharper sub-pixel eye lock |
| **Export-Stripped Distillation** | None | **Frozen `DINOv2-Large` MGD distillation + `Self-EMA` clean→occluded consistency** | Penetrates camouflage, dark fur, and foliage; 100% stripped at `.nb` export (zero runtime cost) |
| **Quantization Pipeline** | Standard `INT8` PTQ | **Folded-graph tail `QAT` + `SYMMETRIC_PER_CHANNEL` + `MSE` clipping + `QAT Soup`** | ~`2×` lower quantization MAE; tight live `INT8` parity with FP32 |
| **Occlusion & VIP SRAM** | `#12/#13` off-chip buffer spill | **`Anti-Twig` occlusion synthesis + pure negatives + decoupled `#07` class/visibility** | 100% on-chip VIP SRAM residency across all 4 slots; `#08` steady-state sim time `-45.1%` |

### 3.2 Training & Compilation Workflow

- **`FurNet v5.0` (Slots `#12 / #13`)**: Stage 1 trains the human base from scratch on COCO `train2017` + pure negatives with export-stripped `DINOv2-Large` / occlusion distillation and folded-graph `QAT`; Stage 2 fine-tunes multi-style fursuits using automated body pre-labels and refined head/neck annotations.
- **`FurNet-v5.1-Wild` (Slots `#08 → #07`)**: `#08` trains a pan-species head detector with `Anti-Twig` occlusion augmentation and `TAL`; `#07` trains a sub-pixel eye recognizer using decoupled negative classification, visibility deadzone, `Self-EMA` twig distillation, and `5×5 DSNT`.
- **Compiler Extensions & Safety Audit**: [native/pose_nbg_compiler.cpp](native/pose_nbg_compiler.cpp) adds per-channel quantization and `#07/#08` output ops, and strips hardcoded `TIM-VX v1.1.34` `GL.OCB_REMAP` boilerplate from non-init ops so global SRAM remap registers are never clobbered. Every binary passes emulator parity and [tools/nab_tool.py](tools/nab_tool.py) contract checks before local repacking.

---

## 4. Usage & Fine-Tuning

### 4.1 Release Artifacts (Hosted on GitHub Releases)

All standalone checkpoints and compiled binaries are hosted on **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)** (latest stable: **[v5.0.0](https://github.com/FlightDan/bionz-xr-better-af/releases/tag/v5.0.0)**, with `.nb` camera binaries pinned at the top alongside `verify_audit_report.json` and `verify_SHA256SUMS.txt`):

| Release Asset | Format & Size | Intended Use |
|---|---:|---|
| `slot_{12,13}_furnet_v5_0_{human,fursuit}.nb` | `VPMN v1.15` (`~1.44 MiB`) | `ILCE-7CR Ver. 2.01` and contract-compatible bodies, human/fursuit slots `#12/#13` |
| `slot_{07,08}_furnet_v5_1_wild.nb` | `VPMN v1.15` (`1.80 / 2.36 MiB`) | `ILCE-7CR Ver. 2.01` and contract-compatible bodies, wildlife/bird slots `#07/#08` (`-24.6%` vs stock pair) |
| `weights-FurNet-v5.0-{human,fursuit}-slot{12,13}.pt`<br>`weights-FurNet-v5.1-wild-slot{07,08}.pt` | PyTorch FP32 (`~7.0 / 9.5–11.5 MB`) | Fine-tuning, custom subjects, custom resolutions |
| `weights-FurNet-v5.0-{human,fursuit}-slot{12,13}.onnx`<br>`weights-FurNet-v5.1-wild-slot{07,08}.onnx` | Folded FP32 ONNX (`~6.8 / 9.3–11.3 MB`) | Cross-camera recompilation or other NPUs (Acuity / TIM-VX / RKNN / TensorRT / NCNN / ORT) |
| `verify_audit_report.json` + `verify_SHA256SUMS.txt` | Audit & Checksums | Verifies tensor contracts, zero off-chip spill, register sanitization, and SHA-256 |

### 4.2 Keyless Local Repacking for Supported Cameras

Use the pure-stdlib, keyless [tools/nab_tool.py](tools/nab_tool.py) tool to verify and repack `.nb` files from **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases/latest)** into a plaintext `default.nab` lawfully extracted from your own camera (strict contract, zero-spill, and register-sanitization checks are enabled by default; select **`Animal/Bird`** recognition mode for wildlife):

```bash
# Example 1: Human / Fursuit slots only (#12 / #13; swap to _human for human-only)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 12=slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=slot_13_furnet_v5_0_fursuit.nb

# Example 2: Wildlife / Bird slots only (#07 / #08)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 7=slot_07_furnet_v5_1_wild.nb \
  --slot 8=slot_08_furnet_v5_1_wild.nb

# Example 3: Combined 4-slot upgrade (#07 / #08 + #12 / #13)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 7=slot_07_furnet_v5_1_wild.nb --slot 8=slot_08_furnet_v5_1_wild.nb \
  --slot 12=slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=slot_13_furnet_v5_0_fursuit.nb
```

> **Important Before Flashing**: Read [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#6-与-a7cr-hybrid-firmware方法-b集成及实机安全规范) first. Always create a full read-only factory backup, restore stock `default.nab` permissions and ownership (`0644 / 57285:1000`), invalidate the WBI4 hibernation image, and remove the battery for ≥ 60 s for a cold boot. Never flash `ILCE-7CR Ver. 2.01` `.nb` binaries directly onto other camera models or firmware versions.

### 4.3 Adapting to Other BIONZ XR Bodies or Embedded NPUs

1. **Inspect Target Camera Contract**:
   ```bash
   python tools/nab_tool.py inspect --nab /path/to/target_default.nab
   ```
2. **Export Folded FP32 ONNX**:
   ```bash
   python tools/export_onnx.py \
     --ckpt weights-FurNet-v5.0-human-slot12.pt \
     --out weights-FurNet-v5.0-human-slot12.onnx \
     --slot 12
   ```
3. **Recompile & Audit for Target Contract** (register the target `SlotSpec` in [fursuit_pose/schema.py](fursuit_pose/schema.py) or [wildlife_af/schema.py](wildlife_af/schema.py)):
   ```bash
   python -m fursuit_pose.export_v5 \
     --ckpt weights-FurNet-v5.0-human-slot12.pt \
     --slot 12 --calib-dir ./calib --calib-count 32 \
     --out-nb ./compiled/slot_12_furnet_v5_0_human.nb
   python tools/preview_and_audit.py audit-nb \
     --stock-nab /path/to/target_default.nab \
     --slot 12=./compiled/slot_12_furnet_v5_0_human.nb
   ```

### 4.4 Fine-Tuning on Custom Subjects

Fine-tune with [fursuit_pose/train_v5.py](fursuit_pose/train_v5.py) (human/fursuit) or `wildlife_af/` ([train_aed_v51.py](wildlife_af/train_aed_v51.py) / [train_det.py](wildlife_af/train_det.py)), mixing regular positives with pure empty-scene negatives to prevent forgetting:

```bash
python -m fursuit_pose.train_v5 \
  --coco-json /path/to/custom_merged.json \
  --image-dir /path/to/images \
  --neg-dir /path/to/pure_negatives \
  --slot 12 --epochs-main 12 --epochs-qat 4 \
  --batch-size 16 --lr 4e-4 --no-dino \
  --out-prefix ./work/furnet_custom_s12
```
*(Pass `--init-from-v5 /path/to/pre_qat_best.pt` to warm-start; remove `--no-dino` and pass `--dino-weights` to enable `DINOv2-Large` distillation.)*

Additional documentation (currently in Chinese):
- Local setup, training hyperparameters, and compilation guide: [HANDOFF.md](HANDOFF.md)
- 17-slot quantization contracts, SRAM formulas, and reverse-engineering reference: [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)

### 4.5 Roadmap

- [x] **Native Wildlife & Bird Two-Stage Upgrade (`FurNet-v5.1-Wild`, `#07 + #08`)**
- [x] **`v5` Stack Backport to Human & Fursuit Slots (`FurNet v5.0`, `#12 + #13`)**
- [ ] **Hard-Regime & Portrait Accuracy Push (`v5.2 / v6.0`)**: Collect targeted dark-coat wildlife and portrait data for a dedicated retraining cycle to improve low-light dark-coat head detection & dark hard-negative suppression (currently `blind_dark` `51.5%` head recall and `13.3%` dark hard-neg FPR) and narrow `FurNet-v5.0-fursuit`'s portrait `#13` human eye-lock gap vs `FurNet-v5.0-human` (`69.7%` vs `89.3%`, already above `63.6%` stock).
- [ ] **Additional Native Subject Categories**: Extend the `v5` training methodology to insect and vehicle (car/train/airplane) slots.
- [ ] **Automated Cross-Camera Contract Tooling**: Automatically parse target `default.nab` quantization contracts from other BIONZ XR bodies and generate matching `SlotSpec` and export configs.

---

## 5. License & Legal Notices

### 5.1 License (MITNC-1.0)

Source code, documentation, benchmarks, and original `FurNet` model weights in this repository are released under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

- **Summary**: `MITNC-1.0` is a custom source-available license (not an OSI-approved open-source license). To all non-Excluded individuals, researchers, and commercial entities, it grants full MIT-style permissions free of charge (use, copy, modify, merge, publish, distribute, sublicense, and sell), while Section 2 excludes Anthropic, PBC (and its affiliates and automated systems) and expressly reserves text-and-data-mining (TDM) rights under EU Directive `2019/790` Art. 4(3). Refer to [LICENSE](LICENSE) for full terms.
- **Third-Party Components**: Upstream tools and public datasets (`TIM-VX`, `PyTorch`, `DINOv2`, `COCO`, etc.) remain governed by their respective original licenses.

### 5.2 Trademarks

`Sony`, `α`, `Alpha`, `ILCE-7CR`, `BIONZ`, and `BIONZ XR` are registered trademarks of Sony Group Corporation and its affiliates; `VeriSilicon`, `Vivante`, and `TIM-VX` belong to VeriSilicon Holdings Co., Ltd. All such names are used strictly for nominative fair use to describe hardware compatibility and imply no official endorsement or affiliation.

### 5.3 Disclaimer of Warranty & Liability

Modifying camera firmware or internal AI dictionary files is a high-risk operation that may **void official warranties, cause autofocus malfunctions, result in missed shots, or permanently brick the device**. This project is provided strictly **"AS IS"**, without warranty of any kind, express or implied. Always create a complete factory backup before writing anything to hardware. All risks and consequences are borne solely by the user.

### 5.4 Intellectual Property & Clean-Room Compliance

- **No Proprietary Vendor Assets**: Neither this repository nor its accompanying GitHub Releases distribute or contain any source code, decompiled/disassembled listings, firmware images, system binaries (including without limitation `adam_app.bin`, `default.nab`, or `*.rsc`), stock model weights (stock `*.nb`), cryptographic keys, or technological-protection-measure (TPM) circumvention tools copyrighted, owned, or held as trade secrets by Sony Group Corporation, its affiliates, or upstream silicon/software vendors.
- **Independent Implementation & Clean Provenance**: All training pipelines, graph exporters, and utility scripts in this repository are independently authored. All `FurNet` and `FurNet-Wild` architectures and weights are trained strictly from scratch on public datasets (e.g., COCO `train2017` and public wildlife/bird datasets) and independently curated annotations, with **zero parameter extraction, weight reuse, or knowledge distillation from stock firmware models**.
- **Interoperability Scope**: Hardware container layouts and tensor quantization contracts documented or referenced herein (input/output dimensions, channel semantics, `scale/zp`, and `VPMN` interface parameters) are limited strictly to uncopyrightable interface specifications necessary for hardware-software interoperability under applicable statutory exceptions and fair-use principles. Any on-device validation requires the end user to locally supply plaintext files lawfully extracted from hardware they own, in compliance with applicable local laws.

### 5.5 Acknowledgments

- [VeriSilicon/TIM-VX](https://github.com/VeriSilicon/TIM-VX) (`v1.1.34`): OpenVX graph compiler and `VIP9000NANODI_PID0XD4` emulator runtime.
- [COCO Dataset](https://cocodataset.org/), `NABirds`, `CUB-200-2011`, `AnimalWeb`, `AP-10K`, and `Birds-525`: Public human keypoint and cross-species wildlife/bird benchmarks and training sets.
- [Meta AI DINOv2](https://github.com/facebookresearch/dinov2): Training-time offline semantic distillation teacher (completely stripped at export).
- [Wikimedia Commons](https://commons.wikimedia.org/) photographers and CC community: Public Creative Commons wildlife photographs used in the Figures 6 & 8 real-world wildlife and natural occlusion evaluations.
- [fwtool.py](https://github.com/DavidBuchanan314/fwtool.py) & [Sony-PMCA-RE](https://github.com/ma1co/Sony-PMCA-RE): Public camera container format research (no decryption keys are included in this repository).
