<div align="center">

# Better AI AF for BIONZ XR (Unofficial)

**Third-Party `FurNet` Pose AF Model and Vivante NPU Compilation Toolchain for BIONZ XR Cameras**

<p>
  <a href="#1-overview"><img src="https://img.shields.io/badge/Model-FurNet%20v4.1-3D6599?style=flat-square" alt="Model: FurNet v4.1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-B54D4D?style=flat-square" alt="License: MITNC-1.0" /></a>
</p>

**[简体中文](README.md)** · **[Benchmarks](#2-quantitative-benchmarks)** · **[Qualitative Comparisons](#23-qualitative-comparisons)** · **[Porting & Fine-Tuning](#4-porting-furnet-to-other-cameras-and-fine-tuning)** · **[Roadmap](#44-roadmap)**

</div>

> **Research Goal & Tested Hardware**: This framework explores whether modern training and inference techniques (structural re-parameterization, multi-scale feature pyramids, and export-stripped auxiliary supervision) yield measurable accuracy and hardware-efficiency gains on legacy embedded NPUs. End-to-end verification has been completed on **Sony α7CR Ver. 2.01**.
>
> **Independence Notice**: This is an independent, unofficial research project with no affiliation, sponsorship, or endorsement from Sony Group Corporation. Neither this repository nor its accompanying release artifacts **contain any source code, firmware binaries, stock model weights, or decryption keys copyrighted or owned under other intellectual property rights by Sony Group Corporation or its affiliates**.

---

## 1. Overview

The stock human-pose model shipped in α7CR firmware is built on an early TensorFlow 1.x OpenPose architecture (`139` layers). This project brings a modern deep-learning stack to the platform, providing the from-scratch **`FurNet` model family** and a complete local compilation toolchain outputting contract-compliant `VPMN v1.15` binaries:

- **Stronger Accuracy & Hardware Efficiency**: Replaces the legacy `139`-layer OpenPose graph with a compact modern architecture achieving higher keypoint recall and tracking stability at lower hardware cost — both `slot_12` and `slot_13` achieve `100%` on-chip VIP SRAM residency (`pool_size = 0x0`), reducing depth from `139` to `47` layers (`-66.2%`) and shrinking binary size by `13%–15%`.
- **Zero-Invasion & Sustainable Toolchain**: Replaces the obsolete TF 1.x workflow with a modern PyTorch + local TIM-VX compilation pipeline while strictly honoring the native tensor contract. Neither `adam_app.bin` nor any `*.rsc` metadata is modified, seamlessly reusing the camera's built-in tracking state machine and `KP 14/15` neck-based occluded-eye fallback (via accurate `ch17 = neck` predictions).
- **Customizable `FurNet` Model Family**: Breaks the closed-box limitation of stock firmware models and enables targeted optimization for occlusions, fursuits, and other challenging subjects. Two independent weights are provided:
  - **`FurNet-v4.1-human`**: Trained from scratch strictly on COCO `train2017` and verified empty-scene negatives, substantially boosting human head, eye, ear, neck, and body recall.
  - **`FurNet-v4.1-fursuit`**: Fine-tuned to support Western Toony, Japanese Kemono, Realistic dark-fur, and profile close-up fursuit tracking (eyes, snout, ear bases, and neck collar) while outperforming the stock baseline on human benchmarks.

---

## 2. Quantitative Benchmarks

Both models (`FurNet-v4.1-human` and `FurNet-v4.1-fursuit`) outperform the stock baseline across multiple evaluation benchmarks.

**Evaluation Protocol**: All models are evaluated under the unified `416×288` `RGB` `UINT8` (`scale = 1/255, zp = 0`) letterbox contract using an identical OpenPose PAF + `3×3` NMS decoder (`peak_thresh = 0.20`, `paf_thresh = 0.15`, `min_kps = 3`). Keypoint accuracy is measured via `PCK@20` (fraction of ground-truth keypoints localized within `<= 20%` of shoulder width).

### 2.1 Human Pose Benchmark (COCO `val2017`, `N = 120` & `N = 400`)

![Figure 1: Human Pose Evaluation on COCO val2017](docs/assets/benchmark_human_2_1.png)

> **Figure 1**: Human pose evaluation on COCO `val2017`. (a) Instance recall and per-region `PCK@20` on `N = 120` comparing the stock baseline against `FurNet-v4.1-human` and `FurNet-v4.1-fursuit` (overall head `61.1% → 70.6% / 69.5%`, instance recall `85.8% → 98.3% / 95.0%`); (b) full three-model comparison across the extended `N = 400` validation split (overall head `62.8% → 70.4% / 68.8%`, instance recall `84.5% → 97.8% / 96.0%`, body `34.7% → 46.7% / 45.4%`).

### 2.2 Held-Out Fursuit Benchmark (`val_fursuit_neon_gt`, `N = 32`)

Strictly isolated from the training set by both filename and source-shoot path (zero overlap), spanning Toony, Kemono, Realistic, profile, low-light, and multi-subject scenes:

![Figure 2: Unseen Fursuit Held-Out Evaluation](docs/assets/benchmark_fursuit_2_2.png)

> **Figure 2**: Instance recall and per-region `PCK@20` on the held-out unseen fursuit benchmark (`N = 32`). `FurNet-v4.1-fursuit` raises overall head `PCK@20` from `22.0%` (stock) to `95.6%`, eyes from `29.1%` to `96.2%`, and neck from `53.1%` to `90.3%` (directly activating the body's native `KP 14/15` occluded-eye fallback).

### 2.3 Qualitative Comparisons

#### 2.3.1 Challenging Human Scenes Wireframe Comparison (COCO `val2017`)

Representative challenging scenes from public COCO `val2017` where stock `slot_12.nb` misses subjects or fractures skeletons (extreme dynamic action, strong backlight/rear view, dense foreground fence occlusion, and low-light multi-person), decoded under identical `416×288` inputs and PAF thresholds:

![Figure 3: Qualitative Wireframe Comparison on Challenging COCO val2017 Scenes](docs/assets/qual_coco_2_3_1.png)

> **Figure 3**: Qualitative wireframe comparison on challenging COCO `val2017` scenes. (a) Extreme horizontal surfing pose: stock completely misses the subject while `v4.1` locks full torso and limbs; (b) strong sunset backlight rear view: stock loses `ch17` neck, torso, and arms while `v4.1` reconstructs the full upper body; (c) chain-link fence occlusion: stock misses the outfielder and fragments the batter while `v4.1` tracks all 4 players; (d) low-light indoor multi-person: stock drops the standing subject's head and seated legs while both `v4.1-human` and `v4.1-fursuit` lock all 3 subjects cleanly without human-domain regression.

#### 2.3.2 Real-World Fursuit Photography Wireframe Comparison

Side-by-side comparison generated directly from compiled `VPMN v1.15` `slot_12.nb` binaries using the Vivante `VIP9000NANODI_PID0XD4` `INT8` emulator under identical `416×288` inputs and PAF decoding thresholds (`peak_thresh = 0.20`, `paf_thresh = 0.15`):

![Figure 4: Qualitative Wireframe Comparison on Diverse Real-World Fursuit Photography](docs/assets/qual_fursuit_2_3_2.png)

> **Figure 4**: Qualitative wireframe comparison on diverse real-world fursuit photography. (a) Dark-fur indoor kemono portrait: stock completely misses the subject and zero-shot `v4.1-human` produces noisy head keypoints, while `v4.1-fursuit` cleanly locks the nose, eyes, ear roots, `ch17` neck, and crossed arms; (b) outdoor full-body white-fluff kemono: stock drops the eyes and ears, whereas `v4.1-fursuit` locks all head keypoints, scarf-occluded neck, and full-body limbs; (c) extreme backlit realistic wolf silhouette: stock misses entirely and `v4.1-human` recovers only a partial torso, while `v4.1-fursuit` detects head keypoints, neck, and upper-body structure in pitch-dark shadow; (d) 3-fursuit close-up hug: both stock and `v4.1-human` miss all three heads, whereas `v4.1-fursuit` cleanly separates and tracks all three overlapping subjects.

---

## 3. Architecture & Training Pipeline

### 3.1 Tech Stack & Improvements Over Stock

End-to-end pipeline: `PyTorch` (`FP16 AMP` + `ModelEMA` + `Warmup-Cosine`) → offline `YOLO26x-Pose` body pre-labeling → static `8-bit AFFINE_ASYMM PTQ` + custom `TVX1` IR → `VeriSilicon TIM-VX v1.1.34` (`VPMN v1.15`) compilation & `nbg_runner` integer parity verification.

| Dimension | Stock Baseline (TF 1.x OpenPose) | Ours (`FurNet v4.1` Stack) | Practical Training & On-Camera Gains |
|---|---|---|---|
| **Backbone & Fusion** | Serial `139` layers / `271` ops | Training-time `RepBlock` (`3×3 + 1×1 + Identity BN`) + folded input RGB normalization, algebraically collapsed at export to single `3×3 Conv + ReLU` (`max_diff = 2.38e-6`) | Compact **`47` layers / `120` ops (`-66.2%`)** with stronger feature capacity and zero extra NPU ops |
| **Receptive Field** | Plain `stride-8` local conv stack | Hardware-verified `VSI_NN_OP_DECONVOLUTION` dual-scale FPN (`stride-32 → 16 → 8`, emulator parity `100% <= 2 LSB`) | Resolves close-up head portraits, steep profiles, and long-snout fragmentation |
| **Quantization-Robust Supervision** | Standard `MSE` regression (fragile under `8-bit` PTQ) | Training-only **foreground-aligned Focal head (`fg_aux`)** + **empty-scene Top-K deadzone spike suppression (`neg_peak`)**, completely stripped on `.nb` export | Cleaner `INT8` heatmap SNR and background suppression with **zero inference latency or SRAM overhead** |
| **On-Chip SRAM Residency** | `pool_size = 0x3df40` (`247.8 KB` off-chip spill) | Peak intermediate tensors constrained strictly below `2 MiB VIP SRAM` | **`pool_size = 0x0` (`100%` on-chip VIP SRAM residency)** and `13%–15%` smaller `.nb` binaries |
| **Generalization & Body Integration** | Standard human poses only | Dedicated human + fursuit weights with reinforced `ch17 = neck` supervision | Zero `adam_app.bin` edits; human recall **`98.3%`**, fursuit head **`95.6%`**, native neck-to-eye fallback preserved |

### 3.2 Two-Stage Training & Compilation Workflow

- **Stage 1 (`FurNet-v4.1-human` Base)**: Trained from scratch on full COCO `train2017` (filtering `iscrowd` and masking crowd non-foreground regions) plus verified person-free negative scenes, with **zero stock-model distillation**.
- **Stage 2 (`FurNet-v4.1-fursuit` Fine-Tuning)**: Offline `YOLO26x-Pose` body pre-labeling followed by manual refinement of the 6 core head/neck keypoints (`nose`, anatomical `l_eye / r_eye`, `l_ear / r_ear` bases, `ch17 neck`), weighted oversampling of dark-fur realistic/profile hard cases, mixed with human samples and empty-scene negatives.
- **Static Quantization & NBG Compilation**: 32 diverse representative calibration images drive static `8-bit` PTQ and `TVX1` export, compiled via `TIM-VX v1.1.34` into `VPMN v1.15` (`hw_target = 0xd4`, `core_count = 1`) binaries (`slot_12.nb` / `slot_13.nb`).
- **Contract Audit & Keyless Repacking**: Full quantization contract and `nbg_runner` numerical parity verification via `tools/preview_and_audit.py audit-nb`, followed by pure-stdlib, keyless slot replacement via `tools/nab_tool.py replace` into the user's own extracted plaintext `default.nab`.

---

## 4. Porting FurNet to Other Cameras and Fine-Tuning

### 4.1 Release Artifacts (Hosted on GitHub Releases)

To keep the Git repository lightweight, all binary checkpoints and compiled artifacts are distributed via **GitHub Releases** (bundled with `SHA256SUMS.txt` and `LICENSE`):

Neither this repository nor its Release artifacts contain any Sony proprietary or copyrighted code, firmware binaries, or stock model weights.

| Release Asset | Format & Size | Intended Use |
|---|---:|---|
| `FurNet-v4.1-{human,fursuit}-s{12,13}.pt` | PyTorch FP32 (`~7.9 MB`) | Incremental fine-tuning, new subject domains, custom input sizes |
| `FurNet-v4.1-{human,fursuit}-{416x288,288x416}.onnx` | Folded FP32 ONNX (`~4.2 MB`) | Cross-camera recompilation (TIM-VX / Vivante Acuity) or other NPUs (RKNN / TensorRT / NCNN / ORT) |
| `FurNet-v4.1-{human,fursuit}-ilce7cr-v201-slot{12,13}.nb` | `VPMN v1.15` (`~1.1 MB`) | Strictly for `ILCE-7CR` Ver. 2.01 (`hw_target = 0xd4`) contract-matched repacking |
| `FurNet-v4.1-{human,fursuit}-audit_report.json` + `SHA256SUMS.txt` | Audit & Checksums | Verifies tensor shapes, `scale/zp`, `pool_size = 0x0`, and SHA-256 integrity |

### 4.2 Adapting to Other BIONZ XR Bodies or Embedded NPUs

Different BIONZ XR models or firmware revisions may differ in input resolution, quantization `scale/zp`, Vivante `hw_target` PID, or `VPMN` version. **Never flash `ILCE-7CR` `.nb` binaries directly onto another model.** Recommended porting flow:

1. **Inspect Target Camera Contract**: Inspect your own extracted plaintext `default.nab` using the keyless stdlib tool to read target dimensions, `scale/zp`, `hw_target`, and `VIP SRAM` budget:
   ```bash
   python tools/nab_tool.py inspect --nab /path/to/target_default.nab
   ```
2. **Export Folded FP32 ONNX**: Losslessly folds all `RepBlock` and `BN` layers and strips `fg_aux` into standard opset-13 ONNX for Vivante Acuity, RKNN, TensorRT, NCNN, or ONNX Runtime (supports any multiple-of-32 `--width` / `--height`):
   ```bash
   python tools/export_onnx.py \
     --ckpt FurNet-v4.1-human-s12.pt \
     --out FurNet-v4.1-human-416x288.onnx \
     --slot 12
   ```
3. **Recompile & Audit for Target Contract**: Register the target `SlotSpec` in [fursuit_pose/schema.py](fursuit_pose/schema.py), run static PTQ calibration with 32 representative images, and run contract audit before repacking:
   ```bash
   python -m fursuit_pose.export_quant \
     --ckpt FurNet-v4.1-human-s12.pt --slots 12 --calib-dir ./calib --calib-count 32 --out-dir ./compiled
   python tools/preview_and_audit.py audit-nb \
     --stock-nab /path/to/target_default.nab --slot 12 --nb ./compiled/slot_12.nb
   ```

### 4.3 Fine-Tuning on Custom Subjects

To adapt `FurNet` to custom domains (pets, wildlife, sports, or specialized occlusions), start from the clean human base `FurNet-v4.1-human-s12.pt` (`--init-from` automatically inherits the full `v4` architecture config) mixed with human samples and empty-scene negatives:

```bash
python -m fursuit_pose.train \
  --init-from FurNet-v4.1-human-s12.pt \
  --coco-json /path/to/custom_merged.json \
  --image-dir /path/to/images \
  --slot 12 --epochs 25 --batch-size 16 --lr 3e-4 \
  --fg-aux-weight 0.25 --neg-peak-weight 0.20 --augment --ema --amp \
  --out ./work/furnet_custom_s12.pt
```

Additional documentation (currently in Chinese):
- Full local environment setup, training hyperparameters, and compilation guide: [HANDOFF.md](HANDOFF.md)
- Complete 17-slot quantization contract, SRAM formulas, and reverse-engineering reference: [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)

### 4.4 Roadmap

- **Better Wildlife Recognition**: Expand annotation pipelines and non-human head/eye keypoint definitions for wildlife (birds, canines/felines, insects) to improve tracking recall in natural habitats.
- **Lower Background & Empty-Scene Noise**: Further refine hard-negative mining, foreground-background contrastive constraints, and low-bit quantization robustness to push complex-texture false peaks closer to zero while preserving high recall.
- **Automated Cross-Camera Contract Tooling**: Automatically parse target `default.nab` quantization contracts from other BIONZ XR models and generate matching export/calibration configurations.

---

## 5. License & Legal Notices

### 5.1 License (MITNC-1.0)

Source code, documentation, benchmarks, and original `FurNet` model weights in this repository are released under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

- **Summary**: `MITNC-1.0` is a custom source-available license (not an OSI-approved open-source license). To all non-Excluded individuals, researchers, and commercial entities, it grants full MIT-style permissions free of charge (use, copy, modify, merge, publish, distribute, sublicense, and sell), while Section 2 excludes Anthropic, PBC (and its affiliates and automated systems) and expressly reserves text-and-data-mining (TDM) rights under EU Directive `2019/790` Art. 4(3). Refer to [LICENSE](LICENSE) for full terms.
- **Third-Party Components**: Upstream tools and public datasets (`TIM-VX`, `PyTorch`, `COCO`, etc.) remain governed by their respective original licenses.

### 5.2 Trademarks

`Sony`, `α`, `Alpha`, `ILCE-7CR`, `BIONZ`, and `BIONZ XR` are registered trademarks of Sony Group Corporation and its affiliates; `VeriSilicon`, `Vivante`, and `TIM-VX` belong to VeriSilicon Holdings Co., Ltd. All such names are used strictly for nominative fair use to describe hardware compatibility and imply no official endorsement or affiliation.

### 5.3 Disclaimer of Warranty & Liability

Modifying camera firmware or internal AI dictionary files is a high-risk operation that may **void official warranties, cause autofocus malfunctions, result in missed shots, or permanently brick the device**. This project is provided strictly **"AS IS"**, without warranty of any kind, express or implied. Always create a complete factory backup before writing anything to hardware. All risks and consequences are borne solely by the user.

### 5.4 Acknowledgments

- [VeriSilicon/TIM-VX](https://github.com/VeriSilicon/TIM-VX) (`v1.1.34`): OpenVX graph compiler and `VIP9000NANODI_PID0XD4` emulator runtime.
- [COCO Dataset](https://cocodataset.org/): Public human keypoint benchmark and training dataset.
- [fwtool.py](https://github.com/DavidBuchanan314/fwtool.py) & [Sony-PMCA-RE](https://github.com/ma1co/Sony-PMCA-RE): Public camera container format research (no decryption keys are included in this repository).

### 5.5 Intellectual Property & Clean-Room Compliance

- **No Proprietary Vendor Assets**: Neither this repository nor its accompanying GitHub Releases distribute or contain any source code, decompiled/disassembled listings, firmware images, system binaries (including without limitation `adam_app.bin`, `default.nab`, or `*.rsc`), stock model weights (stock `*.nb`), cryptographic keys, or technological-protection-measure (TPM) circumvention tools copyrighted, owned, or held as trade secrets by Sony Group Corporation, its affiliates, or upstream silicon/software vendors.
- **Independent Implementation & Clean Provenance**: All training pipelines, graph exporters, and utility scripts in this repository are independently authored. All `FurNet` architectures and weights are trained strictly from scratch on public datasets (e.g., COCO `train2017`) and independently curated annotations, with **zero parameter extraction, weight reuse, or knowledge distillation from stock firmware models**.
- **Interoperability Scope**: Hardware container layouts and tensor quantization contracts documented or referenced herein (input/output dimensions, channel semantics, `scale/zp`, and `VPMN` interface parameters) are limited strictly to uncopyrightable interface specifications necessary for hardware-software interoperability under applicable statutory exceptions and fair-use principles. Any on-device validation requires the end user to locally supply plaintext files lawfully extracted from hardware they own, in compliance with applicable local laws.
