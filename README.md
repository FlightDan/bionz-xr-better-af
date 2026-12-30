<div align="center">

# Better AI AF for BIONZ XR (Unofficial)

**面向搭载 BIONZ XR 微单平台的 `FurNet` 姿态与野生动物对焦模型及 NPU 编译工具链**

<p>
  <a href="#1-简述"><img src="https://img.shields.io/badge/Models-FurNet%20v5.0%20%26%20v5.1--Wild-3D6599?style=flat-square" alt="Models: FurNet v5.0 & v5.1-Wild" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-B54D4D?style=flat-square" alt="License: MITNC-1.0" /></a>
</p>

**[English](README_EN.md)** · **[对比跑分](#2-对比跑分)** · **[野生动物评测](#24-野生动物与鸟类两阶段评测)** · **[技术栈与架构](#3-技术栈与训练方法)** · **[如何使用](#4-如何使用和继续微调)** · **[Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)** · **[Roadmap](#45-roadmap)**

</div>

> **项目目的与已测试平台**：本项目探索在早期嵌入式 NPU 平台上引入现代训练、蒸馏与量化方法能否带来实质性的精度与硬件效率改进。当前已在 **Sony α7CR Ver. 2.01** 上完成验证。
>
> **独立性声明**：本项目为独立开发的非官方（Unofficial）研究项目，与 Sony Group Corporation 无任何隶属、赞助或授权关系。本仓库及随附发布产物**不包含任何由 Sony Group Corporation 及其关联公司享有著作权（版权）或其他知识产权的源代码、固件二进制文件、原厂模型权重或解密密钥**。

---

## 1. 简述

α7CR 原厂视觉识别模型架构较为陈旧，在极端姿态、前景遮挡（铁丝网、树枝、高草）、兽装与热带物种上容易失锁。本项目提供从零独立训练、严格兼容原厂接口的 **`FurNet v5` 模型家族**与完整本地编译工具链（输出标准 `VPMN v1.15`）：

- **更高的识别精度与更低的硬件开销**：四槽（`#07 / #08 / #12 / #13`）均达成 **`100%` 片上高速 VIP SRAM 驻留**。人像姿态槽位 `#12 / #13` 层数由原厂 `139` 层精简至 `47` 层，彻底消除片外显存溢出；动物/鸟类检测槽位 `#08` 模型体积缩减 `37.7%`、实机 NPU 稳态仿真耗时降低 **`45.1%`**，双槽合并体积较原厂缩减 **`24.6%`**。
- **零侵入与按需替换**：不修改 `adam_app.bin` 与任何 `*.rsc` 元数据文件，直接复用 `ILCE-7CR` Ver. 2.01 原生跟踪状态机及颈部遮挡眼部救回逻辑，支持按需单独替换。
- **可定制的 `FurNet v5` 模型家族**：
  - **`FurNet-v5.0-human`（Slots `#12 / #13`）**：仅使用 COCO `train2017` 与纯空景负样本从零训练，全面提升横竖屏真人头颈眼耳及躯干召回（`#12` 实例召回 `84.5% → 98.2%`，`#13` 竖屏眼部 `63.6% →` **`89.3%`**）。
  - **`FurNet-v5.0-fursuit`（Slots `#12 / #13`，兽装微调）**：在保持真人表现全面优于原厂的前提下，原生支持多风格兽装追焦，未见兽装眼部 `PCK@20` 由原厂 `30.2%` 提升至 **`81.6%`**，遮挡兽装眼部由 `26.9%` 提升至 **`87.5%`**。
  - **`FurNet-v5.1-Wild`（Slots `#08 → #07`，原生动物/鸟类两阶段）**：`#08` 头部探测与 `#07` 亚像素眼部识别协同升级，在 `mVal-90` 实机评测中将端到端锁眼由原厂 `71.7%` 提升至 **`83.3%`**，并显著增强了热带鸟/动物的识别能力。

---

## 2. 对比跑分

**评测协议**：
- **人像 / 兽装姿态（`#12` `416×288` 横屏、`#13` `288×416` 竖屏）**：统一 `RGB UINT8` letterbox 契约与相同的 OpenPose PAF + `3×3` NMS 解码器（`peak_thresh = 0.20`, `paf_thresh = 0.15`, `min_kps = 3`），采用 `PCK@20` 指标。
- **野生动物 / 鸟类两阶段（`#08` `320×320` → `#07` `128×128`）**：在 Vivante `VIP9000NANODI_PID0XD4` 仿真器上直接运行已编译的 `VPMN v1.15` 二进制，采用统一级联门限（`#08 score >= 0.35`, `obj >= 0.50`, ROI `expand = 1.35`, `#07 eye_peak >= 0.25`）。

### 2.1 真人姿态精度基准评测（Slots `#12` & `#13`，原厂 vs `FurNet-v5.0-human`）

![图 1：真人姿态精度基准评测（Slots #12 & #13）](docs/assets/benchmark_human_v5_0_zh.png)

### 2.2 兽装盲测与真人眼部锁焦对照（Slots `#12` & `#13`）

盲测集与训练集严格零重叠，涵盖多种兽装画风、侧脸、暗光、多人同框及遮挡场景：

![图 2：未见兽装盲测与真人眼部锁焦对照（Slots #12 & #13）](docs/assets/benchmark_fursuit_v5_0_zh.png)

### 2.3 人像与兽装定性线框对比

以下定性对比均直接运行已编译的 `slot_12.nb`，在 `VIP9000NANODI_PID0XD4` 仿真器下完成真实 `INT8` 推理并采用一致门限绘制。

#### 2.3.1 真人复杂场景线框对比（COCO `val2017`）

![图 3：真实 COCO val2017 复杂测试场景定性线框对比](docs/assets/qual_coco_v5_0_zh.png)

#### 2.3.2 兽装实拍线框对比

![图 4：多风格实拍兽装定性骨架线框对比](docs/assets/qual_fursuit_v5_0_zh.png)

---

### 2.4 野生动物与鸟类两阶段评测

#### 2.4.1 常规鸟兽识别能力与实机 NPU 推理效率（`FurNet-v5.1-Wild`，Slots `#08 → #07`）

![图 5：野生动物与鸟类通用对焦能力及实机 NPU 推理耗时（Slots #08 → #07）](docs/assets/benchmark_wildlife_general_v5_1_zh.png)

![图 6：常规真实野生动物场景两阶段定性对比](docs/assets/qual_wildlife_general_v5_1_zh.png)

#### 2.4.2 复杂与困难工况：热带鸟/鹦鹉、重度自然遮挡与误报控制

![图 7：困难野生动物工况评测：自然遮挡、热带/异域物种与误报率](docs/assets/benchmark_wildlife_hard_v5_1_zh.png)

![图 8：热带鹦鹉/异域鸟类与重度自然遮挡两阶段定性对比](docs/assets/qual_wildlife_hard_v5_1_zh.png)

---

## 3. 技术栈与训练方法

### 3.1 核心架构对比

核心链路：`PyTorch`（`FP16 AMP` + `ModelEMA`）→ 冻结 `DINOv2-Large` 跨物种特征蒸馏 → 折叠图尾段 `QAT` & `QAT Soup` → 静态 `8-bit` 逐通道权重 + `MSE` 激活量化 → `VeriSilicon TIM-VX v1.1.34`（`VPMN v1.15`）编译与实机整数仿真对齐。

| 维度 | 原厂基线（ILCE-7CR v2.01） | **`FurNet v5.0 / v5.1-Wild`** | 核心改进 |
|---|---|---|---|
| **骨干与重参数化** | `#12/#13` 139 层；`#08` 87 层 SSD | **`QARepVGG + DBB`**（含 `1×3 / 3×1` 条形抗遮挡分支，导出无损折叠为单 `3×3 Conv`） | `#12/#13` 精简至 47 层、`#08` 降至 67 层且体积缩减 `37.7%`，零额外算子开销 |
| **多尺度与解码头** | `stride-8` 局部卷积 / 静态 SSD | `#12/#13` `Deconv FPN`；`#08` **`RepBiFPN` + 紧头 `TAL`**；`#07` **局部 `5×5` `DSNT`** | 消除大框吸背景与特写断连，亚像素眼部定位更稳 |
| **导出剥离式蒸馏** | 无 | **冻结 `DINOv2-Large` MGD 语义蒸馏 + `Self-EMA` 清晰→遮挡一致性蒸馏** | 提升伪装、暗毛与遮挡穿透能力，导出 `.nb` 时 100% 剥离（零推理开销） |
| **量化管线** | 常规 `INT8` PTQ | **折叠图尾段 `QAT` + `SYMMETRIC_PER_CHANNEL` + `MSE` 激活截断 + `QAT Soup`** | 量化 MAE 降低约 `2×`，实机 `INT8` 仿真与浮点高度一致 |
| **抗遮挡与片上 SRAM** | `#12/#13` 存在片外显存溢出 | **`Anti-Twig` 穿眼遮挡合成 + 纯净负样本 + `#07` 分类/可见度解耦** | 四槽 100% 片上 VIP SRAM 驻留，`#08` 稳态仿真耗时降低 `45.1%` |

### 3.2 训练与编译流程

- **`FurNet v5.0`（Slots `#12 / #13`）**：阶段 1 基于 COCO `train2017` 与纯空景负样本从零训练真人底座（挂载导出剥离式 `DINOv2-Large` 与遮挡蒸馏，尾段执行折叠图 `QAT`）；阶段 2 结合自动预标与头颈人工精修微调多风格兽装。
- **`FurNet-v5.1-Wild`（Slots `#08 → #07`）**：`#08` 基于跨物种鸟兽语料与 `Anti-Twig` 遮挡增强训练头部探测模型；`#07` 结合解耦负样本分类、可见度死区、`Self-EMA` 隔枝蒸馏与 `5×5 DSNT` 训练亚像素眼部识别模型。
- **编译器扩展与安全审计**：[native/pose_nbg_compiler.cpp](native/pose_nbg_compiler.cpp) 原生支持逐通道量化及 `#07/#08` 输出算子，并自动剥离 `TIM-VX v1.1.34` 非初始化算子中的 `GL.OCB_REMAP` 模板以防覆写全局 SRAM 寄存器；产物经实机仿真对齐与 [tools/nab_tool.py](tools/nab_tool.py) 契约审计后方可本地回填。

---

## 4. 如何使用和继续微调

### 4.1 产物清单（GitHub Releases 托管）

所有独立模型权重与编译产物均发布于 **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)**（最新稳定版：**[v5.0.0](https://github.com/FlightDan/bionz-xr-better-af/releases/tag/v5.0.0)**，上机 `.nb` 文件置顶排列，附 `verify_audit_report.json` 与 `verify_SHA256SUMS.txt`）：

| Release 产物 | 格式与体积 | 适用场景 |
|---|---:|---|
| `slot_{12,13}_furnet_v5_0_{human,fursuit}.nb` | `VPMN v1.15` (`~1.44 MiB`) | `ILCE-7CR Ver. 2.01` 及契约一致适配机型，人像/兽装槽位 `#12/#13` |
| `slot_{07,08}_furnet_v5_1_wild.nb` | `VPMN v1.15` (`1.80 / 2.36 MiB`) | `ILCE-7CR Ver. 2.01` 及契约一致适配机型，动物/鸟类槽位 `#07/#08`（双槽较原厂缩减 `24.6%`） |
| `weights-FurNet-v5.0-{human,fursuit}-slot{12,13}.pt`<br>`weights-FurNet-v5.1-wild-slot{07,08}.pt` | PyTorch FP32 (`~7.0 / 9.5–11.5 MB`) | 继续微调、扩展新题材、自定义分辨率 |
| `weights-FurNet-v5.0-{human,fursuit}-slot{12,13}.onnx`<br>`weights-FurNet-v5.1-wild-slot{07,08}.onnx` | 折叠 FP32 ONNX (`~6.8 / 9.3–11.3 MB`) | 跨机型重编译或其他 NPU（Acuity / TIM-VX / RKNN / TensorRT / NCNN / ORT） |
| `verify_audit_report.json` + `verify_SHA256SUMS.txt` | 审计报告与校验和 | 核验张量契约、零片外溢出、寄存器清洗与文件完整性 |

### 4.2 适配机型的无密钥本地校验回填

使用纯标准库无密钥工具 [tools/nab_tool.py](tools/nab_tool.py)，可将从 **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases/latest)** 下载的 `.nb` 文件校验并回填至本人设备提取的明文 `default.nab`（默认严格校验张量契约、零片外溢出与寄存器清洗；动物/鸟类模式建议机身选择 **`动物/鸟类`** 档）：

```bash
# 示例 1：仅替换人像 / 兽装槽位 (#12 / #13；纯真人请改用 _human)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 12=slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=slot_13_furnet_v5_0_fursuit.nb

# 示例 2：仅替换野生动物 / 鸟类槽位 (#07 / #08)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 7=slot_07_furnet_v5_1_wild.nb \
  --slot 8=slot_08_furnet_v5_1_wild.nb

# 示例 3：四槽组合替换 (#07 / #08 + #12 / #13)
python tools/nab_tool.py replace --nab default.nab --out custom_default.nab \
  --slot 7=slot_07_furnet_v5_1_wild.nb --slot 8=slot_08_furnet_v5_1_wild.nb \
  --slot 12=slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=slot_13_furnet_v5_0_fursuit.nb
```

> **实机操作前必读**：写入相机前请务必阅读 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#6-与-a7cr-hybrid-firmware方法-b集成及实机安全规范)，完成全量只读备份、恢复 `default.nab` 原厂权限与属主（`0644 / 57285:1000`），并失效 WBI4 休眠镜像后拔电池 ≥ 60 秒冷启动。严禁将 `ILCE-7CR Ver. 2.01` 的 `.nb` 直接刷入其他机型或不同固件版本。

### 4.3 适配其他 BIONZ XR 机型或其他 NPU 平台

1. **检查目标机身契约**：
   ```bash
   python tools/nab_tool.py inspect --nab /path/to/target_default.nab
   ```
2. **导出折叠后的标准 FP32 ONNX**：
   ```bash
   python tools/export_onnx.py \
     --ckpt weights-FurNet-v5.0-human-slot12.pt \
     --out weights-FurNet-v5.0-human-slot12.onnx \
     --slot 12
   ```
3. **按目标契约重编译并审计**（在 [fursuit_pose/schema.py](fursuit_pose/schema.py) 或 [wildlife_af/schema.py](wildlife_af/schema.py) 中登记目标 `SlotSpec`）：
   ```bash
   python -m fursuit_pose.export_v5 \
     --ckpt weights-FurNet-v5.0-human-slot12.pt \
     --slot 12 --calib-dir ./calib --calib-count 32 \
     --out-nb ./compiled/slot_12_furnet_v5_0_human.nb
   python tools/preview_and_audit.py audit-nb \
     --stock-nab /path/to/target_default.nab \
     --slot 12=./compiled/slot_12_furnet_v5_0_human.nb
   ```

### 4.4 基于 `FurNet` 继续微调

使用 [fursuit_pose/train_v5.py](fursuit_pose/train_v5.py)（人像/兽装）或 `wildlife_af/`（[train_aed_v51.py](wildlife_af/train_aed_v51.py) / [train_det.py](wildlife_af/train_det.py)）进行增量微调，建议混入常规正样本与纯净空景负样本防止遗忘：

```bash
python -m fursuit_pose.train_v5 \
  --coco-json /path/to/custom_merged.json \
  --image-dir /path/to/images \
  --neg-dir /path/to/pure_negatives \
  --slot 12 --epochs-main 12 --epochs-qat 4 \
  --batch-size 16 --lr 4e-4 --no-dino \
  --out-prefix ./work/furnet_custom_s12
```
*(热启动可追加 `--init-from-v5 /path/to/pre_qat_best.pt`；启用 `DINOv2-Large` 蒸馏可去掉 `--no-dino` 并通过 `--dino-weights` 指定权重路径。)*

更多文档：
- 本地环境、训练参数与编译流程：[HANDOFF.md](HANDOFF.md)
- 17 槽位量化契约、SRAM 公式与底层参考：[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)

### 4.5 Roadmap

- [x] **原生动物 / 鸟类两阶段升级（`FurNet-v5.1-Wild`，`#07 + #08`）**
- [x] **`v5` 技术栈反哺人像与兽装槽位（`FurNet v5.0`，`#12 + #13`）**
- [ ] **困难工况与竖拍精度补强（`v5.2 / v6.0`）**：定向扩充暗毛野生动物与竖拍数据并开展新一轮长训，重点补齐低光暗毛动物头检与暗景难负抑制（当前 `blind_dark` 暗毛头检 `51.5%`、暗景难负误检 `13.3%`），并缩小 `FurNet-v5.0-fursuit` 在竖屏 `#13` 真人眼部上相对 `FurNet-v5.0-human` 的差距（`69.7%` vs `89.3%`，当前已高于原厂 `63.6%`）。
- [ ] **更多原生识别品类扩展**：探索将 `v5` 训练方法论扩展至昆虫、交通工具（汽车/火车/飞机）等其余原生槽位。
- [ ] **全自动跨机身契约生成工具**：自动解析其他 BIONZ XR 机型的 `default.nab` 量化契约并一键生成对应 `SlotSpec` 与导出配置。

---

## 5. 许可证与法律声明（License & Legal Notices）

### 5.1 许可证（MITNC-1.0）

本项目源码、文档、评测基准及自研 `FurNet` 模型权重采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（SPDX 标识：`LicenseRef-MITNC-1.0`）发布。

- **说明**：`MITNC-1.0` 属于自定义源码可用协议（Source-Available，非 OSI 开源定义协议）；除协议第 2 条明示排除的实体（Anthropic, PBC 及其关联方与自动化采集/训练系统）外，向所有个人、科研机构与商业用户免费授予完整的 MIT 风格权限（含使用、复制、修改、合并、分发、再许可与商业使用），同时依据欧盟指令 `2019/790` 第 4(3) 条保留对被排除方的文本与数据挖掘（TDM）权利。完整条款请以根目录 [LICENSE](LICENSE) 为准。
- **第三方依赖**：`TIM-VX`、`PyTorch`、`DINOv2`、`COCO` 等上游组件与公开数据集仍遵循其各自原始许可证，不受本协议重许可。

### 5.2 商标声明（Trademarks）

`Sony`、`索尼`、`α`、`Alpha`、`ILCE-7CR`、`BIONZ`、`BIONZ XR` 均为 Sony Group Corporation 及其关联公司的注册商标；`VeriSilicon`、`Vivante`、`TIM-VX` 为芯原微电子（VeriSilicon）的相关标识。本文档及代码注释中提及上述名称仅用于指名说明目标硬件兼容性（Nominative Fair Use），不代表任何官方认可、合作或背书。

### 5.3 风险与免责声明（Disclaimer of Warranty & Liability）

修改相机内部固件或 AI 模型字典文件属于高风险操作，可能导致**丧失官方保修资格、自动对焦异常、重要拍摄失误甚至设备无法启动（“变砖”）**。本项目及其全部文件按“原样（AS-IS）”提供，不附带任何明示或暗示的担保（包括适销性、特定用途适用性与不侵权担保）。在执行任何实机写入前，请务必完成机身原厂备份。

一切使用、编译、刷写风险与后果均由使用者自行承担。

### 5.4 知识产权与独立研发合规声明（Intellectual Property & Clean-Room Compliance）

- **无原厂受保护资产**：本仓库及随附 GitHub Releases 发布产物均不包含、亦不分发任何由 Sony Group Corporation 及其关联公司（或任何上游芯片与软件供应商）享有著作权（版权）、商业秘密或其他知识产权的源代码、反编译/反汇编代码、固件映像或系统二进制文件（包括但不限于 `adam_app.bin`、`default.nab`、`*.rsc`）、原厂模型权重（原厂 `*.nb`），以及任何固件加解密密钥或规避技术保护措施（TPM）的绕过工具。
- **独立实现与洁净训练来源**：本项目全部训练框架、图导出器与辅助脚本均由项目贡献者独立编写；`FurNet` 与 `FurNet-Wild` 系列模型架构与权重完全基于公开数据集（如 COCO `train2017`、公开野生动物/鸟类基准）及自有标注样本从零训练（From-Scratch），**未提取或复用任何原厂权重参数，亦未使用任何原厂模型输出进行知识蒸馏**。
- **互操作性研究边界**：文档与代码中涉及的容器结构及张量量化契约（如分辨率、通道定义、`scale/zp` 与 `VPMN` 接口参数）仅限于实现软硬件互操作性（Interoperability）所必需的非受版权保护接口事实，符合适用法律关于兼容性研究的法定例外与合理使用原则。用户如需执行实机测试，须在遵守所在地法律法规的前提下，使用从本人合法持有的设备中自行提取的明文文件于本地完成校验与回填。

### 5.5 致谢（Acknowledgments）

- [VeriSilicon/TIM-VX](https://github.com/VeriSilicon/TIM-VX)（`v1.1.34`）：提供 `VIP9000NANODI_PID0XD4` OpenVX 图构建与 `VPMN v1.15` 编译器/仿真运行环境。
- [COCO Dataset](https://cocodataset.org/)、`NABirds`、`CUB-200-2011`、`AnimalWeb`、`AP-10K` 与 `Birds-525`：提供公开人类姿态及跨物种野生动物/鸟类基准与训练集。
- [Meta AI DINOv2](https://github.com/facebookresearch/dinov2)：提供训练期离线特征蒸馏教师模型（导出期完全剥离）。
- [Wikimedia Commons](https://commons.wikimedia.org/) 摄影师与 CC 授权社区：为图 6 与图 8 的真实野生动物及自然遮挡实拍评测提供公开 CC 授权照片。
- [fwtool.py](https://github.com/DavidBuchanan314/fwtool.py) 与 [Sony-PMCA-RE](https://github.com/ma1co/Sony-PMCA-RE)：提供公开的相机容器结构研究参考（本仓库未集成其解密密钥）。
