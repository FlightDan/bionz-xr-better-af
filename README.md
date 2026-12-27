<div align="center">

# Better AI AF for BIONZ XR (Unofficial)

**面向搭载 BIONZ XR 微单平台的 `FurNet` 姿态对焦模型与 NPU 编译工具链**

<p>
  <a href="#1-简述"><img src="https://img.shields.io/badge/Model-FurNet%20v4.1-3D6599?style=flat-square" alt="Model: FurNet v4.1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-B54D4D?style=flat-square" alt="License: MITNC-1.0" /></a>
</p>

**[English](README_EN.md)** · **[对比跑分](#2-对比跑分)** · **[定性对比](#23-定性对比样例)** · **[使用 FurNet 产物适配更多机型](#4-如何使用-furnet-产物适配更多机型或继续微调)** · **[Roadmap](#44-roadmap)**

</div>

> **项目目的与已测试平台**：本框架旨在较早期的嵌入式 NPU 平台上实验现代训练与推理方法（结构重参数化、多尺度特征金字塔、导出剥离式辅助监督等）能否带来实质性的精度与硬件效率改进。当前已在 **Sony α7CR Ver. 2.01** 上完成测试验证。
>
> **独立性声明**：本项目为独立开发的非官方（Unofficial）研究项目，与 Sony Group Corporation 无任何隶属、赞助或授权关系。本仓库及随附发布产物**不包含任何由 Sony Group Corporation 及其关联公司享有著作权（版权）或其他知识产权的源代码、固件二进制文件、原厂模型权重或解密密钥**。

---

## 1. 简述

α7CR 原厂搭载的视觉识别模型基于早期 TensorFlow 1.x 的 OpenPose 架构（`139` 层），整体设计如今已较为陈旧。本项目引入现代深度学习技术栈，提供一套从零独立训练、符合原厂接口的 **`FurNet` 模型家族**与完整本地编译工具链（输出标准 `VPMN v1.15`），核心特性如下：

- **更强的识别与推理表现**：以现代紧凑架构取代陈旧的 `139` 层 OpenPose，在更低硬件资源占用下获得更高的关键点精度与追焦稳定性；两版模型在 `#12` / `#13` 上均达成 `100%` 片上高速 SRAM 驻留（`pool_size = 0x0`），网络层数降至 `47` 层（`-66.2%`），模型体积缩减 `13%–15%`。
- **零侵入与可持续演进的技术栈**：以现代主流训练框架与端到端本地编译链替代过时的 TF 1.x 工作流，严格兼容原厂接口，不修改 `adam_app.bin` 与任何 `*.rsc` 元数据文件，直接复用 `ILCE-7CR` Ver. 2.01 原生内置的跟踪状态机及 `KP 14/15` 颈部遮挡眼部救回逻辑（通过准确预测 `ch17 = neck` 无缝协同）。
- **可定制的 `FurNet` 模型家族**：打破原厂模型“黑盒固化”的限制，支持针对遮挡、兽装等原厂弱项场景定向训练与持续优化，当前提供两套独立权重：
  - **`FurNet-v4.1-human`**：仅使用 COCO `train2017` 与纯空景负样本从零训练，全面提升真人头颈眼耳及躯干关键点召回率。
  - **`FurNet-v4.1-fursuit`（兽装微调）**：在保持真人识别全面优于原厂的前提下，原生支持美系 Toony、日系 Kemono、写实 Realistic 与侧脸特写兽装的眼窗、鼻尖、耳根与脖圈追焦。

---

## 2. 对比跑分

两个模型（`FurNet-v4.1-human` 与 `FurNet-v4.1-fursuit`）均在多个测试集中表现出超越原厂基线的成绩。

**评测协议**：全部模型均在统一 `416×288` `RGB` `UINT8`（`scale = 1/255, zp = 0`）letterbox 预处理口径下执行，采用相同的 OpenPose PAF + `3×3` NMS 解码器（`peak_thresh = 0.20`, `paf_thresh = 0.15`, `min_kps = 3`），关键点定位准确度采用 `PCK@20`（检测误差 `<= 20 px` 占真值关键点比例）。

### 2.1 真人姿态基准评测（COCO `val2017`，`N = 120` 与 `N = 400`）

![Figure 1: Human Pose Evaluation on COCO val2017](docs/assets/benchmark_human_2_1.png)

> **图 1（Figure 1）**：COCO `val2017` 真人姿态基准评测。（a）`N = 120` 下原厂基线与 `v4.1-human`、`v4.1-fursuit` 的实例召回率及各部位 `PCK@20` 对比（头部整体由原厂 `61.1%` 提升至 `70.6% / 69.5%`，实例召回 `85.8% → 98.3% / 95.0%`）；（b）扩展至 `N = 400` 验证集的三模型全量对比（头部整体由原厂 `62.8%` 提升至 `70.4% / 68.8%`，实例召回 `84.5% → 97.8% / 96.0%`，躯干由 `34.7%` 提升至 `46.7% / 45.4%`）。

### 2.2 兽装盲测集评测（Held-out `val_fursuit_neon_gt`，`N = 32`）

该测试集与训练集在文件名与原始拍摄源路径上严格隔离（零重叠），涵盖多种兽装画风、侧脸、暗光与多人同框：

![Figure 2: Unseen Fursuit Held-Out Evaluation](docs/assets/benchmark_fursuit_2_2.png)

> **图 2（Figure 2）**：未见兽装盲测集（`N = 32`）实例召回率与各部位 `PCK@20` 对比。`v4.1-fursuit` 将头部整体由原厂 `22.0%` 提升至 `95.6%`，眼窗由 `29.1%` 提升至 `96.2%`，颈部由 `53.1%` 提升至 `90.3%`（直接协同机身 `KP 14/15` 遮挡眼部救回逻辑）。

### 2.3 定性对比样例

#### 2.3.1 真人复杂场景线框对比（COCO `val2017` 难例）

从公开 COCO `val2017` 验证集中抽取原厂 `slot_12.nb` 漏检或骨架断裂的典型复杂场景（极限动态姿态、强逆光背影、前景密集铁丝网遮挡、暗光多人同框），在统一 `416×288` 输入与相同 PAF 解码阈值下并排对比原厂基线与本项目两版模型：

![Figure 3: Qualitative Wireframe Comparison on Challenging COCO val2017 Scenes](docs/assets/qual_coco_2_3_1.png)

> **图 3（Figure 3）**：COCO `val2017` 难例骨架线框定性对比。（a）极限横向冲浪姿态中原厂完全漏检，`v4.1` 稳定锁定完整躯干与四肢；（b）强逆光背影中原厂丢失颈部（`ch17`）与躯干手臂，`v4.1` 完整重建上半身与颈部关键点；（c）隔铁丝网棒球场景中原厂漏检外野手且击球手骨架断裂，`v4.1` 完整检出全部 4 名球员；（d）暗光室内多人场景中原厂丢失站立人物头部与坐姿下肢，`v4.1` 完整锁定全部 3 人头部与肢体，且 `v4.1-fursuit` 在真人场景上无明显退化。

#### 2.3.2 兽装实拍线框对比（多风格实拍场景）

运行已编译的 `VPMN v1.15` `slot_12.nb` 二进制模型在 Vivante `VIP9000NANODI_PID0XD4` 仿真器下生成 `INT8` 推理结果，在统一 `416×288` 输入与相同 PAF 解码阈值（`peak_thresh = 0.20`, `paf_thresh = 0.15`）下并排对比：

![Figure 4: Qualitative Wireframe Comparison on Diverse Real-World Fursuit Photography](docs/assets/qual_fursuit_2_3_2.png)

> **图 4（Figure 4）**：多样化兽装实拍骨架线框定性对比。（a）暗毛室内斜构图中原厂完全漏检，`v4.1-human` 头部关键点偏散，`v4.1-fursuit` 准确锁定鼻尖、双眼窗、双耳根、颈部（`ch17`）及交叉双臂；（b）湖边白毛全身场景中原厂丢失双眼与耳根，`v4.1-fursuit` 在大立耳与围巾遮挡颈部下仍完整检出头部 5 点、颈部及全身骨架；（c）极暗强逆光写实狼剪影中原厂完全漏检、`v4.1-human` 仅检出局部躯干，`v4.1-fursuit` 在几乎全黑的面部阴影中仍稳定锁定头部关键点、颈部与上半身轮廓；（d）海边三兽紧密合影中原厂与 `v4.1-human` 均丢失全部 3 颗兽头，`v4.1-fursuit` 完整分离并锁定全部 3 只兽装的头部、颈部与躯干骨架。

---

## 3. 技术栈与训练方法

### 3.1 技术栈与相对原厂的改进

核心链路：`PyTorch`（`FP16 AMP` + `ModelEMA` + `Warmup-Cosine`）→ 离线 `YOLO26x-Pose` 躯干辅助预标 → 静态 `8-bit AFFINE_ASYMM PTQ` + 自研 `TVX1` 中间图 → `VeriSilicon TIM-VX v1.1.34`（`VPMN v1.15`）硬件编译与 `nbg_runner` 整数仿真对齐。

| 维度 | 原厂基线（TF 1.x OpenPose） | 本项目（`FurNet v4.1` 技术栈） | 训练与实机使用上的实际改进 |
|---|---|---|---|
| **骨干与算子折叠** | 串行 `139` 层 / `271` 算子 | 训练期 `RepBlock`（`3×3 + 1×1 + Identity BN` 三分支）+ 首层 RGB 归一化折叠，导出期代数无损合并为单层 `3×3 Conv + ReLU`（`max_diff = 2.38e-6`） | 模型精简至 **`47` 层 / `120` 算子（`-66.2%`）**，增强小模型表征力且零额外推理算子 |
| **空间感受野** | 纯 `stride-8` 局部卷积堆叠 | 硬件原生支持的 `VSI_NN_OP_DECONVOLUTION` 双级特征金字塔（`stride-32 → 16 → 8` 全图 FPN，仿真对齐 `100% <= 2 LSB`） | 解决近景大头特写、大角度侧脸与长吻形态的局部断连问题 |
| **量化抗噪监督** | 常规 `MSE` 回归（`8-bit` 量化易掉点） | 训练期挂载**前景对齐 Focal 辅助头（`fg_aux`）** + **纯空景 Top-K 死区尖峰抑制（`neg_peak`）**，导出 `.nb` 时完全剥离 | 显著提升 `INT8` 热力图信噪比并压制空景伪峰，实机推理**零延迟、零显存开销** |
| **片上显存驻留** | `pool_size = 0x3df40`（`247.8 KB` 溢出至片外缓冲池） | 严控峰值中间张量低于 `2 MiB VIP SRAM` 上限 | 达成 **`pool_size = 0x0`（100% 片上高速 SRAM 驻留）**，`.nb` 体积缩小 `13%–15%` |
| **主体泛化与机身协同** | 仅针对常规真人姿态 | 真人 + 兽装双版本独立权重，强化 `ch17 = neck` 关键点监督 | 不改动 `adam_app.bin`，真人召回提升至 **`98.3%`**，兽装头部提升至 **`95.6%`**，并直接激活机身原生的颈部遮挡眼部救回逻辑 |

### 3.2 两阶段训练与编译流程

- **阶段 1（真人底座 `FurNet-v4.1-human`）**：使用全量 COCO `train2017`（过滤 `iscrowd` 并屏蔽人群框非前景区域）与经核验的无人背景负样本从零训练，**未使用任何原厂模型输出进行蒸馏**。
- **阶段 2（兽装联合微调 `FurNet-v4.1-fursuit`）**：离线调用 `YOLO26x-Pose` 预标兽装躯干，人工精修核心 6 个头部/颈部关键点（`nose`、解剖学 `l_eye / r_eye`、耳根 `l_ear / r_ear`、`neck` `ch17`），对写实暗毛、侧脸与特写难例加权过采样，并与真人样本及空景负样本混合微调。
- **静态量化与硬件编译**：选取 32 张多风格代表性校准图执行 `8-bit` 静态 PTQ 与 `TVX1` 导出，调用 `TIM-VX v1.1.34` 编译为兼容 `hw_target = 0xd4`、`core_count = 1` 的标准 `VPMN v1.15` 模型（`slot_12.nb` / `slot_13.nb`）。
- **审计与无密钥回填**：通过 `tools/preview_and_audit.py audit-nb` 完成全字段量化契约与 `nbg_runner` 仿真数值核验，再使用纯标准库且不含解密密钥的 `tools/nab_tool.py replace` 回填至用户自行提取的明文 `default.nab`。

---

## 4. 如何使用 FurNet 产物适配更多机型或继续微调

### 4.1 产物清单（GitHub Releases 托管）

为保持 Git 主仓库轻量，所有二进制模型权重与编译产物统一发布在 **GitHub Releases**（附完整 `SHA256SUMS.txt` 与 `LICENSE`）：

本仓库及 Release 发布产物均不包含任何 Sony 专有或受其版权保护的代码、固件二进制文件及原厂模型权重。

| Release 产物 | 格式与单文件体积 | 适用场景 |
|---|---:|---|
| `FurNet-v4.1-{human,fursuit}-s{12,13}.pt` | PyTorch FP32 (`~7.9 MB`) | 继续微调、扩展新识别题材、导出自定义分辨率 |
| `FurNet-v4.1-{human,fursuit}-{416x288,288x416}.onnx` | 算子折叠后 FP32 ONNX (`~4.2 MB`) | 跨机型重编译（TIM-VX / Vivante Acuity）或其他 NPU（RKNN / TensorRT / NCNN / ORT） |
| `FurNet-v4.1-{human,fursuit}-ilce7cr-v201-slot{12,13}.nb` | `VPMN v1.15` (`~1.1 MB`) | 仅限 `ILCE-7CR` Ver. 2.01（`hw_target = 0xd4`）契约匹配时校验回填 |
| `FurNet-v4.1-{human,fursuit}-audit_report.json` + `SHA256SUMS.txt` | 审计报告与校验和 | 验证张量维度、量化 `scale/zp`、`pool_size = 0x0` 及文件完整性 |

### 4.2 适配其他 BIONZ XR 机型或其他 NPU 平台

不同 BIONZ XR 机型或固件版本可能具有不同的输入分辨率、`scale/zp`、Vivante `hw_target` PID 或 `VPMN` 版本，**严禁直接混刷 `ILCE-7CR` 的 `.nb`**。推荐按以下流程迁移：

1. **检查目标机身契约**：先用纯标准库工具检查你从目标机型自行提取的明文 `default.nab`，记录对应姿态槽位的输入尺寸、`scale/zp`、`hw_target` 与 `VIP SRAM` 上限：
   ```bash
   python tools/nab_tool.py inspect --nab /path/to/target_default.nab
   ```
2. **导出折叠后的标准 FP32 ONNX**（`RepBlock` 与 `BN` 全部无损融合并剥离 `fg_aux`，可直接导入 Vivante Acuity / RKNN / TensorRT / NCNN / ONNX Runtime，支持通过 `--width` / `--height` 指定任意 32 倍数分辨率）：
   ```bash
   python tools/export_onnx.py \
     --ckpt FurNet-v4.1-human-s12.pt \
     --out FurNet-v4.1-human-416x288.onnx \
     --slot 12
   ```
3. **按目标契约重编译 NBG 并审计**：在 [fursuit_pose/schema.py](fursuit_pose/schema.py) 中补充目标机型的 `SlotSpec`（精确 `scale/zp` 与分辨率），使用 32 张代表性校准图重新执行静态 PTQ 导出与硬件审计：
   ```bash
   python -m fursuit_pose.export_quant \
     --ckpt FurNet-v4.1-human-s12.pt --slots 12 --calib-dir ./calib --calib-count 32 --out-dir ./compiled
   python tools/preview_and_audit.py audit-nb \
     --stock-nab /path/to/target_default.nab --slot 12 --nb ./compiled/slot_12.nb
   ```

### 4.3 基于 `FurNet` 继续微调

如需针对特定主体（如自定义角色、宠物、运动姿态或新遮挡场景）做增量微调，建议以纯真人底座 `FurNet-v4.1-human-s12.pt` 为起点（通过 `--init-from` 自动继承完整 `v4` 网络配置），并混入一定比例的 COCO 真人样本与空景负样本防止遗忘：

```bash
python -m fursuit_pose.train \
  --init-from FurNet-v4.1-human-s12.pt \
  --coco-json /path/to/custom_merged.json \
  --image-dir /path/to/images \
  --slot 12 --epochs 25 --batch-size 16 --lr 3e-4 \
  --fg-aux-weight 0.25 --neg-peak-weight 0.20 --augment --ema --amp \
  --out ./work/furnet_custom_s12.pt
```

更多实操与底层参考文档：
- 完整本地环境搭建、训练参数与编译步骤：[HANDOFF.md](HANDOFF.md)
- 17 槽位量化契约、片上 SRAM 公式与底层逆向档案：[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)

### 4.4 Roadmap

- **更好的野生动物识别**：扩展面向野生动物（鸟类、犬科/猫科、昆虫等）的数据标注管线与非人类头眼关键点适配，提升复杂自然环境下的追焦召回率。
- **更低的纯空景与复杂背景底噪**：进一步优化困难负样本挖掘、前景-背景对比约束与低位宽量化抗噪机制，在保持高召回的前提下持续压低复杂纹理空景的伪峰误检。
- **更通用的跨机身契约工具**：探索自动解析不同 BIONZ XR 机型 `default.nab` 量化契约并一键生成导出配置，进一步降低多机型适配成本。

---

## 5. 许可证与法律声明（License & Legal Notices）

### 5.1 许可证（MITNC-1.0）

本项目源码、文档、评测基准及自研 `FurNet` 模型权重采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（SPDX 标识：`LicenseRef-MITNC-1.0`）发布。

- **说明**：`MITNC-1.0` 属于自定义源码可用协议（Source-Available，非 OSI 开源定义协议）；除协议第 2 条明示排除的实体（Anthropic, PBC 及其关联方与自动化采集/训练系统）外，向所有个人、科研机构与商业用户免费授予完整的 MIT 风格权限（含使用、复制、修改、合并、分发、再许可与商业使用），同时依据欧盟指令 `2019/790` 第 4(3) 条保留对被排除方的文本与数据挖掘（TDM）权利。完整条款请以根目录 [LICENSE](LICENSE) 为准。
- **第三方依赖**：`TIM-VX`、`PyTorch`、`COCO` 等上游组件与公开数据集仍遵循其各自原始许可证，不受本协议重许可。

### 5.2 商标声明（Trademarks）

`Sony`、`索尼`、`α`、`Alpha`、`ILCE-7CR`、`BIONZ`、`BIONZ XR` 均为 Sony Group Corporation 及其关联公司的注册商标；`VeriSilicon`、`Vivante`、`TIM-VX` 为芯原微电子（VeriSilicon）的相关标识。本文档及代码注释中提及上述名称仅用于指名说明目标硬件兼容性（Nominative Fair Use），不代表任何官方认可、合作或背书。

### 5.3 风险与免责声明（Disclaimer of Warranty & Liability）

修改相机内部固件或 AI 模型字典文件属于高风险操作，可能导致**丧失官方保修资格、自动对焦异常、重要拍摄失误甚至设备无法启动（“变砖”）**。本项目及其全部文件按“原样（AS-IS）”提供，不附带任何明示或暗示的担保（包括适销性、特定用途适用性与不侵权担保）。在执行任何实机写入前，请务必完成机身原厂备份。

一切使用、编译、刷写风险与后果均由使用者自行承担。

### 5.4 致谢（Acknowledgments）

- [VeriSilicon/TIM-VX](https://github.com/VeriSilicon/TIM-VX)（`v1.1.34`）：提供 `VIP9000NANODI_PID0XD4` OpenVX 图构建与 `VPMN v1.15` 编译器/仿真运行环境。
- [COCO Dataset](https://cocodataset.org/)：提供公开人类关键点基准与训练集。
- [fwtool.py](https://github.com/DavidBuchanan314/fwtool.py) 与 [Sony-PMCA-RE](https://github.com/ma1co/Sony-PMCA-RE)：提供公开的相机容器结构研究参考（本仓库未集成其解密密钥）。

### 5.5 知识产权与独立研发合规声明（Intellectual Property & Clean-Room Compliance）

- **无原厂受保护资产**：本仓库及随附 GitHub Releases 发布产物均不包含、亦不分发任何由 Sony Group Corporation 及其关联公司（或任何上游芯片与软件供应商）享有著作权（版权）、商业秘密或其他知识产权的源代码、反编译/反汇编代码、固件映像或系统二进制文件（包括但不限于 `adam_app.bin`、`default.nab`、`*.rsc`）、原厂模型权重（原厂 `*.nb`），以及任何固件加解密密钥或规避技术保护措施（TPM）的绕过工具。
- **独立实现与洁净训练来源**：本项目全部训练框架、图导出器与辅助脚本均由项目贡献者独立编写；`FurNet` 系列模型架构与权重完全基于公开数据集（如 COCO `train2017`）及自有标注样本从零训练（From-Scratch），**未提取或复用任何原厂权重参数，亦未使用任何原厂模型输出进行知识蒸馏**。
- **互操作性研究边界**：文档与代码中涉及的容器结构及张量量化契约（如分辨率、通道定义、`scale/zp` 与 `VPMN` 接口参数）仅限于实现软硬件互操作性（Interoperability）所必需的非受版权保护接口事实，符合适用法律关于兼容性研究的法定例外与合理使用原则。用户如需执行实机测试，须在遵守所在地法律法规的前提下，使用从本人合法持有的设备中自行提取的明文文件于本地完成校验与回填。
