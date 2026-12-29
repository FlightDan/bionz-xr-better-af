# Sony α7CR (Ver. 2.01) NPU AI 对焦技术档案（本地永久归档）

> 本文档完整沉淀了针对 **Sony α7CR（`ILCE-7CR` Ver. 2.01）** 方案 A（Fursuit + 真人联合姿态识别）的全部逆向事实、实测契约、算子边界、显存公式与固件集成规范。配合本仓库代码即可 **100% 脱离云端环境，在本地独立完成后续所有训练、量化、编译、审计与打包工作**。

---

## 1. 固件容器与 NPU 硬件架构

### 1.1 `BODYDATA.DAT` → `nflasha15` → `default.nab` 链路

- **适用固件**：官方 `ILCE-7CR` Ver. 2.01 `BODYDATA.DAT`（`1,140,252,120 B`，FDAT 机型标识 `0x20030013`）。
- **解包方式说明**：本仓库的 [nab_tool.py](../tools/nab_tool.py) **不包含任何固件解密密钥**，仅使用 Python 标准库读取**已解包/明文**的 `nflasha15` ext2 镜像、已解密的 `UDTRFIRM` 容器或明文 `default.nab`。如需从官方 `BODYDATA.DAT` 提取 `nflasha15`，请自行使用外部上游工具（如 `fwtool.py`）在仓库外目录完成解包。
- **目标分区与路径**：`nflasha15`（ext2 文件系统）中的 **`/data/ai_dict/default/default.nab`**，同目录还包含 10 个配套 JSON 元数据文件 `*.rsc`。
- **容器完整性特征**：`default.nab`（原厂 `39,121,168 B`，SHA-256 `d2c8ccb36347c6daa661a56935c36de810d9939d27370e913878e8e25bb81bbe`）为**明文、无压缩、无内部签名、无 CRC 校验**的扁平归档格式；所有模型槽位均按 **`64 B`（`0x40`）对齐**。

### 1.2 `default.nab` 二进制布局

| 偏移范围 | 大小 | 字段说明 |
|---|---:|---|
| `0x000..0x02F` | `0x30` | 主头（`<12I`）：`magic = 0x0000414E ("NA\0\0")`、`build_id`、`fmt_ver`、`n_models = 17`、`res_off = 0x30`、`res_sz = 0x80`、`dir_off = 0xB0`、`ent_sz = 0x20`、`pad_off`、`ent_sz2`、`data_off = 0x4F0`、`0` |
| `0x030..0x0AF` | `0x80` | 保留区（原样保留） |
| `0x0B0..0x4EF` | `0x440` | 目录表（每项 `0x20` B，`<8I>`：`(model_id, in_bytes, out_bytes, vpmn_size, hdr_size=0x20, z0, z1, z2)`） |
| `0x4F0..EOF` | 可变 | 连续存储 17 个 `[0x20 B pre-header] + [VPMN payload]`，每个 `pre-header` 必须与目录表对应项**逐字节一致** |

### 1.3 NPU 硬件平台与 `adam_app.bin`

- **SoC / NPU**：`CXD90065GG` 集成 VeriSilicon / Vivante **`VIP9000NANODI_PID0XD4`**（`TIM-VX v1.1.34` 仿真配置名 `VIP9000NANODI_PID0XD4`、`REL/6.4.8`）。
- **硬性运行时约束（由 `adam_app.bin` 校验）**：
  - `hw_target == 0x000000d4`
  - `core_count == 1`（不支持多核 VPMN）
  - `axi_sram_size <= 0x00100000`（`1 MiB`）
  - `vip_sram_size <= 0x00200000`（`2 MiB`）
  - VPMN 版本：`0x0001000D` (`1.13`)、`0x0001000E` (`1.14`) 或 `0x0001000F` (`1.15`)；本项目编译器输出 `VPMN v1.15`。
  - 每个输入 / 输出张量的 `dims_whcn`、`data_format`、`quan_format`、`scale`（容差 `1e-6`）与 `zero_point` 必须与原厂槽位完全一致。
- **为何 α7CR Ver. 2.01 无需修补 `adam_app.bin`**：离线反汇编原厂 `adam_app.bin` 确认 α7CR 2.01 **已原生内置**：
  - `KP 14/15` 颈部遮挡眼部救回逻辑（VA `0x0FE2AFA0`，访问偏移 `#0xa94`、`#0xa88`）
  - 仿射裁剪缩放修正（VA `0x0FE27660`）
  因此只要兽装标注包含准确的 `neck`（`ch17`）与头部 5 点，直接替换 `default.nab` 中的姿态槽位即可获得原生遮挡眼部接力能力，无需动 `adam_app.bin`。

---

## 2. 完整 17 槽位与 10 个 `.rsc` 绑定全表

### 2.1 10 个 `.rsc` JSON 映射（`/data/ai_dict/default/*.rsc`）

> **关键逆向结论**：全部 10 个 `.rsc` 文件均**不包含**任何模型字节大小、偏移或 SHA-256/CRC 字段；人类主体识别（`ai_model_category: 1`）**仅绑定 `#12` 与 `#13`**，没有任何 `.rsc` 引用 `#1`（保留备用）。

| 文件 | `ai_model_id_number` | `ai_model_category` | `ai_model_menu_category` | 绑定槽位（`slots`） |
|---|---:|---:|---:|---|
| `AAAAAAI.rsc` | 1 | 0 | 0 | `{}`（空） |
| `AAAAAAQ.rsc` | 2 | 0 | 0 | `slot1: 5, slot2: 6` |
| **`AAAAAAY.rsc`** | **3** | **1（人类主体识别）** | **1** | **`slot1: 12, slot2: 13`** |
| `AAAAABA.rsc` | 4 | 0 | 1 | `slot1: 14, slot2: 15` |
| `AAAAABI.rsc` | 5 | 3 | 1 | `slot1: 7, slot2: 8` |
| `AAAAABQ.rsc` | 6 | 4 | 1 | `slot1: 7, slot2: 8` |
| `AAAAABY.rsc` | 7 | 2 | 1 | `slot1: 7, slot2: 8` |
| `AAAAACA.rsc` | 8 | 6 | 1 | `slot1: 9` |
| `AAAAACI.rsc` | 9 | 7 | 1 | `slot2: 10, slot3: 16` |
| `AAAAACQ.rsc` | 10 | 5 | 1 | `slot1: 11, slot2: 17` |

*(注：若在机内切换动物/鸟类/昆虫/交通工具等主体识别，调用的是 `#7/#8/#9/#10/#11/#16/#17`，不会与 `#12/#13` 的方案 A 冲突。)*

### 2.2 原厂 `default.nab` 全部 17 个模型槽位

| 槽位 | 体积 (B) | VPMN | `pool_size` | `L / O` | 输入 WHCN (`inputs[0]`) | 输出数 | 原厂网络名 |
|---:|---:|:---:|---:|---:|---|---:|---|
| **`#01`** | `1,254,528` | `v1.13` | `0x58d80` | `152 / 421` | `[512, 336, 3, 1]` | 2 | `sony_net_opt_NHWC` *(未被 `.rsc` 引用)* |
| `#02` | `129,088` | `v1.13` | `0x0` | `15 / 28` | `[64, 128, 3, 1]` | 1 | `reid_NHWC` |
| `#03` | `401,152` | `v1.13` | `0x0` | `272 / 274` | `[64]` | 64 | `reidpost_NHWC` |
| `#04` | `2,272,128` | `v1.15` | `0x0` | `66 / 73` | `[224, 224, 3, 1]` | 1 | `tfl107_t58_e70_q58_d53_c0_NHWC` |
| `#05` | `2,546,112` | `v1.15` | `0x38900` | `78 / 138` | `[320, 180, 3, 1]` | 1 | `model_NCHW` |
| `#06` | `2,574,720` | `v1.13` | `0x55400` | `77 / 199` | `[320, 180, 3, 1]` | 1 | `model_NCHW` |
| `#07` | `1,808,960` | `v1.15` | `0x0` | `46 / 91` | `[128, 128, 3, 1]` | 4 | `aed_03_00_05_rc2_NHWC` *(含 `DeConvolutionLayer`)* |
| `#08` | `3,978,368` | `v1.15` | `0x0` | `87 / 162` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |
| `#09` | `4,103,936` | `v1.15` | `0x0` | `91 / 160` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |
| `#10` | `4,027,968` | `v1.15` | `0x0` | `97 / 184` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |
| `#11` | `4,009,280` | `v1.15` | `0x0` | `90 / 159` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |
| **`#12`** | `1,302,912` | `v1.15` | `0x3df40` | `139 / 271` | `[416, 288, 3, 1]` | 2 | `model.ckpt-1590000_416x288_NHWC` *(横拍主体)* |
| **`#13`** | `1,294,336` | `v1.15` | `0x3df40` | `139 / 260` | `[288, 416, 3, 1]` | 2 | `model.ckpt-1590000_416x288_r_NHWC` *(竖拍主体)* |
| `#14` | `131,840` | `v1.15` | `0x0` | `16 / 27` | `[32, 64, 3, 1]` | 1 | `tflite_djd5-U-resnet7-32_64-esch_lw_quan_max23_NHWC` |
| `#15` | `1,377,792` | `v1.15` | `0x0` | `71 / 89` | `[64, 64, 3, 1]` | 1 | `sfr_tf_resnet_454-80-160-320-512-nose_NHWC` |
| `#16` | `3,933,056` | `v1.15` | `0x0` | `91 / 160` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |
| `#17` | `3,973,184` | `v1.15` | `0x0` | `91 / 160` | `[320, 320, 3, 1]` | 21 | `dummy_network_name` |

### 2.3 目标姿态槽位（`#12`、`#13`、`#1`）精确 IEEE-754 float32 I/O 契约

全部输入均为 `UINT8` `AFFINE_ASYMM`、`RGB` 顺序、`scale = 0.003921568859368563`（`1/255`）、`zero_point = 0`（内存布局 WHCN 与连续 PyTorch/NumPy NCHW 字节完全一致）。三组分辨率均能被 `16` 整除（`#12: 26×18`、`#13: 18×26`、`#1: 32×21`），天然支持 `stride-16` FPN 分支：

| 槽位 | `in_name` / 尺寸 | `OUT[0]` PAF (`uid_135_out_0`, 40 ch) | `OUT[1]` Heatmap (`uid_152_out_0`, 19 ch) |
|---:|---|---|---|
| `#12` | `input[0]` `[416, 288, 3, 1]` | `[52, 36, 40, 1]`, `scale=0.00726852472871542`, `zp=127` | `[52, 36, 19, 1]`, `scale=0.004256757441908121`, `zp=8` |
| `#13` | `input[0]` `[288, 416, 3, 1]` | `[36, 52, 40, 1]`, `scale=0.00726852472871542`, `zp=127` | `[36, 52, 19, 1]`, `scale=0.004256757441908121`, `zp=8` |
| `#1` | `input[0]` `[512, 336, 3, 1]` | `[64, 42, 40, 1]`, `scale=0.007627484854310751`, `zp=127` | `[64, 42, 19, 1]`, `scale=0.0038414637092500925`, `zp=4` |

*(注：导出时所有值硬编码于 [schema.py](../fursuit_pose/schema.py)，请勿手动修改。)*

---

## 3. 实测锁定的 19 点 Heatmap 与 20 组 PAF 语义

### 3.1 `RGB` vs `BGR` 与 `ch18` 实测证据

使用 `TIM-VX v1.1.34` 运行原厂 `slot_12.nb` 探测合成正置/翻转人体图的结果：
- **`RGB` 输入**：面部关键点响应 `0.76–0.87`，左右肢体正确。
- **`BGR` 输入**：面部响应跌至 `0.004–0.034`（几乎完全消失），网络误判人物背身导致左右反转。
- **`ch18` 不是背景通道**：均值约 `0.0003`，峰值严格落在 `l_hip` 与 `r_hip` 中点（与 `hm[11]+hm[12]` 相关系数 `+0.526`，与 `1 - max(hm[:18])` 相关系数 `-0.012`）。

### 3.2 `OUT[1]` 19 通道 Heatmap（`COCO-17 + neck + mid_hip`）

| 通道 | 名称 | COCO-17 | 兽装标注规范 | 水平翻转配对 |
|---:|---|---|---|---|
| `0` | `nose` | `#0` | 鼻尖 / 吻部前端中心 | 不变 |
| `1` / `2` | `l_eye` / `r_eye` | `#1` / `#2` | **解剖学自身左/右**眼窗或追随眼中心（正对镜头时 `l_eye` 在画面右侧） | `1 <-> 2` |
| `3` / `4` | `l_ear` / `r_ear` | `#3` / `#4` | **耳根**位置（勿标长垂耳尖） | `3 <-> 4` |
| `5` / `6` | `l_shoulder` / `r_shoulder` | `#5` / `#6` | 左 / 右肩关节 | `5 <-> 6` |
| `7` / `8` | `l_elbow` / `r_elbow` | `#7` / `#8` | 左 / 右肘关节 | `7 <-> 8` |
| `9` / `10` | `l_wrist` / `r_wrist` | `#9` / `#10` | 左 / 右腕 / 兽爪关节 | `9 <-> 10` |
| `11` / `12` | `l_hip` / `r_hip` | `#11` / `#12` | 左 / 右髋关节 | `11 <-> 12` |
| `13` / `14` | `l_knee` / `r_knee` | `#13` / `#14` | 左 / 右膝关节 | `13 <-> 14` |
| `15` / `16` | `l_ankle` / `r_ankle` | `#15` / `#16` | 左 / 右踝关节 | `15 <-> 16` |
| `17` | `neck` | 派生（肩中点） | 头套与脖圈/身体交界（配合 α7CR 原生遮挡眼救回） | 不变 |
| `18` | `mid_hip` | 派生（髋中点） | 骨盆中心（标注省略时自动由 `11`/`12` 求中点） | 不变 |

### 3.3 `OUT[0]` 40 通道 PAF（20 组单位方向向量 `src -> dst`）

| 对索引 | 通道 | 边 (`src -> dst`) | 语义 | 翻转配对 |
|---:|---|---|---|---|
| `p0` | `0, 1` | `17 -> 0` | `neck -> nose` | 不变（`vx -> -vx`） |
| `p1` / `p2` | `2, 3` / `4, 5` | `0 -> 1` / `0 -> 2` | `nose -> l_eye` / `nose -> r_eye` | `p1 <-> p2` |
| `p3` / `p4` | `6, 7` / `8, 9` | `1 -> 3` / `2 -> 4` | `l_eye -> l_ear` / `r_eye -> r_ear` | `p3 <-> p4` |
| `p5` / `p6` | `10, 11` / `12, 13` | `5 -> 3` / `6 -> 4` | `l_shoulder -> l_ear` / `r_shoulder -> r_ear` | `p5 <-> p6` |
| `p7` / `p8` | `14, 15` / `16, 17` | `17 -> 5` / `17 -> 6` | `neck -> l_shoulder` / `neck -> r_shoulder` | `p7 <-> p8` |
| `p9` / `p10` | `18, 19` / `20, 21` | `5 -> 7` / `6 -> 8` | `l_shoulder -> l_elbow` / `r_shoulder -> r_elbow` | `p9 <-> p10` |
| `p11` / `p12` | `22, 23` / `24, 25` | `7 -> 9` / `8 -> 10` | `l_elbow -> l_wrist` / `r_elbow -> r_wrist` | `p11 <-> p12` |
| `p13` / `p14` | `26, 27` / `28, 29` | `5 -> 11` / `6 -> 12` | `l_shoulder -> l_hip` / `r_shoulder -> r_hip` | `p13 <-> p14` |
| `p15` / `p16` | `30, 31` / `32, 33` | `11 -> 13` / `12 -> 14` | `l_hip -> l_knee` / `r_hip -> r_knee` | `p15 <-> p16` |
| `p17` / `p18` | `34, 35` / `36, 37` | `13 -> 15` / `14 -> 16` | `l_knee -> l_ankle` / `r_knee -> r_ankle` | `p17 <-> p18` |
| **`p19`** | `38, 39` | `11 -> 12` | `l_hip -> r_hip` | **跨左右边**：端点互换叠加 x 镜像 → **`(vx, vy) -> (+vx, -vy)`** |

水平翻转坐标映射：在宽 `in_w` 坐标系中采用连续镜像 **`x' = in_w - x`**（而非 `in_w - 1 - x`），避免半像素系统性偏移。实现见 [dataset.py](../fursuit_pose/dataset.py)。

---

## 4. VIP SRAM 与 `pool_size` 精确数学（含 `#1` `pool=0x0` 解法）

### 4.1 为什么 `32,64,96,96` 在 `#1` (`512×336`) 会溢出到 `pool = 0x2a0400`

VIP9000NANODI 的片上 `VIP SRAM` 上限为 **`2 MiB`（`2,097,152 B` / `0x200000`）**。决定 `pool_size` 是否溢出的最大单个中间特征图出现在 `stride-2` 的 `c2` 阶段（`UINT8` 每元素 `1 B`）：

$$\text{tensor\_bytes} = c_2 \times \left(\frac{H}{2}\right) \times \left(\frac{W}{2}\right)$$

- **`#1`（`512×336`）+ `c2 = 64`**：`64 × 168 × 256 = 2,752,512 B`（`0x2A0000`）`> 2 MiB` → 编译器强制溢出到外部临时池，加 `0x400` 对齐后得到 **`pool_size = 0x2a0400`（`2.63 MiB`）**，远超原厂 `0x58d80`（`355 KiB`）。
- **`#1`（`512×336`）+ `c2 = 40`**：`40 × 168 × 256 = 1,720,320 B`（`1.64 MiB`）`< 2 MiB` → 完整驻留片上 `VIP SRAM`，实现 **`pool_size = 0x0`**，彻底消除溢出风险且优于原厂 `0x58d80`！
- **`#12` / `#13`（`416×288` / `288×416`）+ `c2 = 64`**：`64 × 144 × 208 = 1,916,928 B`（`1.83 MiB`）`< 2 MiB` → 原生 **`pool_size = 0x0`**。

### 4.2 实测编译与硬件契约对比表

| 模型 / 配置 | 训练参数量 | 槽位 | 文件大小 (B) | `pool_size` | `axi_sram` | `vip_sram` | `L / O` | 契约结果 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 原厂 `default.nab` | — | `#12` | `1,302,912` | `0x3df40` | `0xfff00` | `0x200000` | `139 / 271` | 基线 |
| 原厂 `default.nab` | — | `#13` | `1,294,336` | `0x3df40` | `0xfff00` | `0x200000` | `139 / 260` | 基线 |
| 原厂 `default.nab` | — | `#1` | `1,254,528` | `0x58d80` | `0xfff00` | `0x200000` | `152 / 421` | 基线 |
| `v3_neon` (`32,64,96,96`) | `1,184,748` | `#12` | `1,004,736` | **`0x0`** | `0xfff00` | `0x200000` | `35 / 80` | PASS |
| `v3_neon` (`32,64,96,96`) | `1,184,748` | `#13` | `1,004,416` | **`0x0`** | `0xfff00` | `0x200000` | `35 / 80` | PASS |
| `v3_neon` (`32,64,96,96`) | `1,184,748` | `#1` | `1,005,760` | `0x2a0400` | `0xfff00` | `0x200000` | `35 / 84` | PASS（池超原厂） |
| **`v4` (`32,64,96,96, fpn=96`)** | `1,655,121` | `#12` | `1,177,344` | **`0x0`** | `0xfff00` | `0x200000` | `41 / 100` | PASS（比原厂小 `125 KB`） |
| **`v4+p5+fg_aux` (`32,64,96,96, fpn=96, p5=64`)** | `1,931,427` *(导出剥离 `fg_aux`)* | `#12` / `#13` | `1,371,072` / `1,370,752` | **`0x0`** / **`0x0`** | `0xfff00` | `0x200000` | `47 / 120` | PASS（全图感受野且 `100.0% <= 1 LSB`） |
| **`v4` (`32,40,96,96, fpn=96`)** | `1,599,201` | `#1` | `1,152,192` | **`0x0`** | `0xfff00` | `0x200000` | `41 / 129` | PASS（比原厂小 `102 KB` 且池归零） |

---

## 5. `v3` 与 `v4` 架构、NPU 算子边界与 `TVX1` 格式

### 5.1 原厂算子扫描与为何不能直接上 YOLOv26 / Transformer

- **原厂 `#12/#13`**：全部 139 层仅由 `133 × ConvolutionReluPoolingLayer2` + `6 × ConcatLayer` 构成（典型 TF 1.x OpenPose）。
- **原厂 `#7`**（`aed_03_00_05_rc2_NHWC`）：原厂量产固件中**真实存在 `DeConvolutionLayer`**，证明转置卷积是索尼 NPU 驱动原生支持的硬件算子。
- **全部 17 个原厂模型中均未出现 `ResizeLayer`**；SiLU/Swish、Self-Attention / LayerNorm / Softmax、DFL 分布头等现代 YOLO 组件既不符合 OpenPose 19+40 输出契约，也极易触发 `VIP9000NANODI` `TIM-VX v1.1.34` 编译器回退/失败或 8-bit PTQ 掉点。
- 因此正确解法是**用 `YOLO26x-Pose` 在 PC 端做离线高精预标教师（`prepare_local_dataset.py prelabel-yolo`）**，同时在相机 NPU 端使用经过硬件验证的纯算子集搭建 **`v4`（Ceiling Tech-Stack Edition）**。

### 5.2 `v4` 核心技术升级（完全向后兼容 `v3` 检查点）

1. **`RepBlock` 结构重参数化**（[model.py](../fursuit_pose/model.py)）：
   - 训练期：并行 `3×3 Conv+BN` + `1×1 Conv+BN` + 同通道 `Identity BN`（共 3 分支提升梯度流与表达力）。
   - 导出期：代数等价折叠为**单个 `3×3 Conv + bias + ReLU`**（零额外 NPU 算子、零额外 SRAM、零额外延迟）。实测折叠误差 `max_diff = 2.38e-06 < 1e-5`。
   - 折叠公式：将 `1×1` 核零填充至 `3×3` 中心，将 `Identity BN` 等价为单位矩阵核 `wid[c, c, 1, 1] = γ / sqrt(σ² + ε)`、`bid[c] = β - μ·γ / sqrt(σ² + ε)`，三分支逐元素相加。
2. **`VGG13_BN` `[0,1]` RGB 归一化折叠**：
   - 将 ImageNet `mean=[0.485,0.456,0.406]`、`std=[0.229,0.224,0.225]` 与 VGG 卷积 `bias` 代数吸收进首层 `backbone[0]` 的权重与 BN `running_mean`，使模型直接吃原始 `[0,1]` RGB 张量（无额外减均值/除方差算子）。对于 `RepBlock` 主干，`rbr_1x1` / `rbr_id` 的 BN 权重初始化为 `0.05`，保证第 0 步贴近 ImageNet 特征且三分支均可训练。
3. **`stride-32 -> stride-16 -> stride-8` 双级全图金字塔 FPN 上下文分支（`use_fpn=True, use_p5=True, p5_ch=64`）**：
   - `feat_s8 -> MaxPool(2) -> RepBlock(c3->fpn_ch) -> RepBlock(fpn_ch->fpn_ch) -> [MaxPool(2) -> RepBlock(fpn_ch->p5_ch) -> RepBlock(p5_ch->p5_ch) -> DeconvBNReLU(k=2,s=2,p5_ch->p5_ch//2) -> Concat([p4,p5_up]) -> RepBlock(->fpn_ch)] -> DeconvBNReLU(k=2,s=2,fpn_ch->c3//2) -> Concat([feat_s8,p4_up]) -> RepBlock(->c3)`。
   - 槽位 `#12`（`416×288 -> 52×36 -> 26×18 -> 13×9`）与 `#13`（`288×416 -> 36×52 -> 18×26 -> 9×13`）均**完美整除 32**，零裁切零补零实现全图级感受野；备用槽位 `#1`（`512×336 -> 32×21`）自动在训练/推理注入零通道并在 [export_quant.py](../fursuit_pose/export_quant.py) 导出期代数切片 `p4_fuse[:, :fpn_ch]` 无损跳过 `p5` 算子。
4. **`OP_DECONV2D` 硬件权重布局实测铁律**：
   - 检查 `TIM-VX v1.1.34` `deconv.cc` 与 `1-hot` 脉冲探针实验确认：**`VSI_NN_OP_DECONVOLUTION` 忽略 `kernel_layout_` 参数，固定按 OpenVX `WHCN` 转置卷积顺序 `{kW, kH, Oc, Ic}` 读取权重，无空间翻转。**
   - 该顺序在 C 连续内存中**恰好等于 PyTorch `nn.ConvTranspose2d.weight` 的原生形状 `(Ic, Oc, kH, kW)`**！因此 [export_quant.py](../fursuit_pose/export_quant.py) 中的 `fold_deconv_bn()` **不做转置、不做翻转**，并在 DAG 中声明权重维度为 `(kW, kH, Oc, Ic)`。
   - 实测与 `PyTorch F.relu(F.conv_transpose2d(...))` 量化参考对齐度：`100.00% <= 2 LSB`。
5. **全量 COCO `train2017` 训练引擎与前景对齐辅助头（`use_fg_aux=True`）**：
   - 借鉴 YOLO27 Foreground Alignment Supervision，在共享 `1/8` 特征图 `feat`（`3×3 ConvBNReLU -> 1×1 Conv -> 1ch`）和末级姿态分支最终线性 `1×1` 输出头前的 `[penult_paf, penult_hm]`（`1×1 Conv -> 1ch`）挂载训练期辅助头；监督目标为关键点热力图与 PAF 有效区域的二值并集 `hm > 0.05 | |paf| > 0.05`，使用屏蔽 `ignore_bboxes` 的 fp32 Sigmoid Focal Loss（`alpha=0.75, gamma=2.0`，默认先验偏置 `-2.1972246`，权重 `0.25`）。
   - 导出 `TVX1` / `.nb` 时，[export_quant.py](../fursuit_pose/export_quant.py) 仅遍历 `backbone`、`fpn_*` 与 `stages`，自动完整剥离辅助头，**不增加任何 NPU 算子、推理延迟或 `VIP SRAM` / `pool_size` 占用**，专用于改善 8-bit 定点量化后的热力图信噪比与背景误检抑制。
   - 过滤 `iscrowd == 1` 或 `num_keypoints == 0` 标注；人群框 `ignore_bboxes` 在非前景处（`hm <= 0.05`）将 loss mask 置零。
   - 支持 `--coco-neg-count` 自动抽取无人背景图作负样本，抑制空景误检。
   - 标配 `ModelEMA`（`--ema`）、CUDA `fp16`（`--amp`）、线性预热 + 余弦退火 LR、`--init-from` 两阶段微调（自动继承 Phase-1 `config`）及 `_best.pt` 最佳权重保存。

### 5.3 `TVX1` 中间 DAG 二进制格式（[export_quant.py](../fursuit_pose/export_quant.py) ↔ [pose_nbg_compiler.cpp](../native/pose_nbg_compiler.cpp)）

- 文件头：`b"TVX1"` + `version:u32(1)` + `network_name:char[64]` + `num_tensors:u32` + `num_ops:u32` + `num_inputs:u32` + `num_outputs:u32`。
- 张量表：`(id, name[64], attr[0=TRANSIENT,1=CONSTANT,2=INPUT,3=OUTPUT], dtype[0=FP32,1=FP16,2=UINT8,3=INT8,4=INT32], qtype[0=NONE,1=ASYMM,2=PER_CH], channel_dim:i32, ndim:u32, dims[6]:u32, num_scales:u32, scales[], zps[], data_bytes:u32, data[])`。
- 算子表：`(op_type, n_in, in_ids[], n_out, out_ids[], n_params, params[])`：

| `op_type` | 算子 | `params` 含义 |
|---:|---|---|
| `1` | `Conv2d` | `[oc, kw, kh, sw, sh, pl, pr, pt, pb, dil_w, dil_h, mult]`（权重 dims `(kw,kh,ic,oc)`） |
| `2` | `Relu` | `[]` |
| `3` | `Relu6` | `[]` |
| `4` | `MaxPool2d` | `[kw, kh, sw, sh, pl, pr, pt, pb, round_ceil]` |
| `5` | `Concat` | `[axis]`（WHCN 通道轴为 `2`） |
| `6` | `AvgPool2d` | 同 `MaxPool2d` |
| `7` | `DeConv2d` | `[oc, kw, kh, sw, sh, pl, pr, pt, pb, out_pad_w, out_pad_h, group]`（权重 dims **`(kw,kh,oc,ic)`**） |

*(注：[pose_nbg_compiler.cpp](../native/pose_nbg_compiler.cpp) 当前已进一步扩展支持 `8=Sigmoid / 9=Softmax / 10=Reshape / 11=Transpose / 12=Add / 13=FullyConnected` 以覆盖 `#07/#08` 野生动物槽位。)*

### 5.4 `TIM-VX v1.1.34` `GL.OCB_REMAP` 硬件寄存器覆写问题与无损清洗（实机铁律）

- **硬件根因**：原厂 `default.nab` 全部 17 个模型槽位均**仅在 `op[0]`（`buf[0]` `INIT_STATES`，`otype=65535`）**中包含 `GL.OCB_REMAP`（`0x08010E4E / 0x08010E4F / 0x08010E50`）加载指令，并附带 `p_cnt=3` 条驱动重定位，由机身 `adam_app.bin` 在加载模型时填入真实硬件 SRAM 映射（如 AXI SRAM `0x0ff00000`）；其余 `op[1..N-1]` 命令缓冲从不触碰这三个寄存器。
- **编译器陷阱**：`TIM-VX v1.1.34` 编译输出会在**每个非初始化算子 `op[1..N-1]`** 的命令缓冲中硬编码插入 24 字节 `GL.OCB_REMAP` 模板（`0x08010E4E=0xFF000000, 0x08010E4F=0x01000000, 0x08010E50=0x01100000`）：
  - `NN (otype=2)` / `TP (otype=3)` 位于命令缓冲偏移 `0`；
  - `SH (otype=1)`（如 `#07` 的部分算子）位于 24 字节 `SH_PIPE_PREAMBLE`（`0x08015580 0x2, 0x08010E02 0x701, 0x48000000 0x701`）之后的偏移 `24`。
- **为何仿真器会漏检**：PC 端 `nbg_runner`（`libEmulator.so`）恰好采用与该模板一致的仿真地址空间，因此仿真推理与数值对齐会 100% 通过；但一上真机，这些无重定位的硬编码值会直接覆写全局 NPU SRAM 重映射寄存器，**不仅导致当前自定义模型失效，还会连带污染机内其他未修改的原厂 AI 对焦模型**。
- **工具链根治与门禁**：
  - [pose_nbg_compiler.cpp](../native/pose_nbg_compiler.cpp) 在生成 `.nb` 时默认执行 `SanitizeVpmnOcbRemap()`，无损剥离 `op[1..N-1]`（`SH/NN/TP`）的 24B `GL.OCB_REMAP` 模板、尾填 `0`、缩减对应 `dtab` 长度并将 `PATCH_TYPE_COMMAND (pt=0)` 的 `dest_off` 左移 `24`（同时校验移位后的硬件命令字）；
  - [timvx_bridge.py](../fursuit_pose/timvx_bridge.py) 的 `compile_dag()` 在返回前会二次复核，如遇旧版未重编二进制自动补做无损清洗；
  - [nab_tool.py](../tools/nab_tool.py) 的 `parse_vpmn_info()` / `validate_replacement_contract()` 与 [preview_and_audit.py](../tools/preview_and_audit.py) 的 `audit-nb` 均强制门禁 **`ocb_remap_op_clobbers == 0`**，并提供独立命令行 `python tools/nab_tool.py sanitize-nb --in raw.nb --out clean.nb` 供历史 `.nb` 无损修复。

---

## 6. 与 `a7cr-hybrid-firmware`（方法 B）集成及实机安全规范

### 6.1 正交性说明

- `a7cr-hybrid-firmware`（方法 B）仅修改 `nflasha15:/lib/appFw.so`、`nflasha8:cpapp-b.bin` 与 `nflasha5`，**完全不触碰** `nflasha15:/data/ai_dict/default/default.nab` 与 `adam_app.bin`。
- 替换 `#12 + #13`（无论 `v3_neon` 还是 `v4`）后 `default.nab` **反而比原厂更小**（`v3_neon` 缩小约 `588 KB`；`v4` 预计缩小约 `250 KB`），`nflasha15` ext2 分区空间完全充裕。

### 6.2 `nflasha15` 注入与校验命令（Linux / WSL2）

```bash
# 假设 custom_default.nab 已通过 nab_tool.py replace 校验通过（含 ocb_remap_op_clobbers == 0）
# 务必操作副本，保留原厂 nflasha15 备份！
cp work/stock/nflasha15 work/nflasha15_custom.ext2

# 先读取原厂 default.nab 的 inode 权限与属主（α7CR Ver. 2.01 原厂为 mode=0100644, uid=57285, gid=1000）
debugfs -R "stat /data/ai_dict/default/default.nab" work/nflasha15_custom.ext2

# 先删后写避免原位块残留，并完整恢复原厂 mode / uid / gid（缺 uid/gid 会被改为宿主当前用户）
debugfs -w -R "rm /data/ai_dict/default/default.nab" work/nflasha15_custom.ext2
debugfs -w -R "write work/custom_default.nab /data/ai_dict/default/default.nab" work/nflasha15_custom.ext2
debugfs -w -R "set_inode_field /data/ai_dict/default/default.nab mode 0100644" work/nflasha15_custom.ext2
debugfs -w -R "set_inode_field /data/ai_dict/default/default.nab uid 57285" work/nflasha15_custom.ext2
debugfs -w -R "set_inode_field /data/ai_dict/default/default.nab gid 1000" work/nflasha15_custom.ext2

# 强制只读文件系统一致性校验（必须退出码 0！）
e2fsck -fn work/nflasha15_custom.ext2

# 可选：回读核对 SHA-256 与 inode 属性
debugfs -R "stat /data/ai_dict/default/default.nab" work/nflasha15_custom.ext2
debugfs -R "dump /data/ai_dict/default/default.nab /tmp/readback.nab" work/nflasha15_custom.ext2
sha256sum work/custom_default.nab /tmp/readback.nab
rm -f /tmp/readback.nab
```

### 6.3 实机上机安全铁律

1. **强制全量只读备份**：写入任何修改前，必须先对当前机身完成完整只读备份并做回读校验。
2. **保持恢复包 100% 原厂**：**绝对不要**把自定义 `default.nab` 写入恢复镜像，确保随时可一键刷回纯净 `ILCE-7CR Ver. 2.01`。
3. **强制通过 `GL.OCB_REMAP` 门禁（`ocb_remap_op_clobbers == 0`）**：任何通过 `TIM-VX v1.1.34` 编译的 `.nb` 在写入 `default.nab` 前，必须确认已剥离 `op[1..N-1]` 中的 24B `GL.OCB_REMAP` 模板（`nab_tool.py replace` 默认严格拒绝未清洗模型；禁止使用 `--no-strict` 绕过）。
4. **必须失效 WBI4 休眠镜像并拔电池冷启动**：α7CR 正常关机默认走 WBI4 休眠快照（`nflasha5` `WBI2` / 运行时 `*wbi4` `image_mode=2`）。替换 `default.nab` 后必须同步失效休眠快照（例如离线修改 `nflasha5` 魔数或在线触发 WBI drop），并在正常关机待存取灯熄灭后**取出电池 ≥ 60 秒**再装回冷启动，避免相机从旧休眠状态恢复导致新模型未加载或文件系统缓存错乱。
5. **保证容器与文件系统原子完整性**：
   - 若离线重打包 `BODYDATA.DAT`：修改 `nflasha15` 后还必须同步更新包内 `0701_part_image_sum/part_image.sum` 对应的 CRC-32 与字节数；
   - 若在机在线替换 `/usr/data/ai_dict/default/default.nab`：应先写入同目录临时文件、整文件计算并核对 SHA-256、恢复 `mode=0644 / uid=57285 / gid=1000`、`fsync` 文件后原子 `renameat` 替换，并 `fsync` 所在目录。
6. **分步稳妥验证，切勿跨机型混刷**：优先仅替换所需隔离槽位（如 `#12+#13` 或 `#07+#08`，均 `pool=0x0`）；本文档全部哈希、偏移、量化 `scale/zp` 均仅针对 **`ILCE-7CR Ver. 2.01`**，不可直接用于 α7C II / α7R V 或其他固件版本。
