# 全本地迁移训练与编译手册（HANDOFF · FurNet v5.0 & Wild v5.1 Edition）

本手册面向 **100% 本地化工作流**设计：涵盖环境搭建、数据预标与清洗、`FurNet v5.0`（`#12 / #13` 人像/兽装姿态）与 `FurNet-Wild v5.1`（`#07 / #08` 野生动物/鸟类两阶段）训练、Windows 瞬时可视化自检、折叠 ONNX 导出、WSL2 `TIM-VX v1.1.34` 逐通道 `MSE` 编译、严格契约审计，到 `default.nab` 无密钥回填与 `nflasha15` 分区注入。

> **底层逆向事实、17 槽位与 10 个 `.rsc` 全表、人像（`#12/#13/#1`）与野生动物（`#07/#08`）精确 float32 I/O 契约、`pool_size` 数学公式、`TVX1` 全算子表与 `GL.OCB_REMAP` 硬件清洗铁律**已完整归档至 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)。

---

## 0. 本地工作站双环境架构

| 环境 | 职责 | 为什么这样分工 |
|---|---|---|
| **Windows 10/11 原生（NVIDIA CUDA GPU）** | `resize`、`YOLO26x-Pose` 预标、`merge`、`FurNet v5.0` / `Wild v5.1` 训练、`preview_and_audit.py preview` 可视化与 8-bit PTQ 模拟、`tools/export_onnx.py` | 满血调用本地显卡 CUDA + `fp16 AMP`，无需折腾 Windows C++ 交叉编译 |
| **WSL2 Ubuntu 22.04/24.04（或原生 Linux x86_64）** | `setup_timvx_linux.sh` 编译 `TIM-VX v1.1.34`、`export_v5` / `export_det08` 输出 `.nb`、`audit-nb` 严格契约审计、`nab_tool.py replace`、`debugfs` 写入 `nflasha15` | VeriSilicon `TIM-VX v1.1.34` 预编译仿真库 `prebuilt-sdk/x86_64_linux` 仅提供 Linux x86_64 版本 |

*(纯 Linux GPU 主机可将全部步骤合并在同一个终端完成。在 Windows 上直接调用 `export_v5` / `timvx_bridge` 时会自动通过 WSL2 桥接运行 `bin/pose_nbg_compiler` 与 `bin/nbg_runner`；如果 WSL 侧将仓库编译在自定义目录，可通过环境变量 `A7CR_WSL_TIMVX_ROOT=/path/in/wsl` 指定，否则自动探测 `$HOME/a7cr-fursuit-af` 或当前仓库的 `/mnt/<drive>/...` 路径。)*

---

## 1. 需要准备的外部文件清单

| 文件 | 大致体积 | 用途 | 适用管线 |
|---|---:|---|:---:|
| **本仓库源码** | `< 20 MB` | `fursuit_pose/`、`wildlife_af/`、`native/`、`tools/`、`tests/` | 必下 |
| **COCO `train2017.zip` + `val2017.zip` + `annotations_trainval2017.zip`** | `~19 GB` | 真人姿态基座训练 + 纯空景负样本抽取 | `FurNet v5.0` |
| **Meta AI `dinov2_vitl14_pretrain.pth`**（可选） | `~1.1 GB` | 训练期冻结 `DINOv2-Large` MGD 跨物种特征蒸馏（导出期 100% 剥离） | `v5.0` / `Wild v5.1` |
| **野生动物公开数据集**（`NABirds`、`CUB-200-2011`、`AP-10K`、`Birds-525`、`AnimalWeb`、`CAT_DATASET`） | 按需 | `#08` 检测器与 `#07` 眼部精修器从零训练 | `Wild v5.1` |
| **Sony 官方 `ILCE-7CR` Ver. 2.01 `BODYDATA.DAT`** | `~1.06 GB` | 仅用于本地提取原厂 `default.nab` 作为契约校验基线与回填目标（**零蒸馏、零权重复用**） | 必下 |
| **X-AnyLabeling 或 LabelMe** | 轻量 | 人工精修兽头 5 点 + `neck` | 推荐 |

> **安全提醒**：请将 `BODYDATA.DAT`、解包出的 `default.nab`、训练权重 `.pt` 与数据集放在本仓库的 `work/` 工作目录或仓库外目录中（`.gitignore` 已屏蔽 `work/`、`*.DAT`、`*.nab`、`*.nb`、`*.pt` 等后缀）。

---

## 2. 环境搭建（Windows CUDA + WSL2 TIM-VX）

### 2.1 Windows 端（训练、ONNX 导出与可视化预览）

```powershell
python -m venv .venv
.venv\Scripts\activate

# 按你的 NVIDIA 驱动安装 CUDA PyTorch（示例 CUDA 12.4）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 可选：折叠 ONNX 导出与校验
pip install onnx onnxruntime

# 可选：仅在需要自动预标兽装躯干骨架时安装
pip install ultralytics
```

验证显卡与核心单元测试：

```powershell
python -c "import torch, cv2; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python tests/test_nab_ocb_sanitize.py
python tests/test_core_unit.py
```

### 2.2 WSL2 Ubuntu / Linux 端（NBG 编译与固件工具）

```bash
# 安装系统依赖（含 debugfs/e2fsck 所属的 e2fsprogs）
sudo apt-get update
sudo apt-get install -y build-essential cmake git python3-venv python3-dev e2fsprogs

# 在仓库内创建 Linux .venv（仅需 CPU 依赖即可执行导出与编译）
python3 -m venv .venv-linux
.venv-linux/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-linux/bin/pip install -r requirements.txt

# 一键克隆 VeriSilicon/TIM-VX v1.1.34、打 GCC 13 补丁并编译 bin/nbg_runner 与 bin/pose_nbg_compiler
bash scripts/setup_timvx_linux.sh

# 先使用外部上游 fwtool.py 解包自行获取的官方 α7CR Ver. 2.01 BODYDATA.DAT，得到 nflasha15 ext2 分区镜像
# （本仓库不包含任何固件解密密钥；详见 README.md 第 5.4 节）
python3 /path/to/fwtool.py unpack -c /path/to/BODYDATA.DAT -o ../work/unpacked

# 使用 nab_tool.py（纯标准库，无密钥）从明文 nflasha15 提取原厂 default.nab 与 17 个槽位
mkdir -p ../work/stock ../work/slots
.venv-linux/bin/python tools/nab_tool.py extract-ext2 \
  --ext2 ../work/unpacked/0700_part_image/dev/nflasha15 \
  --out-dir ../work/stock

.venv-linux/bin/python tools/nab_tool.py inspect --nab ../work/stock/default.nab
.venv-linux/bin/python tools/nab_tool.py unpack \
  --nab ../work/stock/default.nab \
  --out-dir ../work/slots
```

*(建议把 `third_party/TIM-VX` 与编译后的 `bin/` 放在 WSL2 原生 ext4 目录如 `~/a7cr-fursuit-af` 下，编译与仿真速度远快于 `/mnt/c`；也可通过 `export A7CR_WSL_TIMVX_ROOT=/your/path` 自定义。)*

---

## 3. 数据准备与兽装标注规范

### 3.1 大图批量缩放（EXIF 自动旋转，长边压到 800 px）

```bash
python tools/prepare_local_dataset.py resize \
  --src-dir /path/to/raw_fursuit_photos \
  --out-dir ./work/fursuit_800 \
  --max-side 800 --quality 90 --recursive
```

### 3.2 `YOLO26x-Pose` 自动预标人体躯干

```bash
python tools/prepare_local_dataset.py prelabel-yolo \
  --img-dir ./work/fursuit_800 \
  --model yolo26x-pose.pt \
  --conf 0.3 --kp-conf 0.35 --max-instances 3
```

### 3.3 人工精修 6 个关键点（X-AnyLabeling / LabelMe）

打开 `./work/fursuit_800`，**重点检查并修正头部 5 点 + `neck`**（躯干 12 点一般只需微调）：

| 标签名 | 通道 | 标注规范 |
|---|---:|---|
| `nose` | `ch0` | 鼻尖 / 吻部前端中心 |
| `l_eye` / `r_eye` | `ch1 / ch2` | **解剖学自身左右**眼窗或追随眼中心（正面朝镜头时，`l_eye` 在画面右侧） |
| `l_ear` / `r_ear` | `ch3 / ch4` | **耳根**位置（不要标在长耳尖上） |
| `neck` | `ch17` | 头套与脖圈/身体交界（配合 α7CR 2.01 原生 `KP 14/15` 遮挡眼救回逻辑） |
| `mid_hip` | `ch18` | 可省略；合并/训练时自动取 `l_hip` 与 `r_hip` 中点 |

### 3.4 合并兽装标注 + 真人均衡采样（`--fursuit-repeat`）

```bash
python tools/prepare_local_dataset.py merge \
  --labelme-dir ./work/fursuit_800 \
  --fursuit-repeat 4 \
  --coco-human-json /path/to/annotations/person_keypoints_train2017.json \
  --coco-human-img-dir /path/to/train2017 \
  --human-count 1500 \
  --min-human-kps 8 \
  --out-json ./work/p2_merged.json \
  --out-img-dir ./work/p2_images
```

> **严格类别隔离红线**：`fursuit_pose/train_v5.py` 内置 `assert_category_isolation()`，会拒绝任何包含野生动物/鸟类关键字的数据路径进入 `#12 / #13` 人像/兽装槽位。

---

## 4. 训练配方（Playbooks）

### 4.1 `FurNet v5.0` 人像 / 兽装姿态训练（推荐主力，Slots `#12 / #13`）

`FurNetPoseV5`（[fursuit_pose/model_v5.py](fursuit_pose/model_v5.py)）采用 `QARepDBBBlock` 五分支结构重参数化 + 双级 `Deconv` FPN + 训练期可剥离 `DINOv2-Large` MGD / `Self-EMA` 遮挡蒸馏 + 尾段折叠图 `QAT`（[fursuit_pose/train_v5.py](fursuit_pose/train_v5.py)），导出后严格保持 `47` 层与 `pool_size = 0x0`。

#### 阶段 1：真人基座（COCO `train2017` + 纯净空景负样本）

```bash
python -u -m fursuit_pose.train_v5 \
  --coco-json /path/to/annotations/person_keypoints_train2017.json \
  --image-dir /path/to/train2017 \
  --neg-dir ./work/pure_negatives \
  --slot 12 \
  --width-preset v50 \
  --dino-weights ./work/dinov2_vitl14_pretrain.pth \
  --epochs-main 18 --epochs-qat 4 \
  --batch-size 16 --lr 6e-4 --qat-lr 8e-5 \
  --out-prefix ./work/v5_human_s12
```

*(若无 `dinov2_vitl14_pretrain.pth`，追加 `--no-dino` 即可正常训练；竖屏槽位将 `--slot 12` 改为 `--slot 13`。训练会自动保存 `*_pre_qat_best.pt`、`*_qat_best.pt` 与 `*_history.json`。)*

#### 阶段 2：兽装微调（基于 pre-QAT 真人基座）

```bash
python -u -m fursuit_pose.train_v5 \
  --init-from-v5 ./work/v5_human_s12_pre_qat_best.pt \
  --coco-json ./work/p2_merged.json \
  --image-dir ./work/p2_images \
  --neg-dir ./work/pure_negatives \
  --slot 12 \
  --no-dino \
  --epochs-main 12 --epochs-qat 4 \
  --batch-size 16 --lr 4e-4 --qat-lr 6e-5 \
  --out-prefix ./work/v5_fursuit_s12
```

*(如需无损嫁接旧版 `v4.1` 权重至 `v5.0`，可用 `--init-from-v4 /path/to/v4_1.pt`；如只需轻量快速验证旧版 `v4`，仍可使用 `python -m fursuit_pose.train --arch v4 ...`。)*

### 4.2 `FurNet-Wild v5.1` 野生动物 / 鸟类两阶段训练（Slots `#07 / #08`）

1. **构建 `#08` 多尺度检测数据集**（`CUB-200-2011`、`NABirds`、`AP-10K`、`CAT_DATASET`、`COCO-Wild` + 困难负样本）：
   ```bash
   python -u -m wildlife_af.dataset_det --build \
     --raw-dir ./work/datasets/_raw \
     --coco-root ./work/coco \
     --out-root ./work/datasets/wildlife_s08
   ```
2. **训练 Slot `#08` 全图紧头检测器**（[wildlife_af/train_det.py](wildlife_af/train_det.py)，`320×320 -> 21 outputs`，`QARepDBB + RepBiFPN + TAL + QAT`）：
   ```bash
   python -u -m wildlife_af.train_det --help   # 查看完整双卡 / 单卡训练与 QAT 参数
   ```
3. **训练 Slot `#07` 亚像素眼部精修器**（[wildlife_af/train_aed_v51.py](wildlife_af/train_aed_v51.py)，`128×128 -> 4 outputs`，解耦负样本分类 `l_neg_cls=0.0` + 局部 `5×5` `DSNT` + `Self-EMA` 抗树枝蒸馏）：
   ```bash
   python -u -m wildlife_af.train_aed_v51 --help
   ```

> **洁净室训练说明**：本项目全部官方模型均基于公开数据集与自有标注从零训练，**不使用任何原厂固件模型权重或输出进行知识蒸馏**。

---

## 5. Windows 瞬时可视化自检、8-bit PTQ 模拟与 ONNX 导出

### 5.1 姿态可视化与 PTQ 模拟（同时支持 `v3 / v4 / v5.0`）

```powershell
python tools/preview_and_audit.py preview `
  --ckpt ./work/v5_fursuit_s12_qat_best.pt `
  --image-dir ./work/unseen_eval `
  --calib-dir ./work/calib_32 `
  --out-dir ./work/preview_s12 `
  --slot 12 --max-images 16 --cols 4 --peak-thresh 0.15 --ptq-sim
```

验收指标参考：
- 查看 `./work/preview_s12/preview_sheet.png`（FP32）与 `preview_ptq_sheet.png`（8-bit 模拟）：
  - **美系 / 日系 / 写实兽头**：鼻尖 (`nose` 红) 与双眼 (`l_eye` 绿 / `r_eye` 蓝) 稳定落点，耳根 (`l_ear` / `r_ear` 黄/橙) 不飘到耳尖。
  - **真人对照**：必须保持高置信度且无退化。
  - **量化误差**：`v5.0` 逐通道 `MSE` 下 `mean_ptq_hm_mae` 理想 `< 0.008`。

### 5.2 统一折叠 FP32 ONNX 导出（自动识别 `v4 / v5.0 / Wild #07 / Wild #08`）

```bash
python tools/export_onnx.py \
  --ckpt ./work/v5_fursuit_s12_qat_best.pt \
  --out ./work/weights-FurNet-v5.0-fursuit-slot12.onnx \
  --slot 12
```

---

## 6. 编译 `.nb` 槽位、严格审计与打包 `default.nab`（WSL2 / Linux）

### 6.1 编译 `FurNet v5.0`（`#12 / #13`）与 `FurNet-v5.1-Wild`（`#07 / #08`）

```bash
# 槽位 #12（横拍人像/兽装，per-channel INT8 + MSE，pool=0x0）
.venv-linux/bin/python -u -m fursuit_pose.export_v5 \
  --ckpt ./work/v5_fursuit_s12_qat_best.pt \
  --slot 12 --calib-dir ./work/calib_32 --calib-count 32 \
  --out-nb ./work/compiled/slot_12_furnet_v5_0_fursuit.nb \
  --out-report ./work/compiled/slot_12_report.json

# 槽位 #13（竖拍人像/兽装，pool=0x0）
.venv-linux/bin/python -u -m fursuit_pose.export_v5 \
  --ckpt ./work/v5_fursuit_s13_qat_best.pt \
  --slot 13 --calib-dir ./work/calib_32 --calib-count 32 \
  --out-nb ./work/compiled/slot_13_furnet_v5_0_fursuit.nb

# 槽位 #08（野生动物/鸟类检测器，pool=0x0；可选 --out-onnx 同步输出折叠 ONNX）
.venv-linux/bin/python -u -m wildlife_af.export_det08 \
  --ckpt ./work/s08_best.pt \
  --coco-val ./work/coco/val2017 \
  --stock-nb ./work/slots/slot_08.nb \
  --out-nb ./work/compiled/slot_08_furnet_v5_1_wild.nb \
  --out-onnx ./work/compiled/weights-FurNet-v5.1-wild-slot08.onnx
```

*(Slot `#07` 可在 `train_aed_v51.py` 结束时追加 `--export-nb` 或调用 `wildlife_af.export_quant.export_aed_to_nbg()` 直接导出 `slot_07_furnet_v5_1_wild.nb` 并验证。)*

### 6.2 严格契约审计（支持 `#1 / #7 / #8 / #12 / #13`）

```bash
.venv-linux/bin/python tools/preview_and_audit.py audit-nb \
  --stock-nab ./work/stock/default.nab \
  --slot 7=./work/compiled/slot_07_furnet_v5_1_wild.nb \
  --slot 8=./work/compiled/slot_08_furnet_v5_1_wild.nb \
  --slot 12=./work/compiled/slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=./work/compiled/slot_13_furnet_v5_0_fursuit.nb \
  --out-json ./work/verify_audit_report.json
```

*(未传 `--stock-nab` 时，`audit-nb` 也会自动使用 `schema.py` 中的 `#1 / #7 / #8 / #12 / #13` 精确契约完成离线审计；若需附带 `#12/#13` 的 `nbg_runner` 仿真对齐，可追加 `--ckpt` 与 `--image-dir`。)*

### 6.3 回填生成自定义 `default.nab` 与回归测试

```bash
# 按需单独替换人像/兽装 [12, 13]、野生动物 [7, 8]，或四槽隔离组合替换 [7, 8, 12, 13]
.venv-linux/bin/python tools/nab_tool.py replace \
  --nab ./work/stock/default.nab \
  --slot 7=./work/compiled/slot_07_furnet_v5_1_wild.nb \
  --slot 8=./work/compiled/slot_08_furnet_v5_1_wild.nb \
  --slot 12=./work/compiled/slot_12_furnet_v5_0_fursuit.nb \
  --slot 13=./work/compiled/slot_13_furnet_v5_0_fursuit.nb \
  --out ./work/custom_default.nab

# 运行离线核心单元测试（零外部数据依赖）
.venv-linux/bin/python tests/test_nab_ocb_sanitize.py
.venv-linux/bin/python tests/test_core_unit.py

# 若已编译 TIM-VX 且有本地 stock default.nab，可运行完整端到端校验
.venv-linux/bin/python -u tests/verify_e2e.py \
  --stock-nab ./work/stock/default.nab --skip-stock-run
```

### 6.4 注入 `nflasha15` 分区并上机

将 `./work/custom_default.nab` 注入 `nflasha15` ext2 分区副本（`debugfs -w` 务必同时恢复原厂 `mode=0100644, uid=57285, gid=1000` 并通过 `e2fsck -fn`；上机替换后必须失效 WBI4 休眠镜像并拔电池 ≥ 60 秒冷启动，**绝对保持原厂恢复包纯净**），完整命令与安全检查项见 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#6-与-a7cr-hybrid-firmware方法-b集成及实机安全规范)。

---

## 7. 常见问题排查表（Troubleshooting）

| 症状 / 报错 | 原因 | 解决方法 |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | 旧环境未安装 OpenCV | 运行 `pip install -r requirements.txt`（已包含 `opencv-python-headless>=4.8`） |
| `setup_timvx_linux.sh` 报 `uint32_t` / `numeric_limits` 未声明 | GCC 13+ 头文件收紧 | 确认运行最新 `scripts/setup_timvx_linux.sh`，会自动注入 `-include cstdint -include limits` |
| `nbg_runner` / `pose_nbg_compiler` 找不到二进制或 `.so` | WSL 路径不在默认 `$HOME/a7cr-fursuit-af` 或未设环境 | 通过 `timvx_bridge.py` / `export_v5` 调用，并在 Windows 端设置 `A7CR_WSL_TIMVX_ROOT=/path/to/wsl/repo` |
| `TIM-VX v1.1.34` 编译 `DeConv2d` 崩溃 | `Ic != Oc` 的 `DeConv2d` 使用了 `qtype=2` per-channel 权重 | 保持 `export_v5.py` 默认的 `deconv_weight_qtype="auto_per_channel"`（仅当 `Ic == Oc` 时启用 `qtype=2`） |
| `audit-nb` 报 `expected ID=/path/to/slot_XX.nb` | 旧版文档误写了 `--slot 12 --nb ...` | 正确写法为 `--slot 12=./compiled/slot_12.nb`（可重复传多个 `--slot`） |
| `nab_tool.py replace` 报 `rejected ... non-init GL.OCB_REMAP` | 旧版 `pose_nbg_compiler` 未剥离 `TIM-VX v1.1.34` 在 `op[1..N-1]` 插入的 24B `GL.OCB_REMAP` 模板 | 运行 `python tools/nab_tool.py sanitize-nb --in raw.nb --out clean.nb` 无损修复，并重编最新版 `native/pose_nbg_compiler.cpp` |
| `CATEGORY ISOLATION REDLINE VIOLATION` | 人像/兽装脚本 `train_v5.py` 传入了含动物/鸟类路径名的数据 | 严守 `#12/#13`（人像/兽装）与 `#07/#08`（动物/鸟类）数据路径完全隔离 |
| `CUDA out of memory` | 显存 `<= 8 GB` + `batch_size` 太大或同卡挂载 DINOv2 | 降低 `--batch-size` 至 `8`，或追加 `--no-dino` 关闭训练期 DINOv2 教师 |
| `prelabel-yolo` 报找不到 `yolo26x-pose.pt` | `ultralytics` 版本过老 | 运行 `pip install -U ultralytics`，或临时改用 `--model yolo11x-pose.pt` |
