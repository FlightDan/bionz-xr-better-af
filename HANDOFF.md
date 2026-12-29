# 全本地永久迁移训练与编译手册（HANDOFF · v4 Ceiling Edition）

本手册面向**100% 本地化工作流**设计：从零下载、数据预标、两阶段 `v4` Ceiling 训练、Windows 瞬时可视化自检、WSL2 `TIM-VX v1.1.34` 编译、严格契约审计，到 `default.nab` 回填与 `a7cr-hybrid-firmware`（方法 B）分区注入，**全部步骤均可在你自己的电脑上独立完成，无需再依赖云端环境。**

> **底层逆向事实、17 槽位与 10 个 `.rsc` 全表、精确 float32 I/O 契约、`pool_size` 数学公式、`TVX1` 格式与 `OP_DECONV2D` 硬件铁律**已完整归档至 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)。

---

## 0. 本地工作站双环境架构

| 环境 | 职责 | 为什么这样分工 |
|---|---|---|
| **Windows 10/11 原生（NVIDIA CUDA GPU）** | `resize`、`YOLO26x-Pose` 预标、`merge`、`v4` 两阶段训练、`preview_and_audit.py preview` 可视化与 8-bit PTQ 模拟 | 满血调用本地显卡 CUDA + `fp16 AMP`，无需折腾 C++ 编译 |
| **WSL2 Ubuntu 22.04/24.04（或原生 Linux x86_64）** | `setup_timvx_linux.sh` 编译 `TIM-VX v1.1.34`、`export_quant` 输出 `.nb`、`audit-nb` 严格契约审计、`nab_tool.py replace`、`debugfs` 写入 `nflasha15` | VeriSilicon `TIM-VX v1.1.34` 预编译仿真库 `prebuilt-sdk/x86_64_linux` 仅提供 Linux x86_64 版本 |

*(纯 Linux GPU 主机可将全部步骤合并在同一个终端完成。)*

---

## 1. 需要下载的外部文件清单

| 文件 | 大致体积 | 用途 | 适用方案 |
|---|---:|---|:---:|
| **`a7cr-fursuit-af-v4.zip`** | `< 150 KB` | 本项目完整源码、编译脚本与归档文档 | 必下 |
| **COCO `train2017.zip`**（[cocodataset.org](https://cocodataset.org/#download)） | `~18 GB` | 全量 `~57,000` 张真人姿态图 + 自动抽取无人背景负样本（冲上限） | **方案 A-Max** |
| **COCO `val2017.zip`** | `~778 MB` | 轻量 `~2,693` 张真人图（快速验证 / 省磁盘） | **方案 A-Fast** |
| **COCO `annotations_trainval2017.zip`** | `~241 MB` | 含 `person_keypoints_train2017.json` 与 `person_keypoints_val2017.json` | 必下 |
| **Sony 官方 `ILCE-7CR` Ver. 2.01 `BODYDATA.DAT`** | `~1.06 GB` | 提取原厂 `default.nab`（契约校验基线、可选蒸馏与回填目标） | 必下 |
| **X-AnyLabeling 或 LabelMe** | 轻量 | 人工精修兽头 5 点 + `neck` | 推荐 |

> **安全提醒**：请将 `BODYDATA.DAT`、解包出的 `default.nab`、训练权重 `.pt` 与数据集放在本仓库目录之外的 `work/` 工作目录中（`.gitignore` 也已屏蔽这些后缀）。

---

## 2. 环境搭建（Windows CUDA + WSL2 TIM-VX）

### 2.1 Windows 端（训练与可视化预览）

```powershell
# 进入解压后的 a7cr-fursuit-af 目录
python -m venv .venv
.venv\Scripts\activate

# 按你的 NVIDIA 驱动安装 CUDA PyTorch（示例 CUDA 12.4，CUDA 12.1 用 cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 仅在需要自动预标身体骨架时安装（默认调用 yolo26x-pose.pt）
pip install ultralytics
```

验证显卡可用：

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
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

# 先使用外部上游 fwtool.py 解包你自行获取的官方 α7CR Ver. 2.01 BODYDATA.DAT，得到 nflasha15 ext2 分区镜像
# （本仓库不包含任何固件解密密钥；详见 README.md 第 4 节）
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

*(Windows 访问 WSL2 盘符路径示例：`/mnt/d/a7cr_work/fursuit_pose.pt`。建议把 `third_party/TIM-VX` 留在 WSL2 原生 ext4 目录如 `~/a7cr-fursuit-af` 下，编译速度远快于 `/mnt/c`。)*

---

## 3. 数据准备与兽装标注规范

### 3.1 大图批量缩放（EXIF 自动旋转，长边压到 800 px）

```bash
python tools/prepare_local_dataset.py resize \
  --src-dir /path/to/raw_fursuit_photos \
  --out-dir ../work/fursuit_800 \
  --max-side 800 --quality 90 --recursive
```

### 3.2 `YOLO26x-Pose` 自动预标人体躯干（PC 教师）

```bash
# 默认已升级为 yolo26x-pose.pt（首次运行会自动下载权重；显存紧张可改用 yolo26l-pose.pt 或 yolo11x-pose.pt）
python tools/prepare_local_dataset.py prelabel-yolo \
  --img-dir ../work/fursuit_800 \
  --model yolo26x-pose.pt \
  --conf 0.3 --kp-conf 0.35 --max-instances 3
```

### 3.3 人工精修 6 个关键点（X-AnyLabeling / LabelMe）

打开 `../work/fursuit_800`，**重点检查并修正头部 5 点 + `neck`**（躯干 12 点一般只需微调）：

| 标签名 | 通道 | 标注规范 |
|---|---:|---|
| `nose` | `ch0` | 鼻尖 / 吻部前端中心 |
| `l_eye` / `r_eye` | `ch1 / ch2` | **解剖学自身左右**眼窗或追随眼中心（正面朝镜头时，`l_eye` 在画面右侧） |
| `l_ear` / `r_ear` | `ch3 / ch4` | **耳根**位置（不要标在长耳尖上） |
| `neck` | `ch17` | 头套与脖圈/身体交界（配合 α7CR 2.01 原生遮挡眼救回逻辑） |
| `mid_hip` | `ch18` | 可省略；合并/训练时自动取 `l_hip` 与 `r_hip` 中点 |

**高质量采样建议（来自 `v3_neon` 实测短板分析）**：
- 按 **美系 Toony / 日系 Kemono / 写实 Realistic（尤其深色/纯黑长毛）/ 半身特写 / 侧脸与 45° 转头 / 逆光漫展夜景 / 多人同框** 均衡收集。
- **务必补充竖拍兽装照**（用于 `#13` 槽位 `288×416`）。
- 准备 `50–200` 张**无人物也无兽装的纯背景空景图**（漫展墙壁、灯牌、玩偶摊位、地板）放到 `../work/neg_images/`，抑制空景假焦点。
- **强烈建议预留 `20–40` 张未参与训练的照片**放到 `../work/unseen_eval/` 用于 `preview_and_audit.py` 盲测验收。

### 3.4 合并兽装标注 + 平衡采样（`--fursuit-repeat`）

```bash
# 示例：为 Phase-2 微调合并（假设有 300 张精标兽装图，重复 4 次 ≈ 1200，与 1500 张真人图均衡混合）
python tools/prepare_local_dataset.py merge \
  --labelme-dir ../work/fursuit_800 \
  --fursuit-repeat 4 \
  --coco-human-json /path/to/annotations/person_keypoints_train2017.json \
  --coco-human-img-dir /path/to/train2017 \
  --human-count 1500 \
  --min-human-kps 8 \
  --out-json ../work/p2_merged.json \
  --out-img-dir ../work/p2_images
```

*(快速方案 A-Fast 可将 `--coco-human-json` / `--coco-human-img-dir` 指向 `val2017`，`--human-count 600` 即可。)*

---

## 4. 训练配方（Playbooks）

### 4.1 方案 A-Max（冲上限推荐）：两阶段 `--arch v4`（全量 COCO `train2017` → 兽装精调）

`v4` 默认开启 **`RepBlock` 三分支重参数化**（导出无损折叠为单 `3×3 Conv+ReLU`，0 额外开销）+ **`stride-16 -> stride-8` `Deconv2d` FPN 上下文分支**（大感受野，专克写实长吻/深色大兽头）。

#### 阶段 1：全量 COCO `train2017` 人类底座预训练（含 `3,000` 张无人负样本）

`dataset.py` 会自动过滤 `iscrowd` 与 `num_keypoints == 0` 标注，并在人群框非前景处将 loss mask 置零。

```bash
# 槽位 #12/#13 主力版：32,64,96,96 (pool=0x0)
# 若希望同一权重直出零池 #1 (512x336 pool=0x0)，请改为 --backbone-channels 32,40,96,96
python -u -m fursuit_pose.train \
  --arch v4 \
  --coco-json /path/to/annotations/person_keypoints_train2017.json \
  --image-dir /path/to/train2017 \
  --coco-neg-count 3000 \
  --slot 12 \
  --backbone-channels 32,64,96,96 \
  --fpn-ch 96 \
  --pretrained-vgg \
  --augment \
  --pos-weight 12.0 \
  --ema --ema-decay 0.999 \
  --amp \
  --epochs 40 \
  --batch-size 32 \
  --lr 1.5e-3 \
  --warmup-epochs 3 \
  --log-every 1 \
  --out ../work/v4_p1_human.pt
```

*(参考耗时：RTX 4090 上 `--amp --batch-size 32` 约 `~2–4 分钟/epoch`；显存 `<= 8 GB` 请将 `--batch-size` 调为 `16` 并适当调小 `--lr` 至 `1e-3`。训练自动同时输出 `v4_p1_human_best.pt`。)*

#### 阶段 2：兽装 + 真人均衡微调（自动继承 Phase-1 架构配置）

```bash
python -u -m fursuit_pose.train \
  --init-from ../work/v4_p1_human_best.pt \
  --coco-json ../work/p2_merged.json \
  --image-dir ../work/p2_images \
  --neg-dir ../work/neg_images \
  --slot 12 \
  --augment \
  --pos-weight 12.0 \
  --ema --ema-decay 0.995 \
  --amp \
  --epochs 60 \
  --batch-size 16 \
  --lr 4e-4 \
  --stem-lr-mult 0.2 \
  --warmup-epochs 3 \
  --log-every 5 \
  --out ../work/v4_p2_fursuit.pt
```

#### （可选）专项竖拍 `#13` 微调与零池 `#1` 变体

- **竖拍 `#13` 精调**：若有较多竖拍兽装图，可在 `v4_p2_fursuit_best.pt` 基础上用 `--slot 13 --lr 2e-4 --epochs 25` 再微调一份专用于 `#13` 的权重（不微调也可直接用同一份 `.pt` 导出 `#13`）。
- **零池 `#1`（`512×336` `pool=0x0`）**：**必须**在阶段 1 使用 `--backbone-channels 32,40,96,96` 训练独立权重（不可把 `32,64,96,96` 的权重直接加载到 `32,40,96,96`）。原理见 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#4-vip-sram-与-pool_size-精确数学含-1-pool0x0-解法)。

### 4.2 方案 A-Fast（快速单阶段，基于 `val2017`）

若暂时不想下载 `18 GB` 的 `train2017.zip`，可直接跳过阶段 1，用 `val2017`（`600–1200` 张真人图）+ 兽装图单阶段训练：

```bash
python -u -m fursuit_pose.train \
  --arch v4 \
  --coco-json ../work/train_merged.json \
  --image-dir ../work/train_images \
  --neg-dir ../work/neg_images \
  --slot 12 \
  --backbone-channels 32,64,96,96 \
  --pretrained-vgg \
  --augment \
  --pos-weight 12.0 \
  --ema --amp \
  --epochs 80 \
  --batch-size 16 \
  --lr 1e-3 \
  --log-every 5 \
  --out ../work/v4_fast_fursuit.pt
```

### 4.3 （可选）原厂模型教师蒸馏（仅 WSL2 / Linux）

如果你希望进一步锁死原厂对极端遮挡人体的响应习惯，可在 WSL2 中挑选 `100–200` 张高质量真人图生成软标签（注意：`libEmulator.so` 为单线程软件仿真，约 `90–120 秒/张`）：

```bash
.venv-linux/bin/python tools/distill_teacher.py \
  --nb ../work/slots/slot_12.nb --slot 12 \
  --image-dir ../work/selected_humans \
  --out-dir ../work/teacher_s12
```

随后在 `train.py` 中追加 `--teacher-dir ../work/teacher_s12 --distill-weight 0.5`。*(注：在两阶段全量 COCO `train2017` 方案中，通常已无需耗时跑原厂蒸馏。)*

---

## 5. Windows 瞬时可视化自检与 8-bit PTQ 模拟（无需 WSL2）

每次训练出新 `.pt` 后，在编译 `.nb` 之前先用 `tools/preview_and_audit.py preview` 秒级检查未见照片（包含 3×3 NMS 多目标峰值、头部热力图叠加、骨架连线与 `TVX1` 8-bit 整数 PTQ 误差）：

```powershell
python tools/preview_and_audit.py preview `
  --ckpt ../work/v4_p2_fursuit_best.pt `
  --image-dir ../work/unseen_eval `
  --calib-dir ../work/calib_32 `
  --out-dir ../work/preview_s12 `
  --slot 12 --max-images 16 --cols 4 --peak-thresh 0.15 --ptq-sim
```

验收指标参考：
- 查看 `../work/preview_s12/preview_sheet.png`（FP32）与 `preview_ptq_sheet.png`（8-bit 模拟）：
  - **美系 / 日系 / 写实兽头**：鼻尖 (`nose` 红) 与双眼 (`l_eye` 绿 / `r_eye` 蓝) 应稳定落点，耳根 (`l_ear` / `r_ear` 黄/橙) 不飘到耳尖。
  - **深色毛发写实兽头**：`nose/eye max conf` 理想 `>= 0.45`（若偏低 `< 0.35`，补同类照片并提高 `--fursuit-repeat`）。
  - **真人对照**：必须保持高置信度且无退化。
  - **量化误差**：`mean_ptq_hm_mae` 理想 `< 0.010`；若显著偏大，检查 `calib_32/` 是否均匀覆盖美系/日系/写实/真人/暗光各场景。

---

## 6. 编译三个 `.nb` 槽位、审计与打包 `default.nab`（WSL2 / Linux）

### 6.1 准备 `calib_32/`（代表性校准图）

从各风格各挑 ~8 张缩小图放到 `../work/calib_32/`（美系 / 日系 / 写实暗毛 / 真人各 8 张，共约 `32` 张即可）。

### 6.2 三终端并行编译（大幅节省耗时）

单个全量 `v4` 槽位在 CPU `TIM-VX` 编译器下约耗时 `3–8 分钟`，开 3 个 WSL2 终端并行编译即可：

```bash
# 终端 1：槽位 #12（横拍主力，pool=0x0）
.venv-linux/bin/python -u -m fursuit_pose.export_quant \
  --ckpt ../work/v4_p2_fursuit_best.pt \
  --slots 12 --calib-dir ../work/calib_32 --calib-count 32 --out-dir ../work/compiled

# 终端 2：槽位 #13（竖拍主力，pool=0x0；如有专项竖拍权重可替换 --ckpt）
.venv-linux/bin/python -u -m fursuit_pose.export_quant \
  --ckpt ../work/v4_p2_fursuit_best.pt \
  --slots 13 --calib-dir ../work/calib_32 --calib-count 32 --out-dir ../work/compiled

# 终端 3（可选）：槽位 #1（备用 512x336；建议使用 32,40,96,96 训出的零池权重）
.venv-linux/bin/python -u -m fursuit_pose.export_quant \
  --ckpt ../work/v4_s1_zero_pool_best.pt \
  --slots 1 --calib-dir ../work/calib_32 --calib-count 32 --out-dir ../work/compiled
```

### 6.3 严格契约审计 + 可选 `nbg_runner` 实机仿真对齐

```bash
.venv-linux/bin/python tools/preview_and_audit.py audit-nb \
  --stock-nab ../work/stock/default.nab \
  --slot 12=../work/compiled/slot_12.nb \
  --slot 13=../work/compiled/slot_13.nb \
  --slot 1=../work/compiled/slot_01.nb \
  --ckpt ../work/v4_p2_fursuit_best.pt \
  --image-dir ../work/unseen_eval --parity-count 2 \
  --out-json ../work/audit_report.json
```

*(若只传 `--stock-nab` 与 `--slot`，1 秒内即可完成全部契约与 SRAM/pool 审计；加上 `--image-dir` 会调用 `bin/nbg_runner` 做真实二进制仿真校验，注意单图约 10–30 秒。)*

### 6.4 回填生成自定义 `default.nab` 与端到端回归测试

```bash
# 推荐第一包先仅替换 #12 和 #13（人类识别实际只绑定这两个槽位）
.venv-linux/bin/python tools/nab_tool.py replace \
  --nab ../work/stock/default.nab \
  --slot 12=../work/compiled/slot_12.nb \
  --slot 13=../work/compiled/slot_13.nb \
  --out ../work/custom_default.nab

# （如已编译零池 #1 并打算一并替换，追加 --slot 1=../work/compiled/slot_01.nb）

# 运行本仓库全量自动化回归检查（Check 1, 3, 4, 5, 6 含 RepBlock 折叠与 DeConv2d 对齐）
.venv-linux/bin/python -u tests/verify_e2e.py \
  --stock-nab ../work/stock/default.nab --skip-stock-run
```

### 6.5 注入 `a7cr-hybrid-firmware`（方法 B）并上机

将 `../work/custom_default.nab` 注入 `nflasha15` ext2 分区副本（`debugfs -w` 务必同时恢复原厂 `mode=0100644, uid=57285, gid=1000` 并通过 `e2fsck -fn`；上机替换后必须失效 WBI4 休眠镜像并拔电池 ≥ 60 秒冷启动，**绝对保持原厂恢复包纯净**），完整命令与安全检查项见 [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#6-与-a7cr-hybrid-firmware方法-b集成及实机安全规范)。

---

## 7. 常见问题排查表（Troubleshooting）

| 症状 / 报错 | 原因 | 解决方法 |
|---|---|---|
| `setup_timvx_linux.sh` 报 `uint32_t` / `numeric_limits` 未声明 | GCC 13+ 头文件收紧 | 确认运行最新 `scripts/setup_timvx_linux.sh`，会自动注入 `-include cstdint -include limits` |
| `nbg_runner` / `pose_nbg_compiler` 找不到 `.so` | 未设置 `LD_LIBRARY_PATH` / `VIVANTE_SDK_DIR` | 一律通过 Python `timvx_bridge.py` / `export_quant` / `preview_and_audit.py` 调用，勿裸跑二进制 |
| `audit-nb` 报 `#1 pool_size = 0x2a0400 > stock 0x58d80` | `c2 = 64` 在 `512×336` 下单特征图 `2.625 MiB > 2 MiB VIP SRAM` | 要么先只替换 `#12 + #13`（`.rsc` 未引用 `#1`），要么用 `--backbone-channels 32,40,96,96` 重训 `#1` 达到 `pool=0x0` |
| 导出后 `hm` 全是 0 或极微弱 | 前景像素太稀疏，MSE 被大片背景压成均值 0 | 训练务必开 `--pos-weight 12.0`，且确保 `paf_scale / hm_scale` 与槽位匹配（`--slot 12`） |
| 实机/预览里把人误判为背身、左右耳眼颠倒 | 输入顺序错误（BGR vs RGB）或水平翻转坐标错位 | 检查始终使用 `color_order="RGB"`；本仓库 `dataset.py` 已修正 `x' = in_w - x` 与 `p19` 向量翻转 |
| 黑毛写实兽头置信度低（`< 0.35`） | 暗毛细节少、反差弱、训练样本占比不足 | 补充 30–80 张深色写实/逆光侧脸兽头；启用 `--arch v4` FPN；在 `merge` 时提高 `--fursuit-repeat` |
| 空背景/海报/玩偶乱跳焦点 | 缺少纯背景负样本 | 补充 `../work/neg_images/`（`--neg-dir`）并在阶段 1 打开 `--coco-neg-count 3000` |
| `CUDA out of memory` | 显存低于 8 GB + `batch_size` 太大 | 确认开启 `--amp`，将 `--batch-size` 降至 `8` 或 `16`（同时按比例把 `--lr` 减半） |
| `--init-from` 报 `size mismatch` | 强行用 `32,64,96,96` 权重加载到 `32,40,96,96` 或误改了 `--arch` | 阶段 2 微调时**只需传 `--init-from`，不要再传 `--backbone-channels`/`--arch`/`--fpn`**，`train.py` 会自动精确继承 Phase-1 架构 |
| `preview_and_audit.py` 的 `PTQ hm_MAE > 0.02` | 校准图 `calib_32/` 过于单一（全亮/全人/全兽）或存在极端异常值 | 重新挑 `32` 张覆盖美系/日系/写实/真人/暗光的代表图放到 `calib_32/` 后重新运行 `export_quant` |
| `nab_tool.py replace` 报 `rejected ... non-init GL.OCB_REMAP` | 旧版 `pose_nbg_compiler` 未剥离 `TIM-VX v1.1.34` 在 `op[1..N-1]` 插入的 24B `GL.OCB_REMAP` 模板（真机会覆写全局 NPU SRAM 重映射） | 运行 `python tools/nab_tool.py sanitize-nb --in raw.nb --out clean.nb` 无损修复，并重新编译最新版 `native/pose_nbg_compiler.cpp` |
| `nab_tool.py replace` 报 `scale`/`dims`/`hw_target` 不一致 | 手动改了 `schema.py` 或用了旧版/错位 `.nb` | 恢复原版 `fursuit_pose/schema.py`，确认从 `ILCE-7CR Ver. 2.01` 的 `default.nab` 提取基线并重跑 `export_quant` |
| `prelabel-yolo` 报找不到 `yolo26x-pose.pt` | `ultralytics` 版本过老 | 运行 `pip install -U ultralytics`，或临时改用 `--model yolo11x-pose.pt` |
