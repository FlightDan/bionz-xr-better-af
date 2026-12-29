<div align="center">

# Better AI AF for BIONZ XR (Unofficial)

**Third-Party `FurNet` Human/Fursuit Pose & Wildlife AF Models and Vivante NPU Compilation Toolchain for BIONZ XR Cameras**

<p>
  <a href="#1-overview"><img src="https://img.shields.io/badge/Models-FurNet%20v5.0%20%26%20Wild%20v5.1-3D6599?style=flat-square" alt="Models: FurNet v5.0 & Wild v5.1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-B54D4D?style=flat-square" alt="License: MITNC-1.0" /></a>
</p>

**[简体中文](README.md)** · **[Benchmarks](#2-quantitative-benchmarks)** · **[Pose Wireframes](#23-human--fursuit-qualitative-comparisons)** · **[Wildlife AF](#24-wildlife--bird-two-stage-af-evaluation)** · **[Architecture](#3-architecture--training-pipeline)** · **[Usage & Fine-Tuning](#4-usage--fine-tuning)** · **[Local Repacking](#42-keyless-local-repacking-for-supported-cameras)** · **[Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)** · **[Roadmap](#45-roadmap)**

</div>

> **Research Goal & Tested Hardware**: This framework investigates whether modern training and quantization techniques (`QARepVGG + DBB` structural re-parameterization, export-stripped `DINOv2` cross-species distillation, folded-graph `QAT` with per-channel `MSE` quantization, tight-head `TAL`, sub-pixel `DSNT`, and anti-twig occlusion training) yield substantial accuracy and hardware-efficiency gains on legacy embedded NPUs. End-to-end verification has been completed on **Sony α7CR Ver. 2.01** across both the human/pose slots (`#12 / #13`) and the native wildlife/bird two-stage slots (`#07 / #08`).
>
> **Independence Notice**: This is an independent, unofficial research project with no affiliation, sponsorship, or endorsement from Sony Group Corporation. Neither this repository nor its accompanying release artifacts **contain any source code, firmware binaries, stock model weights, or decryption keys copyrighted or owned under other intellectual property rights by Sony Group Corporation or its affiliates**.

---

## 1. Overview

The stock subject-recognition graphs shipped in α7CR firmware (the legacy `139`-layer TF 1.x OpenPose human model and the `87`-layer SSD-style animal/bird detector) struggle under extreme poses, foreground occlusion (chain-link fences, branches, tall grass), fursuits, and exotic wildlife morphologies. This project introduces the from-scratch **`FurNet v5` model family** and a complete local compilation toolchain outputting contract-compliant `VPMN v1.15` binaries:

- **Higher Accuracy at Lower Hardware Cost**: All four upgraded slots (`#07 / #08 / #12 / #13`) achieve **`100%` on-chip VIP SRAM residency (`pool_size = 0x0`)**. Human/pose slots `#12 / #13` reduce depth from `139` to `47` layers (`-66.2%`) and eliminate the stock `247.8 KiB` off-chip buffer spill; wildlife detector `#08` shrinks binary size by `37.7%` (`-1.43 MiB`) and cuts live steady-state NPU simulation latency by **`45.1%`** (`Exotic-30` `shards=4`; `#07` **`-16.4%`**), yielding a net **`-1.36 MiB` (`-24.6%`)** dual-slot footprint.
- **Zero-Invasion & Strict Slot-Level Category Isolation**: Neither `adam_app.bin` nor any `*.rsc` metadata is modified, reusing the camera's built-in tracking state machine and `KP 14/15` neck-based occluded-eye fallback (`ch17 = neck`). **Human/fursuit slots (`#12 / #13`, `AAAAAAY.rsc`) and wildlife/bird slots (`#07 / #08`, `AAAAABY/I/Q.rsc`) are 100% isolated in both data and binary deployment**, with `#07/#08` exhibiting `0.0%` false locks on human controls; slots can be replaced individually on demand.
- **Customizable `FurNet v5` Model Family**:
  - **`FurNet-v5.0-human` (Slots `#12 / #13`)**: Trained from scratch on COCO `train2017` and verified zero-person negatives, advancing both landscape (`#12` instance recall `84.5% → 98.2%`) and portrait (`#13` portrait eyes jump from `63.6%` stock to **`89.3%`**).
  - **`FurNet-v5.0-fursuit` (Slots `#12 / #13`)**: Fine-tuned for multi-style fursuit eye, snout, ear-base, and neck tracking **while outperforming stock on human benchmarks**, lifting unseen fursuit eye `PCK@20` from `30.2%` stock to **`81.6%`** and occluded fursuit eyes from `26.9%` to **`87.5%`**.
  - **`FurNet-Wild-v5.1` (Slots `#08 → #07`)**: Native two-stage wildlife & bird AF upgrade (`#08` `320×320` tight-head detector + `#07` `128×128 → 32×32` sub-pixel eye refiner) raising live `mVal-90` eye-lock `71.7% →` **`83.3%`** (`E2E @PCK4` `64.2% → 77.4%`), lifting stratified `Strat-300` (`300` Clean + `300` Twig = `600` live Stock NPU frames) Clean head detection `70.7% →` **`92.7%`** / `E2E @PCK4` `69.0% →` **`82.7%`** and Twig `E2E @PCK8` `58.0% →` **`77.7%`**, lifting `Exotic-30` tropical bird direct head detection `0.0% →` **`100.0%`** & eye-lock `44.4% →` **`100.0%`**, and pushing heavy twig (`Twig-30`) & real foliage occlusion (`Real-8`) eye-lock to **`70.0%`** (stock `30.0%`) and **`75.0%`** (stock `50.0%`) with **`0.0%`** false alarms on hard negatives and human controls.

---

## 2. Quantitative Benchmarks

**Evaluation Protocol**:
- **Human / Fursuit Pose (`#12` `416×288` landscape, `#13` `288×416` portrait)**: Evaluated under the unified `RGB` `UINT8` (`scale = 1/255, zp = 0`) letterbox contract with an identical OpenPose PAF + `3×3` NMS decoder (`peak_thresh = 0.20`, `paf_thresh = 0.15`, `min_kps = 3`). Localization is measured via `PCK@20` (error `<= 20%` of shoulder width).
- **Wildlife / Bird Two-Stage (`#08` `320×320` → `#07` `128×128`)**: Executed directly on compiled `VPMN v1.15` binaries using the Vivante `VIP9000NANODI_PID0XD4` emulator under identical cascade thresholds (`#08 score >= 0.35`, `obj >= 0.50`, head ROI `expand = 1.35`, `#07 eye_peak >= 0.25`).

### 2.1 Human Pose Accuracy Benchmark (Slots `#12` Landscape & `#13` Portrait, Stock vs `FurNet-v5.0-human`)

![Figure 1: Human Pose Accuracy Benchmark (Slots #12 & #13)](docs/assets/benchmark_human_v5_0.png)

> **Figure 1**: Stock baseline vs `FurNet-v5.0-human` on COCO `val2017` human pose accuracy. (a) Slot `#12` landscape (`416×288`, `N = 400`): `v5.0-human` boosts instance recall from `84.5%` to **`98.2%`** (`+13.7 pp`), eyes `61.6% → 68.7%`, nose `71.3% → 74.9%`, ears `58.8% → 66.9%`, head `62.8% → 69.4%`, `ch17` neck `58.4% → 65.5%`, and body `34.7% → 45.5%` (`+10.8 pp`); (b) Slot `#13` portrait matched (`288×416`, `N = 24`): `v5.0-human` reaches **`100.0%`** instance recall (`95.8%` stock), lifting eyes `63.6% →` **`89.3%`** (`+25.7 pp`), head `69.9% →` **`84.7%`**, and body `45.5% →` **`50.8%`** (extended `#13` portrait `N = 120` achieves `98.3 / 86.9 / 85.6 / 53.8%` Inst/Eyes/Head/Body; occluded `#12 coco_occ24` reaches `100.0%` Inst, `82.1%` Eyes, and `49.3%` Body).

### 2.2 Held-Out Fursuit & Human Eye-Lock Parity Benchmark (Slots `#12` & `#13`, Stock vs `v5.0-human` vs `v5.0-fursuit`)

Strictly isolated from the training set by filename and source-shoot path (zero overlap), spanning diverse fursuit styles, profiles, low-light, multi-subject scenes, and heavy synthetic occlusion:

![Figure 2: Unseen Fursuit Held-Out Evaluation & Human Eye Lock Parity (Slots #12 & #13)](docs/assets/benchmark_fursuit_v5_0.png)

> **Figure 2**: Unseen fursuit held-out evaluation alongside human COCO eye-lock parity (Stock vs `v5.0-human` vs `v5.0-fursuit`). (a) Unseen fursuit & occlusion splits: on `#12 val_fursuit` (`N = 32`), `v5.0-fursuit` lifts instance recall from `71.9%` (stock) to **`100.0%`** (zero-shot `v5.0-human` `90.6%`), eyes `30.2% →` **`81.6%`** (`v5.0-human` `52.1%`), nose `30.0% →` **`85.7%`**, head `33.1% →` **`61.7%`**, `ch17` neck `59.4% →` **`92.9%`** (activating native `KP 14/15` eye fallback), and body `32.9% →` **`69.9%`**; on occluded `#12 fs_occ16`, eyes surge `26.9% →` **`87.5%`** (full `fs_occ32`: `84.6%`); on portrait `#13 val_fursuit_16`, eyes climb `37.5% →` **`76.0%`** (full `#13 val_fursuit` `N = 32`: `80.4%` eyes & `82.1%` neck); (b) Human eye-lock parity (`PCK@20`): `v5.0-fursuit` outperforms Stock across all four human COCO benchmarks — `#12 Val400` (`69.1%` vs `61.6%` stock / `68.7%` `v5.0-human`), `#12 Val120` (`70.4%` vs `60.6%` / `69.4%`), `#12 Occ24` (`77.5%` vs `72.5%` / `82.1%`), and `#13 Port24` (`69.7%` vs `63.6%` / `89.3%`) — while maintaining **`0.0%` (`0/60`)** empty-scene false instances on `clean_empty_60` (`head_max_mean = 0.0235`, `all_max_mean = 0.0280`).

### 2.3 Human & Fursuit Qualitative Comparisons

All pose qualitative plates below are rendered directly from compiled `VPMN v1.15` binaries (`slot_12.nb`) executed live on the Vivante `VIP9000NANODI_PID0XD4` `INT8` emulator with identical decoding thresholds.

#### 2.3.1 Challenging Human Scenes Wireframe Comparison (4 Real COCO `val2017` Test Scenes, Live NPU `slot_12.nb`)

![Figure 3: Qualitative Wireframe Comparison on Real COCO val2017 Test Scenes](docs/assets/qual_coco_v5_0.png)

> **Figure 3**: Live NPU wireframe comparison on 4 real COCO `val2017` scenes with zero synthetic occlusion (Stock `#12` vs `FurNet-v5.0-human` vs `FurNet-v5.0-fursuit`). (a) Airborne skateboard pose (`#000000377635`): stock misses eyes (`0%`) and misplaces head (`33.3%`) and body (`35.7%`), whereas `v5.0-human` locks `Eyes 100% / Head 100% / Body 42.9%` and `v5.0-fursuit` reaches `Eyes 100% / Body 50.0%`; (b) chain-link fence occlusion (`#000000359540`): stock misses the outfielder and fragments the batter (`Neck 0% / Body 23.1%`), while both `v5.0-human` and `v5.0-fursuit` penetrate the mesh cleanly (`Neck 100% / Head 40.0% / Body 50.0%`); (c) indoor multi-person scene (`#000000013659`): stock drops foreground eyes (`0%`) and background limbs (`Body 40.0%`), whereas `v5.0-human` recovers all subjects (`Eyes 100% / Head 100% / Body 80.0%`) and `v5.0-fursuit` achieves `Head 75.0% / Body 80.0%`; (d) low-light motion-blur multi-person (`#000000010707`): stock drops eyes (`0%`) and head (`25.0%`) while fragmenting a seated person (`n = 4` vs `3` GT), whereas both `v5.0-human` (`Body 78.6%`) and `v5.0-fursuit` (`Body 71.4%`) lock **`Eyes 100% / Head 100%`** with exact `3/3` subject counts.

#### 2.3.2 Diverse Real-World Fursuit Wireframe Comparison (Live NPU `slot_12.nb`)

![Figure 4: Qualitative Wireframe Comparison on Diverse Real-World Fursuit Photography](docs/assets/qual_fursuit_v5_0.png)

> **Figure 4**: Live NPU wireframe comparison on 4 diverse real-world fursuit scenes (Stock `#12` vs zero-shot `FurNet-v5.0-human` vs `FurNet-v5.0-fursuit`, 6 subjects total). Across all 4 scenes, stock locks **`0/12`** eyes and **`0/30`** head keypoints, zero-shot `v5.0-human` fragments or misses subjects, while **`v5.0-fursuit` locks exact `6/6` subjects, `12/12` (`100%`) eyes, and `30/30` (`100%`) head keypoints with zero ghost skeletons**: (a) dark-fur kemono indoor portrait — stock misses entirely (`0 dets`), `v5.0-human` splits into 3 fragments (`1` eye), and `v5.0-fursuit` locks exact `1/1` subject (`14 kps`, `2/2` eyes, `eye_pk = 0.89`); (b) white-fluff kemono seated outdoors — stock tracks body only (`0/2` eyes), `v5.0-human` emits a duplicate head fragment (`n = 2`), and `v5.0-fursuit` locks exact `1/1` subject with full **`18/18`** keypoints (`eye_pk = 0.80`); (c) backlit realistic wolf silhouette — stock misses completely (`0 dets`), `v5.0-human` outputs a 5-kp torso stub (`0/2` eyes), and `v5.0-fursuit` penetrates the pitch-dark backlit face to lock `2/2` eyes, `5/5` head keypoints, and `14` total keypoints (`eye_pk = 0.67`); (d) close-up 3-fursuit hug — stock emits a 3-kp stub (`0/6` eyes) and `v5.0-human` misses all three (`0 dets`), whereas `v5.0-fursuit` cleanly separates all `3/3` subjects with `6/6` eyes and `15/15` head keypoints (`14 / 14 / 11 kps`, `eye_pk = 0.95`).

---

### 2.4 Wildlife & Bird Two-Stage AF Evaluation

#### 2.4.1 General Wildlife Capability & NPU Efficiency (`FurNet-Wild v5.1`, Native Slots `#08 → #07`)

To modernize everyday wildlife and bird-in-flight tracking on BIONZ XR, we curated and strictly deduplicated a pan-species wildlife corpus and rebuilt both native cascade stages with `QARepVGG + DBB` structural re-parameterization, export-stripped frozen `DINOv2-Large` cross-species distillation, tight-head `TAL` assignment, local `5×5` `DSNT` sub-pixel eye supervision, and folded-graph `QAT Soup` with per-channel `MSE` quantization. Across live stratified `mVal-90`, our large-scale `Strat-300` eye cascade (`300` Clean + `300` Twig = `600` live Stock NPU frames proportionally stratified from all `2,825` GT visible eyes: Clean head box `70.7% → 92.7%`, `E2E @PCK8` `77.7% → 86.0%`, `E2E @PCK4` `69.0% → 82.7%`, `E2E @PCK2` `48.3% → 67.7%`; Twig head box `57.7% → 88.3%`, `E2E @PCK8` `58.0% → 77.7%`, `E2E @PCK4` `51.7% → 72.0%`), and the full `VAL-4,556` validation set (`n = 2,825` GT visible-eye frames: **`96.96%`** `#08` detection, **`92.78%`** direct head box, **`93.45%`** species-matched eye lock, **`86.65%`** spatially verified `E2E @PCK8`, **`82.41%`** `E2E @PCK4`, `1.28 px` conditional median error, and `99.26%` `inRaw`), `FurNet-Wild v5.1` delivers substantial real-world accuracy gains while cutting live steady-state `#08` NPU simulation latency by **`45.1%`** (`#07 -16.4%`), keeping `pool_size = 0x0`, and reducing the dual-slot binary footprint by **`1.36 MiB` (`-24.6%`, `75.4%` of stock)**.

![Figure 5: General Wildlife & Bird AF Capability and Live NPU Speed (Slots #08 -> #07)](docs/assets/benchmark_wildlife_general_v5_1.png)

> **Figure 5**: General wildlife AF capability and live NPU latency comparison (Stock vs `FurNet-Wild v5.1`, unified gates `#08 score >= 0.35, obj >= 0.50, expand = 1.35, #07 eye_peak >= 0.25, taylor_soft5x5`; `#08` borderline live `.nb` parity `99.96%–99.97% <= 2 LSB` with `0` box diffs, `#07` live parity `99.997%–100.0%`). (a) Stratified live `mVal-90` (`60` clean positives, `53` with GT visible eyes): `Wild v5.1` raises all-positive `#08` direct head detection from `56.7%` to **`80.0%` (`+23.3 pp`)** and species-matched eye lock from `71.7%` to **`83.3%` (`+11.7 pp`)** (eliminating `4 → 0` wrong-species head FPs); on the `n = 53` visible-eye subset, raw lock climbs `79.2% →` **`88.7%`**, spatially verified `E2E @PCK8` `75.5% →` **`81.1%`**, and high-precision `E2E @PCK4` `64.2% →` **`77.4%` (`+13.2 pp`)** with conditional median error improving `2.01 → 1.86 px` (on `paired_84 Clean-30`, eye-lock likewise jumps `73.3% → 86.7%` and head detection `40.7% → 74.1%`); (b) Stratified large-scale eye cascade `Strat-300` (`300` Clean + `300` Twig = `600` live WSL2 `slot_08.nb → slot_07.nb` Stock NPU frames vs `Wild v5.1`, proportionally sampled from all `2,825` GT visible eyes: `169` birds + `131` mammals): under Clean conditions, `Wild v5.1` lifts direct head box `70.7% →` **`92.7%` (`+22.0 pp`)**, `E2E @PCK8` `77.7% →` **`86.0%` (`+8.3 pp`)**, and `E2E @PCK4` `69.0% →` **`82.7%` (`+13.7 pp`)** (raw lock `85.0% → 92.3%`, sub-pixel `E2E @PCK2` `48.3% → 67.7% [+19.3 pp]`, conditional median error `1.74 → 1.23 px`); under Twig occlusion, direct head box leaps `57.7% →` **`88.3%` (`+30.7 pp`)**, `E2E @PCK8` `58.0% →` **`77.7%` (`+19.7 pp`)**, and `E2E @PCK4` `51.7% →` **`72.0%` (`+20.3 pp`)** (Twig lock `62.3% → 87.7% [+25.3 pp]`; matches full `VAL-4,556` `n = 2,825` `PCK@8` within `0.7 pp`; `640` hard negatives stay at `0.78%` `#08` FP); (c) Matched live WSL2 `nbg_runner` latency (lower is better): `#08` drops `44.82 →` **`24.59 s/img` (`-45.1%`, `1.82×`)** on `Exotic-30` (`shards=4`) and `53.60 →` **`41.39 s/f` (`-22.8%`)** on the matched 3-frame `shards=3` probe; `#07` drops `9.41 →` **`7.87 s/ROI` (`-16.4%`)** on `Exotic-120` and `15.08 →` **`12.73 s/ROI` (`-15.6%`)** on `mVal-90`.

![Figure 6: Qualitative Two-Stage Comparison on General Real-World Wildlife Scenes](docs/assets/qual_wildlife_general_v5_1.png)

> **Figure 6**: Live NPU two-stage cascade comparison (`#08 → #07`) on 4 general real-world wildlife photographs (NABirds, AP-10K & Wikimedia Commons CC; zero watermarks, zero synthetic overlays; cyan brackets = `#08` body box, gold box = `#08` head box, bright green square = `#07` locked eye, bottom-right inset = `#07` `128×128` ROI NPU heatmap). (a) Flying cormorant over water (`mVal-90 #12`): stock falls back to a wide body box whose `#07` peak misses (`pk = 0.17`), whereas `Wild v5.1` locks a tight head (`0.36`) and bird eye (`pk = 0.85`, error **`0.58 px`**); (b) zebra in open grassland (`mVal-90 #35`): stock body fallback is rejected by `#07` as background, while `Wild v5.1` locks the head (`0.64`) and mammal eye (`pk = 0.96`, error **`0.97 px`**); (c) backlit dark raptor in flight: stock body fallback misses the eye (`pk = 0.17`), whereas `Wild v5.1` locks a compact head (`0.49`) and bird eye (`pk = 0.64`); (d) dark-plumage NZ bush robin: stock barely grazes threshold (`pk = 0.27`), while `Wild v5.1` delivers a crisp head (`0.69`) and sharp eye lock (`pk = 0.98`).

#### 2.4.2 Hard Scenes: Tropical Birds/Parrots, Heavy Natural Occlusion & False-Alarm Control

In challenging field conditions, many conventional AF models—including Stock ILCE-7CR—suffer severe head-detection and species-lock collapse on two major failure modes: **tropical birds & parrots** (oversized/hooked beaks, vivid plumage, tight macro framing — on the taxonomically fixed `Exotic-30` 100% live NPU benchmark, stock produces **`0/18 (0.0%)`** direct species head boxes and only `44.4%` eye lock across tropical birds, and **`0/8 (0.0%)`** direct head boxes across parrots/macaws) and **heavy natural foliage/twig/grass occlusion** (`Real-8` `37.5%` head / `50.0%` lock; `Twig-30` `22.2%` head / `30.0%` lock).

`FurNet-Wild v5.1` directly targets both regimes through four engineering remedies: (1) pan-species coverage from `Birds-525` + `AnimalWeb-332` with `1,314` taxonomy relabels and macro/edge-truncated head framing; (2) decoupled `#07` negative classification (`l_neg_cls = 0.0`, eliminating vibrant-bird class collapse), an explicit `OUT[3]` visibility deadzone, and a `160`-sheet visual audit of hard crops; (3) `QARepVGG + DBB` `1×3 / 3×1` bar kernels paired with `Anti-Twig` eye-piercing occlusion synthesis, `6×` clean→twig `Self-EMA` consistency distillation, and frozen `DINOv2-Large` MGD cross-species distillation; and (4) tight-head `TAL`, frozen-neck 3-band head recalibration, and Phase 11 dark-subject & hard-negative refresh to maximize hard-scene recall while maintaining near-zero false alarms.

![Figure 7: Challenging Wildlife Scenes: Natural Occlusion, Tropical/Exotic Species & False-Alarm Rate](docs/assets/benchmark_wildlife_hard_v5_1.png)

> **Figure 7**: Hard-scene live NPU evaluation (Stock vs `FurNet-Wild v5.1`). (a) Outdoor natural & twig occlusion: on `Real-8` unseen Wikimedia occluded photos, direct head detection doubles `37.5% (3/8) →` **`75.0% (6/8)`** and strict species-pure eye lock rises `50.0% (4/8) →` **`75.0% (6/8)`**; on expanded `Wiki-14`, head rises `42.9% → 71.4%` and lock `50.0% → 71.4%`; on `Twig-30` (`n = 30`), head detection leaps `22.2% →` **`63.0% (+40.8 pp)`** and eye lock `30.0% →` **`70.0% (+40.0 pp)`**; (b) Tropical birds/parrots & exotic mammals (`Exotic-30` 100% live NPU): `Parrots-8` direct species head jumps `0.0% (0/8) →` **`100.0% (8/8)`** and eye lock `62.5% →` **`100.0%`**; `TropB-18` head jumps `0.0% →` **`100.0%`** and eye lock `44.4% →` **`100.0%`**; `ExoMam-12` `Head@IoU50` rises `66.7% →` **`91.7%`**; overall `Exotic-30` Stage-1 `mAP@50` surges `34.2% (34.16%) →` **`84.1% (84.08%, +49.9 pp)`** with `3 → 0` wrong-species head FPs (full `Exotic-248` `v5.1` hits **`98.8%`** lock / **`91.8%`** `mAP@50`; `Exotic-120` `#07` `PCK@4` `97.2% →` **`100.0%`**; dark-subject `blind_dark` `N = 81` reaches `51.5%` dark head recall, `34/34` locked eyes inside the raw head box, and cuts dark hard-neg `#08` FPR `40.0% →` **`13.3%`**); (c) False-alarm rate (lower is better): `Wild v5.1` hits **`0.0%`** across all four negative suites — `paired_84` hard negatives (`0/16` vs stock `6.2%`), human controls (`0/8` vs stock `12.5%`), `mVal-90` hard negatives (`0/30` vs stock `3.3%`), and `#07` `val_hard_neg` (`n = 150`, `vis >= 0.55` `0/150` vs stock `100.0%`, mean visibility `0.9871 → 0.0074`, **`134×`** lower) — while full `VAL-640` hard negatives stay at **`0.78% (5/640)`** `#08` FP and **`0.47% (3/640)`** terminal false lock `@0.35`.

![Figure 8: Qualitative Two-Stage Comparison on Tropical Parrots/Birds & Heavy Natural Occlusion](docs/assets/qual_wildlife_hard_v5_1.png)

> **Figure 8**: Live NPU cascade comparison on 4 real-world tropical bird/parrot and heavy natural occlusion photographs (zero synthetic twigs/mesh, zero watermarks; Stock `0/4` vs `Wild v5.1` **`4/4`** head & eye lock). (a) Tropical scarlet macaw (`Exotic-30`): stock emits `0 dets`, while `Wild v5.1` locks a tight head (`0.64`) and bird eye (`pk = 0.98`); (b) extreme-beak toucan close-up: stock emits `0 dets`, whereas `Wild v5.1` locks head (`0.66`) and bird eye (`pk = 0.96`); (c) aberrant bush-warbler behind blurred green leaves (Wikimedia CC): stock emits `0 dets`, while `Wild v5.1` penetrates the foliage to lock head (`0.50`) and bird eye (`pk = 0.87`); (d) leopard hidden in tall savanna grass (Wikimedia CC): stock puts a false body box on one ear rejected by `#07` as background (`pk = 0.02`), whereas `Wild v5.1` frames the face cleanly (`head 0.57`) and locks both eyes (`pk = 0.97`).

---

## 3. Architecture & Training Pipeline

### 3.1 Tech Stack & Generational Improvements

End-to-end pipeline: `PyTorch` (`FP16 AMP` + `ModelEMA` + `Warmup-Cosine`) → offline frozen `DINOv2-Large` distillation → folded-graph tail `QAT` + `QAT Checkpoint Soup` → static `8-bit` `SYMMETRIC_PER_CHANNEL` weights + `MSE` activation clipping + custom `TVX1` IR → `VeriSilicon TIM-VX v1.1.34` (`VPMN v1.15`) compilation & live `nbg_runner` integer parity verification.

| Dimension | Stock Baseline (`ILCE-7CR v2.01`) | `FurNet v4.1` (Gen 1) | Ours **`FurNet v5.0 / Wild v5.1`** | Practical On-Camera & Accuracy Gains |
|---|---|---|---|---|
| **Backbone & Re-Param** | `#12/#13`: `139` layers; `#08`: `87`-layer SSD | `RepBlock` (`3×3 + 1×1 + Identity BN`) | **`QARepVGG + DBB`** (`1×3 / 3×1` asymmetric anti-twig branches + `Post-Sum BN`, losslessly folded to single `3×3 Conv` on export) | `#12/#13` stays `47` layers (`-66.2%`), `#08` drops to `67` layers & **`-37.7%`** size; stronger branch/edge discrimination with zero extra NPU ops |
| **Multi-Scale & Heads** | Local `stride-8` stack / legacy static SSD | Dual-scale `Deconv` FPN (`32→16→8`) | `#12/#13` `Deconv FPN` + `#08` **`RepBiFPN` + tight-head `TAL` + size regularizers** + `#07` **local `5×5` `DSNT` sub-pixel loss** | Eliminates bloated head boxes & close-up fragmentation; `mVal-90` `#08` `mAP@50` **`79.1%`** (`+21.7 pp` vs stock), bird-head recall **`+30.0 pp`** (`82.6%` on full `4,556`) |
| **Export-Stripped Distillation** | None | `1ch` foreground `fg_aux` | **Frozen `DINOv2-Large` MGD cross-species distillation + `Self-EMA` clean→occluded distillation**, 100% stripped on `.nb` export | Penetrates camouflage, dark fur, and dense branches with **zero runtime latency or SRAM overhead** |
| **Quantization Pipeline** | Standard `INT8` PTQ | Global `min/max` static PTQ | **Folded-graph tail `QAT` + `SYMMETRIC_PER_CHANNEL` weights + `MSE` activation clipping + `QAT Soup` + `train2017` calibration** | Cuts quantization MAE **`1.99×–2.40×`**; `#08` borderline live parity **`99.96%–99.97% <= 2 LSB`** (`0` box diffs); `#13` portrait eyes **`+25.7 pp`** vs stock |
| **Occlusion & VIP SRAM** | `#12/#13` `pool = 0x3df40` (`247.8 KiB` off-chip spill) | Basic empty-scene `neg_peak` + `pool = 0x0` | **`Anti-Twig` see-through occlusion synthesis + verified pure negatives + decoupled `#07` class/visibility margin**, strict `< 2 MiB` peak | All 4 slots **`pool_size = 0x0`**, `#08` **`-45.1%`** steady-state sim time (`#07 -16.4%`), `Twig-30` lock **`30.0% → 70.0%`** (`Exotic-30` tropical birds **`100.0%`**), occluded fursuit eyes **`87.5%`** |

### 3.2 Training, Isolation & Compilation Workflow

- **`FurNet v5.0` Human / Fursuit Pose (Slots `#12 / #13`, `clean 1+2+3+4`)**:
  - **Stage 1 (Human Base)**: Trained from scratch on full COCO `train2017` mixed with strictly audited zero-person pure negatives (`12.9%–13.3%`, `neg_peak_w = 0.08`, no destructive OHEM), guided by export-stripped `DINOv2-Large` and `Self-EMA` occlusion distillation, finished with folded-graph `QAT`, `U8`-gated `QAT Soup`, and `train2017` `MSE` calibration.
  - **Stage 2 (Fursuit Fine-Tuning)**: Offline `YOLO26x-Pose` body pre-labeling plus manually refined 6 head/neck keypoints mixed with human and pure negative frames — **zero wildlife/animal positive targets ever enter `#12/#13`**.
- **`FurNet-Wild v5.1` Native Wildlife / Bird Cascade (Slots `#07 / #08`)**:
  - **Slot `#08` Tight-Head Detector**: Trained on `118,863` pan-species frames (`Birds-525`, `AnimalWeb-332`, `AP-10K`, `#07`-tightened `COCO-Wild`) with `Anti-Twig` occlusion, dark-fur/camouflage photometric augmentation, tight-head `TAL`, frozen-neck 3-band head recalibration, and `QAT Soup`.
  - **Slot `#07` Sub-Pixel Eye Refiner (`wide`)**: Trained on `104,794` head crops and visually audited hard cases using decoupled `l_neg_cls = 0.0` (eliminating vibrant-bird species collapse), `OUT[3]` visibility deadzone, `6×` clean→twig `Self-EMA` distillation, and local `5×5` `DSNT`.
- **Compiler Extensions, `GL.OCB_REMAP` Sanitization & [Keyless Repacking](#42-keyless-local-repacking-for-supported-cameras)**: [native/pose_nbg_compiler.cpp](native/pose_nbg_compiler.cpp) natively supports `SYMMETRIC_PER_CHANNEL`, `Reshape`, `Transpose (Permute)`, and `Sigmoid` to satisfy the exact binary contracts of `#07` (including `ndim=2` `[3,1]` outputs) and `#08` (21 outputs including `[6,S,S,1]` transposed objectness tensors), and automatically strips the 24-byte `TIM-VX v1.1.34` `GL.OCB_REMAP` (`0x08010E4E/4F/50`) boilerplate from non-init `SH/NN/TP` command buffers so on-camera global NPU SRAM remap registers are never clobbered. Every binary is audited via `nbg_runner` and [tools/nab_tool.py](tools/nab_tool.py) (enforcing `ocb_remap_op_clobbers == 0`) before local keyless repacking into a user-supplied plaintext `default.nab`.

---

## 4. Usage & Fine-Tuning

### 4.1 Release Artifacts (Hosted on GitHub Releases)

To keep the Git repository lightweight, all standalone model checkpoints and compiled binaries are distributed via **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases)** (latest stable: **[v5.0.0](https://github.com/FlightDan/bionz-xr-better-af/releases/tag/v5.0.0)**, bundled with `audit_report.json`, `SHA256SUMS.txt`, and `LICENSE`):

Neither this repository nor its Release artifacts contain any Sony proprietary or copyrighted code, firmware binaries, `default.nab` containers, or stock model weights.

| Release Asset | Format & Size | Intended Use |
|---|---:|---|
| `FurNet-v5.0-{human,fursuit}-ilce7cr-v201-slot{12,13}.pt` | PyTorch FP32 (`~7.0 MB`) | Incremental fine-tuning, custom subjects, custom resolutions |
| `FurNet-v5.0-{human,fursuit}-ilce7cr-v201-slot{12,13}.onnx` | Folded FP32 ONNX (`~6.8 MB`) | Cross-camera recompilation (TIM-VX / Vivante Acuity) or other NPUs (RKNN / TensorRT / NCNN / ORT) |
| `FurNet-v5.0-{human,fursuit}-ilce7cr-v201-slot{12,13}.nb` | `VPMN v1.15` (`~1.44 MiB`) | For ILCE-7CR Ver. 2.01 and other potentially compatible models (`hw_target = 0xd4`, human slots `#12/#13`) |
| `slot_07_v5_1.nb` / `slot_08_v5_1.nb` (`FurNet-Wild v5.1`) | `VPMN v1.15` (`1.80 / 2.36 MiB`) | For ILCE-7CR Ver. 2.01 and other potentially compatible models (wildlife/bird slots `#07/#08`, `-1.36 MiB` vs stock pair) |
| `audit_report.json` + `SHA256SUMS.txt` | Audit & Checksums | Verifies tensor shapes, `scale/zp`, `pool_size = 0x0`, `ocb_remap_op_clobbers = 0`, `<= 2 LSB` parity, and SHA-256 integrity |

> **Downloads & Quick Guide**: Visit **[GitHub Releases (v5.0.0)](https://github.com/FlightDan/bionz-xr-better-af/releases/tag/v5.0.0)** for the quick download guide and release binaries, then follow **[4.2 Keyless Local Repacking for Supported Cameras](#42-keyless-local-repacking-for-supported-cameras)** below to verify and repack locally.

### 4.2 Keyless Local Repacking for Supported Cameras

For verified **Sony α7CR (`ILCE-7CR`) Ver. 2.01** hardware (and any other potentially compatible bodies sharing the exact same quantization contract), use the pure-stdlib, keyless [tools/nab_tool.py](tools/nab_tool.py) utility to verify and repack `.nb` binaries downloaded from **[GitHub Releases](https://github.com/FlightDan/bionz-xr-better-af/releases/latest)** into a plaintext `default.nab` lawfully extracted from your own camera. Strict contract checks (`dims`, `scale/zp`, `hw_target = 0xd4`, `pool_size = 0x0`, `ocb_remap_op_clobbers = 0`) are enforced by default. You may selectively replace `[12, 13]` (Human/Fursuit only), `[7, 8]` (Wildlife/Bird only; selecting the camera's **`Animal/Bird`** recognition mode provides the broadest lock coverage), or `[7, 8, 12, 13]` (isolated 4-slot upgrade):

```bash
# Example 1: Human / Fursuit slots only (#12 / #13; use FurNet-v5.0-human-ilce7cr-v201-slot{12,13}.nb for human-only)
python tools/nab_tool.py replace --stock default.nab --out custom_default.nab \
  --slot 12=FurNet-v5.0-fursuit-ilce7cr-v201-slot12.nb \
  --slot 13=FurNet-v5.0-fursuit-ilce7cr-v201-slot13.nb

# Example 2: Wildlife / Bird slots only (#07 / #08)
python tools/nab_tool.py replace --stock default.nab --out custom_default.nab \
  --slot 7=slot_07_v5_1.nb \
  --slot 8=slot_08_v5_1.nb

# Example 3: Isolated 4-slot upgrade (#07 / #08 + #12 / #13)
python tools/nab_tool.py replace --stock default.nab --out custom_default.nab \
  --slot 7=slot_07_v5_1.nb --slot 8=slot_08_v5_1.nb \
  --slot 12=FurNet-v5.0-fursuit-ilce7cr-v201-slot12.nb \
  --slot 13=FurNet-v5.0-fursuit-ilce7cr-v201-slot13.nb
```

> **Important Before Flashing**: Read [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md#6-与-a7cr-hybrid-firmware方法-b集成及实机安全规范) first. Always create a full read-only factory backup, restore stock `default.nab` inode permissions and ownership (`0644 / 57285:1000`), invalidate the WBI4 hibernation image, and remove the battery for ≥ 60 s for a cold boot. Never flash `ILCE-7CR Ver. 2.01` `.nb` binaries directly onto other camera models or different firmware versions.

### 4.3 Adapting to Other BIONZ XR Bodies or Embedded NPUs

Different BIONZ XR models or firmware revisions may differ in input resolution, quantization `scale/zp`, Vivante `hw_target` PID, or `VPMN` version. Recommended porting flow:

1. **Inspect Target Camera Contract**: Inspect your own extracted plaintext `default.nab` with the keyless stdlib tool to read target dimensions, `scale/zp`, `hw_target`, and `VIP SRAM` budget:
   ```bash
   python tools/nab_tool.py inspect --nab /path/to/target_default.nab
   ```
2. **Export Folded FP32 ONNX**: Losslessly folds all `QARepVGG / DBB` and `BN` layers and strips distillation heads into standard opset-13 ONNX for Vivante Acuity, RKNN, TensorRT, NCNN, or ONNX Runtime (supports any multiple-of-32 `--width` / `--height`):
   ```bash
   python tools/export_onnx.py \
     --ckpt FurNet-v5.0-human-ilce7cr-v201-slot12.pt \
     --out FurNet-v5.0-human-416x288.onnx \
     --slot 12
   ```
3. **Recompile & Audit for Target Contract**: Register the target `SlotSpec` in [fursuit_pose/schema.py](fursuit_pose/schema.py) (pose) or [wildlife_af/schema.py](wildlife_af/schema.py) (wildlife), run static quantization calibration, and verify contract parity before repacking:
   ```bash
   python -m fursuit_pose.export_quant \
     --ckpt FurNet-v5.0-human-ilce7cr-v201-slot12.pt --slots 12 --calib-dir ./calib --calib-count 32 --out-dir ./compiled
   python tools/preview_and_audit.py audit-nb \
     --stock-nab /path/to/target_default.nab --slot 12 --nb ./compiled/slot_12.nb
   ```

### 4.4 Fine-Tuning on Custom Subjects

To adapt `FurNet` to custom domains (specialized subjects, pets, sports, or new occlusions), start from the clean human base `FurNet-v5.0-human` (`fursuit_pose/train_v5.py`) or extend the wildlife pipeline under `wildlife_af/` (`train_aed_v51.py` / `train_det.py`), mixing regular positives with pure empty-scene negatives to prevent forgetting:

```bash
python -m fursuit_pose.train \
  --init-from FurNet-v5.0-human-ilce7cr-v201-slot12.pt \
  --coco-json /path/to/custom_merged.json \
  --image-dir /path/to/images \
  --slot 12 --epochs 25 --batch-size 16 --lr 3e-4 \
  --fg-aux-weight 0.25 --neg-peak-weight 0.20 --augment --ema --amp \
  --out ./work/furnet_custom_s12.pt
```

Additional documentation (currently in Chinese):
- Full local environment setup, training hyperparameters, and compilation guide: [HANDOFF.md](HANDOFF.md)
- Complete 17-slot quantization contract, SRAM formulas, and reverse-engineering reference: [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)

### 4.5 Roadmap

- [x] **Native Wildlife & Bird Two-Stage Upgrade (`FurNet-Wild v5.1`, `#07 + #08`)**: Completed `QARepVGG+DBB`, `DINOv2-L` MGD distillation, Anti-Twig synthesis, tight-head `TAL`, and live `VIP9000NANODI` verification.
- [x] **`v5` Stack Backport to Human & Fursuit Slots (`FurNet v5.0`, `#12 + #13`)**: Completed landscape/portrait `clean 1+2+3+4` upgrade with major gains on `#13` portrait eyes and occluded fursuits.
- [ ] **Additional Native Subject Categories**: Extend the `v5` distillation and zero-pool compilation stack to insect and vehicle (car/train/airplane) slots.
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
