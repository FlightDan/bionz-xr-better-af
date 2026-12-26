# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Verified Sony α7CR (Ver. 2.01) pose model slot contracts and Plan-A keypoint schema.

All tensor dimensions, quantization scales, and zero points are read verbatim from
official α7CR Ver. 2.01 default.nab (nflasha15:/data/ai_dict/default/default.nab).

Channel order, RGB input order, all 19 heatmap channels, and all 20 PAF limb vector
pairs were empirically verified by executing stock slot_12.nb on TIM-VX v1.1.34
(VSIMULATOR_CONFIG=VIP9000NANODI_PID0XD4) with unflipped RGB, unflipped BGR,
horizontally flipped RGB, and wide-stance RGB synthetic human figures:
  - RGB gives nose/eyes/ears ~0.76-0.87; BGR suppresses face (~0.004-0.034) and causes
    the network to interpret the figure as facing away (mirroring L/R body predictions).
  - OUT[1] (`uid_152_out_0`, 19 ch) is COCO-17 + neck (17) + mid_hip/pelvis (18),
    NOT standard CMU OpenPose-18 with a background channel (ch18 mean ~0.0003,
    peaks dead-center between l_hip and r_hip, corr=0.526 with hm[11]+hm[12]).
  - OUT[0] (`uid_135_out_0`, 40 ch) contains 20 unit vector pairs (vx, vy) pointing
    from src -> dst along the verified skeleton edges below.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SlotSpec:
    slot_id: int
    network_name: str
    in_name: str
    in_w: int
    in_h: int
    in_scale: float
    in_zp: int
    paf_name: str
    paf_scale: float
    paf_zp: int
    hm_name: str
    hm_scale: float
    hm_zp: int
    color_order: str  # Empirically verified: "RGB"
    vpmn_version: str


# Exact IEEE float32 values extracted from α7CR Ver. 2.01 default.nab
SLOT_SPECS: dict[int, SlotSpec] = {
    1: SlotSpec(
        slot_id=1,
        network_name="sony_net_opt_NHWC",
        in_name="input[0]",
        in_w=512,
        in_h=336,
        in_scale=0.003921568859368563,
        in_zp=0,
        paf_name="uid_135_out_0",
        paf_scale=0.007627484854310751,
        paf_zp=127,
        hm_name="uid_152_out_0",
        hm_scale=0.0038414637092500925,
        hm_zp=4,
        color_order="RGB",
        vpmn_version="1.13",
    ),
    12: SlotSpec(
        slot_id=12,
        network_name="model.ckpt-1590000_416x288_NHWC",
        in_name="input[0]",
        in_w=416,
        in_h=288,
        in_scale=0.003921568859368563,
        in_zp=0,
        paf_name="uid_135_out_0",
        paf_scale=0.00726852472871542,
        paf_zp=127,
        hm_name="uid_152_out_0",
        hm_scale=0.004256757441908121,
        hm_zp=8,
        color_order="RGB",
        vpmn_version="1.15",
    ),
    13: SlotSpec(
        slot_id=13,
        network_name="model.ckpt-1590000_416x288_r_NHWC",
        in_name="input[0]",
        in_w=288,
        in_h=416,
        in_scale=0.003921568859368563,
        in_zp=0,
        paf_name="uid_135_out_0",
        paf_scale=0.00726852472871542,
        paf_zp=127,
        hm_name="uid_152_out_0",
        hm_scale=0.004256757441908121,
        hm_zp=8,
        color_order="RGB",
        vpmn_version="1.15",
    ),
}

SCHEMA_VERIFIED = True

# Empirically verified raw OUT[1] (`uid_152_out_0`) 19-channel mapping: COCO-17 + neck + mid_hip
KEYPOINT_NAMES: list[str] = [
    "nose",        # 0  (COCO-17 #0  | Fursuit: snout tip / nose bridge)
    "l_eye",       # 1  (COCO-17 #1  | Fursuit: left visor / eye center)
    "r_eye",       # 2  (COCO-17 #2  | Fursuit: right visor / eye center)
    "l_ear",       # 3  (COCO-17 #3  | Fursuit: left ear base / root)
    "r_ear",       # 4  (COCO-17 #4  | Fursuit: right ear base / root)
    "l_shoulder",  # 5  (COCO-17 #5)
    "r_shoulder",  # 6  (COCO-17 #6)
    "l_elbow",     # 7  (COCO-17 #7)
    "r_elbow",     # 8  (COCO-17 #8)
    "l_wrist",     # 9  (COCO-17 #9)
    "r_wrist",     # 10 (COCO-17 #10)
    "l_hip",       # 11 (COCO-17 #11)
    "r_hip",       # 12 (COCO-17 #12)
    "l_knee",      # 13 (COCO-17 #13)
    "r_knee",      # 14 (COCO-17 #14)
    "l_ankle",     # 15 (COCO-17 #15)
    "r_ankle",     # 16 (COCO-17 #16)
    "neck",        # 17 (Midpoint of l_shoulder & r_shoulder | Fursuit: collar junction)
    "mid_hip",     # 18 (Midpoint of l_hip & r_hip / pelvis center — NOT background!)
]
NUM_KEYPOINTS = 19

# Horizontal flip swap pairs for KEYPOINT_NAMES (0..18)
FLIP_PAIRS: list[tuple[int, int]] = [
    (1, 2),    # l_eye <-> r_eye
    (3, 4),    # l_ear <-> r_ear
    (5, 6),    # l_shoulder <-> r_shoulder
    (7, 8),    # l_elbow <-> r_elbow
    (9, 10),   # l_wrist <-> r_wrist
    (11, 12),  # l_hip <-> r_hip
    (13, 14),  # l_knee <-> r_knee
    (15, 16),  # l_ankle <-> r_ankle
]

# Empirically verified raw OUT[0] (`uid_135_out_0`) 20 PAF limb pairs (src_idx, dst_idx), unit vec src -> dst
PAF_LIMB_PAIRS: list[tuple[int, int]] = [
    (17, 0),   # p0  (ch  0,  1): neck -> nose
    (0, 1),    # p1  (ch  2,  3): nose -> l_eye
    (0, 2),    # p2  (ch  4,  5): nose -> r_eye
    (1, 3),    # p3  (ch  6,  7): l_eye -> l_ear
    (2, 4),    # p4  (ch  8,  9): r_eye -> r_ear
    (5, 3),    # p5  (ch 10, 11): l_shoulder -> l_ear
    (6, 4),    # p6  (ch 12, 13): r_shoulder -> r_ear
    (17, 5),   # p7  (ch 14, 15): neck -> l_shoulder
    (17, 6),   # p8  (ch 16, 17): neck -> r_shoulder
    (5, 7),    # p9  (ch 18, 19): l_shoulder -> l_elbow
    (6, 8),    # p10 (ch 20, 21): r_shoulder -> r_elbow
    (7, 9),    # p11 (ch 22, 23): l_elbow -> l_wrist
    (8, 10),   # p12 (ch 24, 25): r_elbow -> r_wrist
    (5, 11),   # p13 (ch 26, 27): l_shoulder -> l_hip
    (6, 12),   # p14 (ch 28, 29): r_shoulder -> r_hip
    (11, 13),  # p15 (ch 30, 31): l_hip -> l_knee
    (12, 14),  # p16 (ch 32, 33): r_hip -> r_knee
    (13, 15),  # p17 (ch 34, 35): l_knee -> l_ankle
    (14, 16),  # p18 (ch 36, 37): r_knee -> r_ankle
    (11, 12),  # p19 (ch 38, 39): l_hip -> r_hip
]

# Horizontal flip swap table for PAF pairs; pair 19 (l_hip -> r_hip) swaps endpoints too so (vx, vy) -> (+vx, -vy)
PAF_FLIP_PAIRS: list[tuple[int, int]] = [
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
]
PAF_CROSS_LR_PAIRS: set[int] = {19}

# COCO-17 indices map identically onto channels 0..16; 17=neck and 18=mid_hip are derived when missing.
COCO17_TO_KP19: dict[int, int] = {i: i for i in range(17)}

# Plan-A Fursuit annotation guideline (maps fursuit head parts into existing raw NBG head channels)
FURSUIT_KEYPOINT_GUIDE: dict[str, str] = {
    "nose": "ch0  — Fursuit snout tip / nose bridge",
    "l_eye": "ch1  — Fursuit left eye / visor center",
    "r_eye": "ch2  — Fursuit right eye / visor center",
    "l_ear": "ch3  — Fursuit left ear base / root (not floppy tip)",
    "r_ear": "ch4  — Fursuit right ear base / root (not floppy tip)",
    "neck": "ch17 — Collar / head-to-body neck junction (supports α7CR 2.01 eye rescue)",
    "mid_hip": "ch18 — Midpoint of l_hip & r_hip (auto-derived if omitted)",
}
