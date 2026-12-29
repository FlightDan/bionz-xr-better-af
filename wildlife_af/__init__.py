# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet-Wild v5 package for Sony α7CR (ILCE-7CR Ver. 2.01) wildlife slots #07 & #08."""
from __future__ import annotations

from wildlife_af.blocks import (
    ConvBNReLU,
    DeconvBNReLU,
    FusedQATConv2d,
    IMAGENET_MEAN,
    IMAGENET_STD,
    QARepDBBBlock,
    convert_model_to_folded_qat,
    fold_imagenet_stem_norm,
    ste_fake_quant_asym_u8,
    ste_fake_quant_per_ch_i8,
)
from wildlife_af.export_det08 import FoldedWildDetv5, export_det08_folded_onnx
from wildlife_af.export_quant import (
    CudaTvx1Runner,
    load_tvx1_dag,
    simulate_tvx1_wildlife_cuda,
)
from wildlife_af.model_aed import FurNetWildAEDv5, build_smoke_aed_v5
from wildlife_af.model_aed_v51 import FurNetWildAEDv5_1, build_aed_v51
from wildlife_af.model_det import FurNetWildDetv5, build_det_v5
from wildlife_af.schema import (
    SLOT07_CLS_NAMES,
    SLOT07_FLIP_PAIRS,
    SLOT07_HM_CHANNELS,
    SLOT07_HM_OFFSET,
    SLOT07_SPEC,
    SLOT07_STRIDE,
    SLOT08_SPEC,
    SlotContract,
    TensorContract,
    WILDLIFE_SLOT_SPECS,
    grid_to_image_s07,
    image_to_grid_s07,
)

__all__ = [
    "ConvBNReLU",
    "CudaTvx1Runner",
    "DeconvBNReLU",
    "FoldedWildDetv5",
    "FusedQATConv2d",
    "FurNetWildAEDv5",
    "FurNetWildAEDv5_1",
    "FurNetWildDetv5",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "QARepDBBBlock",
    "SLOT07_CLS_NAMES",
    "SLOT07_FLIP_PAIRS",
    "SLOT07_HM_CHANNELS",
    "SLOT07_HM_OFFSET",
    "SLOT07_SPEC",
    "SLOT07_STRIDE",
    "SLOT08_SPEC",
    "SlotContract",
    "TensorContract",
    "WILDLIFE_SLOT_SPECS",
    "build_aed_v51",
    "build_det_v5",
    "build_smoke_aed_v5",
    "convert_model_to_folded_qat",
    "export_det08_folded_onnx",
    "fold_imagenet_stem_norm",
    "grid_to_image_s07",
    "image_to_grid_s07",
    "load_tvx1_dag",
    "simulate_tvx1_wildlife_cuda",
    "ste_fake_quant_asym_u8",
    "ste_fake_quant_per_ch_i8",
]
