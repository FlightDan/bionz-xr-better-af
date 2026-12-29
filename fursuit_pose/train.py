# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Training & distillation loop for FursuitPoseNet (Plan A: Human + Fursuit 18 keypoints)."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fursuit_pose.dataset import FursuitPoseDataset, SyntheticPoseDataset
from fursuit_pose.model import (
    FursuitPoseNet,
    build_tiny_pose_net,
    build_tiny_v4_pose_net,
    count_parameters,
    load_imagenet_vgg13_bn_stem,
)
from fursuit_pose.schema import SLOT_SPECS


class _AllStagesWrapper(torch.nn.Module):
    """Thin wrapper so nn.DataParallel invokes FursuitPoseNet.forward_train()."""

    def __init__(self, net: FursuitPoseNet):
        super().__init__()
        self.net = net

    def forward(
        self, x: torch.Tensor
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
        return self.net.forward_train(x)


class ModelEMA:
    """Float32 exponential moving average of model parameters and buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.ema = copy.deepcopy(model).eval()
        self.ema.float()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().float(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def compute_fg_focal_loss(
    fg_logits_list: list[torch.Tensor],
    target_paf: torch.Tensor,
    target_hm: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Masked Sigmoid Focal Loss on union binary foreground mask (hm > 0.05 | |paf| > 0.05)."""
    if not fg_logits_list:
        return torch.zeros((), device=target_hm.device)
    with torch.no_grad():
        fg_hm = target_hm.max(dim=1, keepdim=True).values > 0.05
        fg_paf = target_paf.abs().max(dim=1, keepdim=True).values > 0.05
        tgt_f = (fg_hm | fg_paf).float()
        mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    total_fg = torch.zeros((), device=target_hm.device, dtype=torch.float32)
    for lg in fg_logits_list:
        lg_f = lg.float()
        bce = F.binary_cross_entropy_with_logits(lg_f, tgt_f, reduction="none")
        prob = torch.sigmoid(lg_f)
        p_t = tgt_f * prob + (1.0 - tgt_f) * (1.0 - prob)
        alpha_t = tgt_f * alpha + (1.0 - tgt_f) * (1.0 - alpha)
        loss_px = alpha_t * ((1.0 - p_t).pow(gamma)) * bce * mask_f
        total_fg = total_fg + (loss_px.sum() / denom)
    return total_fg / float(len(fg_logits_list))


def compute_neg_peak_loss(
    stage_outputs: list[tuple[torch.Tensor, torch.Tensor]],
    fg_logits_list: list[torch.Tensor] | None,
    is_neg: torch.Tensor | None,
    *,
    margin_hm: float = 0.025,
    margin_paf: float = 0.035,
) -> torch.Tensor:
    """Top-K deadzone spike suppression strictly on verified person-free (is_neg==1) samples."""
    dev = stage_outputs[0][1].device
    if is_neg is None:
        return torch.zeros((), device=dev, dtype=torch.float32)
    neg_mask = is_neg.view(-1) > 0.5
    if not bool(neg_mask.any().item()):
        return torch.zeros((), device=dev, dtype=torch.float32)
    ratio = float(neg_mask.float().mean().item())
    n_stages = float(len(stage_outputs))
    stage_loss = torch.zeros((), device=dev, dtype=torch.float32)
    for pred_paf, pred_hm in stage_outputs:
        hm_n = pred_hm[neg_mask].float()
        paf_n = pred_paf[neg_mask].float()
        ex_hm = F.relu(hm_n.abs() - margin_hm).pow(2)
        ex_paf = F.relu(paf_n.abs() - margin_paf).pow(2)
        flat_all = ex_hm.flatten(1)
        top_all = flat_all.topk(min(16, flat_all.shape[1]), dim=1).values.mean()
        flat_ch = ex_hm.flatten(2)
        top_ch = flat_ch.topk(min(8, flat_ch.shape[2]), dim=2).values.mean()
        flat_paf = ex_paf.flatten(1)
        top_paf = flat_paf.topk(min(32, flat_paf.shape[1]), dim=1).values.mean()
        stage_loss = stage_loss + (top_all + 0.5 * top_ch + 0.5 * top_paf)
    stage_loss = stage_loss / n_stages

    fg_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if fg_logits_list:
        for lg in fg_logits_list:
            lg_n = lg[neg_mask].float()
            bce_n = F.binary_cross_entropy_with_logits(
                lg_n, torch.zeros_like(lg_n), reduction="none"
            ).flatten(1)
            fg_loss = fg_loss + bce_n.topk(min(16, bce_n.shape[1]), dim=1).values.mean()
        fg_loss = 0.25 * (fg_loss / float(len(fg_logits_list)))
    return ratio * (stage_loss + fg_loss)


def compute_pose_loss(
    stage_outputs: list[tuple[torch.Tensor, torch.Tensor]],
    target_paf: torch.Tensor,
    target_hm: torch.Tensor,
    valid_mask: torch.Tensor,
    teacher_paf: torch.Tensor | None = None,
    teacher_hm: torch.Tensor | None = None,
    has_teacher: torch.Tensor | None = None,
    distill_weight: float = 0.5,
    pos_weight: float = 0.0,
    fg_logits: list[torch.Tensor] | None = None,
    fg_aux_weight: float = 0.25,
    is_neg: torch.Tensor | None = None,
    neg_peak_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-stage masked (optionally foreground-weighted) MSE + teacher-student distillation + FG alignment loss."""
    gt_paf_loss = torch.zeros((), device=target_paf.device)
    gt_hm_loss = torch.zeros((), device=target_hm.device)
    dist_paf_loss = torch.zeros((), device=target_paf.device)
    dist_hm_loss = torch.zeros((), device=target_hm.device)

    n_stages = len(stage_outputs)
    w_mask = valid_mask  # [N, 1, H, W]

    if pos_weight > 0.0:
        hm_w = w_mask * (1.0 + pos_weight * (target_hm > 0.05).float())
        paf_w = w_mask * (1.0 + 0.5 * pos_weight * (target_paf.abs() > 0.05).float())
    else:
        hm_w = None
        paf_w = None

    for pred_paf, pred_hm in stage_outputs:
        if hm_w is not None and paf_w is not None:
            gt_paf_loss = gt_paf_loss + (((pred_paf - target_paf) ** 2) * paf_w).mean()
            gt_hm_loss = gt_hm_loss + (((pred_hm - target_hm) ** 2) * hm_w).mean()
        else:
            gt_paf_loss = gt_paf_loss + F.mse_loss(pred_paf * w_mask, target_paf * w_mask)
            gt_hm_loss = gt_hm_loss + F.mse_loss(pred_hm * w_mask, target_hm * w_mask)

        if teacher_paf is not None and teacher_hm is not None and has_teacher is not None:
            t_flag = has_teacher.view(-1, 1, 1, 1).float()
            if float(t_flag.sum().item()) > 0:
                if pos_weight > 0.0:
                    dp_w = t_flag * (1.0 + 0.5 * pos_weight * (teacher_paf.abs() > 0.1).float())
                    dh_w = t_flag * (1.0 + pos_weight * (teacher_hm > 0.1).float())
                else:
                    dp_w = t_flag
                    dh_w = t_flag
                denom = t_flag.sum() * pred_paf[0].numel()
                dist_paf_loss = dist_paf_loss + (((pred_paf - teacher_paf) ** 2) * dp_w).sum() / denom.clamp(min=1.0)
                denom_h = t_flag.sum() * pred_hm[0].numel()
                dist_hm_loss = dist_hm_loss + (((pred_hm - teacher_hm) ** 2) * dh_w).sum() / denom_h.clamp(min=1.0)

    gt_paf_loss = gt_paf_loss / n_stages
    gt_hm_loss = gt_hm_loss / n_stages
    dist_paf_loss = dist_paf_loss / n_stages
    dist_hm_loss = dist_hm_loss / n_stages

    if fg_logits and fg_aux_weight > 0.0:
        fg_loss = compute_fg_focal_loss(fg_logits, target_paf, target_hm, valid_mask)
    else:
        fg_loss = torch.zeros((), device=target_hm.device)

    if neg_peak_weight > 0.0 and is_neg is not None:
        neg_loss = compute_neg_peak_loss(stage_outputs, fg_logits, is_neg)
    else:
        neg_loss = torch.zeros((), device=target_hm.device)

    total = (
        gt_paf_loss
        + gt_hm_loss
        + distill_weight * (dist_paf_loss + dist_hm_loss)
        + fg_aux_weight * fg_loss
        + neg_peak_weight * neg_loss
    )
    return total, {
        "total": float(total.item()),
        "gt_paf": float(gt_paf_loss.item()),
        "gt_hm": float(gt_hm_loss.item()),
        "dist_paf": float(dist_paf_loss.item()),
        "dist_hm": float(dist_hm_loss.item()),
        "fg_aux": float(fg_loss.item()),
        "neg_peak": float(neg_loss.item()),
    }


def save_checkpoint(
    path: Path,
    model: FursuitPoseNet,
    extra: dict | None = None,
    *,
    state_dict: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config_dict(),
        "state_dict": state_dict if state_dict is not None else model.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)


def _warmup_cosine_lambda(epochs: int, warmup_epochs: int, min_lr_ratio: float):
    total = max(1, epochs)
    warm = max(0, min(warmup_epochs, total - 1))

    def lr_lambda(ep_idx: int) -> float:
        if warm > 0 and ep_idx < warm:
            return max(1e-3, float(ep_idx + 1) / float(warm))
        if total <= warm:
            return 1.0
        prog = float(ep_idx - warm) / float(max(1, total - warm))
        prog = min(max(prog, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return lr_lambda


def train_loop(
    model: FursuitPoseNet,
    loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    distill_weight: float,
    device: str = "cpu",
    max_steps: int | None = None,
    freeze_stem_bn: bool = False,
    use_stem_lr: bool = False,
    stem_lr_mult: float = 0.2,
    pos_weight: float = 0.0,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.02,
    use_ema: bool = False,
    ema_decay: float = 0.998,
    use_amp: bool = False,
    use_multi_gpu: bool = False,
    fg_aux_weight: float = 0.25,
    neg_peak_weight: float = 0.0,
    best_out: Path | None = None,
    slot_id: int = 12,
    log_every: int = 1,
) -> tuple[list[dict[str, float]], dict | None]:
    model.to(device)
    model.train()
    multi_gpu_active = bool(
        use_multi_gpu and device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.device_count() > 1
    )
    forward_fn = (
        torch.nn.DataParallel(_AllStagesWrapper(model))
        if multi_gpu_active
        else None
    )
    if freeze_stem_bn or use_stem_lr:
        stem_ids = {id(p) for i in range(6) for p in model.backbone[i].parameters()}
        stem_params = [p for p in model.parameters() if id(p) in stem_ids]
        head_params = [p for p in model.parameters() if id(p) not in stem_ids]
        opt = torch.optim.AdamW(
            [
                {"params": stem_params, "lr": lr * stem_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=weight_decay,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _warmup_cosine_lambda(epochs, warmup_epochs, min_lr_ratio)
    )
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None
    amp_active = bool(use_amp and device.startswith("cuda") and torch.cuda.is_available())
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active) if amp_active else None

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    step = 0
    for ep in range(epochs):
        model.train()
        if freeze_stem_bn:
            for i in range(5):
                for m in model.backbone[i].modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.eval()

        ep_stats: dict[str, float] = {"total": 0.0, "gt_paf": 0.0, "gt_hm": 0.0, "dist_paf": 0.0, "dist_hm": 0.0, "fg_aux": 0.0, "neg_peak": 0.0}
        count = 0
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=device.startswith("cuda"))
            tgt_paf = batch["paf"].to(device, non_blocking=device.startswith("cuda"))
            tgt_hm = batch["hm"].to(device, non_blocking=device.startswith("cuda"))
            mask = batch["mask"].to(device, non_blocking=device.startswith("cuda"))
            is_neg = batch.get("is_neg")
            if is_neg is not None:
                is_neg = is_neg.to(device, non_blocking=device.startswith("cuda"))
            t_paf = batch.get("teacher_paf")
            t_hm = batch.get("teacher_hm")
            has_t = batch.get("has_teacher")
            if t_paf is not None:
                t_paf = t_paf.to(device, non_blocking=device.startswith("cuda"))
                t_hm = t_hm.to(device, non_blocking=device.startswith("cuda"))
                has_t = has_t.to(device, non_blocking=device.startswith("cuda"))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_active):
                stage_outs, fg_logits = forward_fn(imgs) if forward_fn is not None else model.forward_train(imgs)
                loss, stats = compute_pose_loss(
                    stage_outs, tgt_paf, tgt_hm, mask,
                    teacher_paf=t_paf, teacher_hm=t_hm, has_teacher=has_t,
                    distill_weight=distill_weight,
                    pos_weight=pos_weight,
                    fg_logits=fg_logits,
                    fg_aux_weight=fg_aux_weight,
                    is_neg=is_neg,
                    neg_peak_weight=neg_peak_weight,
                )
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            if ema is not None:
                ema.update(model)

            for k, v in stats.items():
                ep_stats[k] += v
            count += 1
            step += 1
            if max_steps is not None and step >= max_steps:
                break
        cur_lr = float(opt.param_groups[-1]["lr"])
        sched.step()
        if count:
            avg = {k: v / count for k, v in ep_stats.items()}
            avg["epoch"] = ep + 1
            avg["lr"] = cur_lr
            history.append(avg)
            if best_out is not None and avg["total"] < best_loss:
                best_loss = avg["total"]
                sd_best = ema.ema.state_dict() if ema is not None else model.state_dict()
                save_checkpoint(
                    best_out,
                    model,
                    extra={"slot": slot_id, "best_epoch": ep + 1, "best_loss": best_loss, "ema": use_ema},
                    state_dict={k: v.detach().cpu().clone() for k, v in sd_best.items()},
                )
            if (ep + 1) % log_every == 0 or ep == 0 or (ep + 1) == epochs:
                print(
                    f"[ep {ep + 1:03d}/{epochs:03d}] lr={cur_lr:.2e} loss={avg['total']:.5f} "
                    f"(paf={avg['gt_paf']:.5f} hm={avg['gt_hm']:.5f} "
                    f"fg={avg['fg_aux']:.5f} neg={avg['neg_peak']:.5f} d_paf={avg['dist_paf']:.5f} d_hm={avg['dist_hm']:.5f})"
                )
        if max_steps is not None and step >= max_steps:
            break

    final_sd = (
        {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        if ema is not None
        else None
    )
    return history, final_sd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco-json", help="COCO-format keypoints JSON (human + fursuit annotations)")
    ap.add_argument("--image-dir", help="Image root directory matching COCO file_name entries")
    ap.add_argument("--teacher-dir", help="Optional directory of precomputed soft-label .npz targets (unused by official FurNet releases)")
    ap.add_argument("--neg-dir", help="Optional directory of negative/background images")
    ap.add_argument("--neg-list-json", default="", help="Optional JSON list of image paths to use as negative/background samples")
    ap.add_argument("--coco-neg-count", type=int, default=0, help="Sample person-free images from --coco-json as negatives")
    ap.add_argument("--min-keypoints", type=int, default=1, help="Minimum visible keypoints per positive annotation; smaller ones go to ignore_bboxes")
    ap.add_argument("--neg-peak-weight", type=float, default=0.0, help="Loss weight for Top-K deadzone spike suppression on is_neg==1 samples")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic smoke-test dataset")
    ap.add_argument("--num-samples", type=int, default=64, help="Sample count when using --synthetic")
    ap.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS), help="Reference resolution slot")
    ap.add_argument("--arch", choices=("v3", "v4"), default="v3", help="v4 enables RepVGG + stride-16->8 FPN")
    ap.add_argument("--tiny", action="store_true", help="Use compact verification architecture")
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--stage-ch", type=int, default=64)
    ap.add_argument("--num-stages", type=int, default=3)
    ap.add_argument("--backbone-channels", help="Optional comma-separated 4 ints, e.g. 32,64,96,96 (or 32,40,96,96 for slot #1 pool=0)")
    ap.add_argument("--repvgg", action="store_true", help="Enable RepBlock structural re-parameterization")
    ap.add_argument("--fpn", action="store_true", help="Enable stride-16->8 Deconv FPN receptive-field branch")
    ap.add_argument("--fpn-ch", type=int, default=96, help="Channel width of stride-16 FPN context blocks")
    ap.add_argument("--p5", action="store_true", help="Enable stride-32 full-image FPN context branch (auto-enabled with --arch v4)")
    ap.add_argument("--no-p5", action="store_true", help="Disable stride-32 full-image FPN branch even with --arch v4")
    ap.add_argument("--p5-ch", type=int, default=64, help="Channel width of stride-32 full-image FPN context blocks")
    ap.add_argument("--fg-aux", action="store_true", help="Enable training-only 1ch foreground alignment auxiliary supervision (auto-enabled with --arch v4)")
    ap.add_argument("--no-fg-aux", action="store_true", help="Disable foreground alignment auxiliary supervision even with --arch v4")
    ap.add_argument("--fg-aux-weight", type=float, default=0.25, help="Loss weight for foreground alignment Focal Loss")
    ap.add_argument("--pretrained-vgg", action="store_true", help="Initialize backbone stem from ImageNet VGG13_BN")
    ap.add_argument("--init-from", help="Load Phase-1 checkpoint .pt weights before training (fine-tuning)")
    ap.add_argument("--freeze-stem-bn", action="store_true", help="Keep backbone[0..4] BN in eval mode")
    ap.add_argument("--stem-lr-mult", type=float, default=0.2, help="LR multiplier for backbone[0..5]")
    ap.add_argument("--pos-weight", type=float, default=0.0, help="Extra MSE weight on foreground heatmap/PAF cells")
    ap.add_argument("--augment", action="store_true", help="Enable photometric jitter and mild spatial affine augmentation")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=-1, help="Linear warmup epochs (-1: auto)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.02)
    ap.add_argument("--ema", action="store_true", help="Track and export float32 EMA weights")
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--amp", action="store_true", help="Enable CUDA fp16 mixed precision training")
    ap.add_argument("--multi-gpu", action="store_true", help="Use nn.DataParallel across all visible CUDA GPUs")
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="Output checkpoint .pt path")
    ap.add_argument("--device", default="auto", help="Training device: auto (CUDA if available else CPU), cuda, cuda:0, cpu")
    ap.add_argument("--num-workers", type=int, default=-1, help="DataLoader workers (-1: 4 on CUDA, 0 on CPU)")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    num_workers = (4 if device.startswith("cuda") else 0) if args.num_workers < 0 else args.num_workers
    warmup_epochs = (min(3, args.epochs // 5) if args.epochs >= 10 else 0) if args.warmup_epochs < 0 else args.warmup_epochs

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = SLOT_SPECS[args.slot]

    if args.synthetic:
        ds = SyntheticPoseDataset(
            num_samples=args.num_samples,
            in_h=spec.in_h,
            in_w=spec.in_w,
            color_order=spec.color_order,
        )
    else:
        if not args.coco_json or not args.image_dir:
            raise SystemExit("Provide --coco-json and --image-dir (or use --synthetic)")
        ds = FursuitPoseDataset(
            coco_json=Path(args.coco_json),
            image_dir=Path(args.image_dir),
            in_h=spec.in_h,
            in_w=spec.in_w,
            color_order=spec.color_order,
            teacher_dir=Path(args.teacher_dir) if args.teacher_dir else None,
            neg_dir=Path(args.neg_dir) if args.neg_dir else None,
            neg_list_json=Path(args.neg_list_json) if args.neg_list_json else None,
            coco_neg_count=args.coco_neg_count,
            min_keypoints=args.min_keypoints,
            seed=args.seed,
            paf_scale=spec.paf_scale,
            paf_zp=spec.paf_zp,
            hm_scale=spec.hm_scale,
            hm_zp=spec.hm_zp,
            augment=args.augment,
        )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=(num_workers > 0),
    )

    use_repvgg = bool(args.repvgg or args.arch == "v4")
    use_fpn = bool(args.fpn or args.arch == "v4")
    use_p5 = bool((args.p5 or args.arch == "v4") and use_fpn and not args.no_p5)
    use_fg_aux = bool((args.fg_aux or args.arch == "v4") and not args.no_fg_aux)

    init_ckpt = None
    if args.init_from:
        init_ckpt = torch.load(Path(args.init_from), map_location="cpu", weights_only=False)

    if init_ckpt is not None and not args.backbone_channels and not args.repvgg and not args.fpn and not args.p5 and not args.fg_aux and args.arch == "v3":
        # Automatically inherit exact architecture config when fine-tuning from a Phase-1 checkpoint
        model = FursuitPoseNet(**init_ckpt["config"])
    elif args.tiny:
        model = build_tiny_v4_pose_net() if (use_repvgg or use_fpn) else build_tiny_pose_net()
    else:
        if args.backbone_channels:
            bb_ch = tuple(int(v.strip()) for v in args.backbone_channels.split(","))
        elif args.arch == "v4":
            bb_ch = (32, 64, 96, 96)
        else:
            bb_ch = None
        model = FursuitPoseNet(
            num_paf=40,
            num_hm=19,
            base_ch=args.base_ch,
            stage_ch=args.stage_ch,
            num_stages=args.num_stages,
            backbone_channels=bb_ch,
            use_repvgg=use_repvgg,
            use_fpn=use_fpn,
            fpn_ch=args.fpn_ch,
            use_fg_aux=use_fg_aux,
            use_p5=use_p5,
            p5_ch=args.p5_ch,
        )

    if args.pretrained_vgg and init_ckpt is None:
        loaded = load_imagenet_vgg13_bn_stem(model)
        print(f"[train] Loaded ImageNet VGG13_BN weights into backbone indices {loaded}")
    if init_ckpt is not None:
        missing, unexpected = model.load_state_dict(init_ckpt["state_dict"], strict=True)
        print(
            f"[train] Loaded --init-from {args.init_from} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    out_path = Path(args.out)
    best_out = out_path.with_name(f"{out_path.stem}_best{out_path.suffix}")
    n_gpus = torch.cuda.device_count() if device.startswith("cuda") and torch.cuda.is_available() else 0
    dp_on = bool(args.multi_gpu and n_gpus > 1)
    dev_desc = (
        f"{device} ({torch.cuda.get_device_name(0)} x{n_gpus}, DataParallel={dp_on})"
        if n_gpus > 0
        else device
    )
    print(
        f"[train] arch={'v4' if (model.use_repvgg or model.use_fpn) else 'v3'} "
        f"(repvgg={model.use_repvgg}, fpn={model.use_fpn}, fpn_ch={model.fpn_ch}, "
        f"p5={model.use_p5}, p5_ch={model.p5_ch}, "
        f"fg_aux={model.use_fg_aux}, fg_w={args.fg_aux_weight}, neg_w={args.neg_peak_weight}, min_kp={args.min_keypoints}) | "
        f"params={count_parameters(model):,} | samples={len(ds)} | slot #{args.slot} ({spec.in_w}x{spec.in_h}) | "
        f"device={dev_desc} | num_workers={num_workers} | ema={args.ema} | amp={args.amp} | warmup={warmup_epochs}"
    )
    hist, ema_sd = train_loop(
        model, loader,
        epochs=args.epochs, lr=args.lr,
        distill_weight=args.distill_weight, device=device,
        freeze_stem_bn=args.freeze_stem_bn,
        use_stem_lr=(args.pretrained_vgg or init_ckpt is not None),
        stem_lr_mult=args.stem_lr_mult,
        pos_weight=args.pos_weight,
        weight_decay=args.weight_decay,
        warmup_epochs=warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
        use_ema=args.ema,
        ema_decay=args.ema_decay,
        use_amp=args.amp,
        use_multi_gpu=args.multi_gpu,
        fg_aux_weight=args.fg_aux_weight,
        neg_peak_weight=args.neg_peak_weight,
        best_out=best_out,
        slot_id=args.slot,
        log_every=args.log_every,
    )
    save_checkpoint(
        out_path,
        model,
        extra={"slot": args.slot, "ema": args.ema, "history": hist},
        state_dict=ema_sd,
    )
    hist_out = out_path.with_name(f"{out_path.stem}_history.json")
    hist_out.write_text(
        json.dumps(
            {"config": model.config_dict(), "slot": args.slot, "ema": args.ema, "history": hist},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[train] Saved checkpoint -> {out_path} (best -> {best_out}, history -> {hist_out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
