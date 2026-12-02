"""Matched 3D UNet-BC + Marker-Controlled 3D Watershed baseline on MitoEM 2.0 Beta.

Uses the exact same official split.json (train02..04 train, train01 val), isotropic 16x16x16 nm
patch shape (16, 512, 512), 30-epoch sample plan, and 128-slice Truth.score evaluation on
me2-beta_test01..03 as CleanQuery3D and DecoupledQuery3D.
"""

import argparse
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import label as cc_label
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import watershed

from train_v2 import (
    ME2_PATCH,
    STEPS_PER_EPOCH,
    MitoEM2BetaDataset,
    append,
    load_mitoem2_beta,
    make_mitoem2_beta_plan,
    mitoem2_beta_val_iter,
    single,
    write_json,
)
from experiment_metrics import aggregate, instance_metrics


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=(1, 1, 1)):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=True),
            nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=True),
            nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class PlainUNet3DBC(nn.Module):
    """5-stage 3D PlainConvUNet (32->64->128->256->320) with Deep Supervision for 2-ch BC."""

    def __init__(self, widths=(32, 64, 128, 256, 320)):
        super().__init__()
        strides = [(1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)]
        self.enc = nn.ModuleList()
        in_c = 1
        for w, st in zip(widths, strides):
            self.enc.append(ConvBlock3D(in_c, w, stride=st))
            in_c = w

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.heads = nn.ModuleList()
        for i in range(len(widths) - 2, -1, -1):
            st = strides[i + 1]
            self.up.append(nn.ConvTranspose3d(widths[i + 1], widths[i], kernel_size=st, stride=st))
            self.dec.append(ConvBlock3D(widths[i] * 2, widths[i]))
            self.heads.append(nn.Conv3d(widths[i], 2, 1))

        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for hd in self.heads:
            nn.init.normal_(hd.weight, std=0.01)
            hd.bias.data.copy_(torch.tensor([-2.0, -2.5]))

    def forward(self, x):
        skips = []
        h = x
        for stage in self.enc:
            h = stage(h)
            skips.append(h)
        h = skips[-1]
        outs = []
        for idx, (u, d, hd) in enumerate(zip(self.up, self.dec, self.heads)):
            skip = skips[-(idx + 2)]
            h = d(torch.cat([u(h), skip], dim=1))
            outs.append(hd(h))
        # Reverse so outs[0] is full resolution, outs[-1] is coarsest
        return list(reversed(outs))


def compute_bc_targets_gpu(labels_zyx):
    """Exact 2-channel [foreground, 3D instance boundary + touch cleft] target on GPU."""
    fg = (labels_zyx > 0).float()
    lab_f = labels_zyx[None, None].float()
    mx = F.max_pool3d(lab_f, kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
    mn = -F.max_pool3d(-lab_f, kernel_size=(3, 3, 3), stride=1, padding=1)[0, 0]
    bd = (mx != mn).float()
    return torch.stack([fg, bd], dim=0)[None]  # [1, 2, D, H, W]


def bc_deep_supervision_loss(outs, target_full):
    weights = [0.5333, 0.2667, 0.1333, 0.0667]
    total = outs[0].new_tensor(0.0, dtype=torch.float32)
    with torch.autocast("cuda", enabled=False):
        for w, logit in zip(weights, outs):
            sh = logit.shape[-3:]
            if sh == target_full.shape[-3:]:
                tgt = target_full.float()
            else:
                fg_s = F.avg_pool3d(
                    target_full[:, 0:1],
                    kernel_size=tuple(a // b for a, b in zip(target_full.shape[-3:], sh)),
                    stride=tuple(a // b for a, b in zip(target_full.shape[-3:], sh)),
                )
                bd_s = F.max_pool3d(
                    target_full[:, 1:2],
                    kernel_size=tuple(a // b for a, b in zip(target_full.shape[-3:], sh)),
                    stride=tuple(a // b for a, b in zip(target_full.shape[-3:], sh)),
                )
                tgt = torch.cat([(fg_s >= 0.5).float(), bd_s], dim=1)
            log_f = logit.float()
            bce_fg = F.binary_cross_entropy_with_logits(log_f[:, 0], tgt[:, 0])
            bd_frac = tgt[:, 1].mean().clamp_min(1e-4)
            bd_pw = ((1.0 - bd_frac) / bd_frac).sqrt().clamp(1.0, 10.0)
            bce_bd = F.binary_cross_entropy_with_logits(log_f[:, 1], tgt[:, 1], pos_weight=bd_pw)
            prob = log_f.sigmoid()
            dice_fg = 1.0 - (2.0 * (prob[:, 0] * tgt[:, 0]).sum() + 1.0) / (prob[:, 0].sum() + tgt[:, 0].sum() + 1.0)
            dice_bd = 1.0 - (2.0 * (prob[:, 1] * tgt[:, 1]).sum() + 1.0) / (prob[:, 1].sum() + tgt[:, 1].sum() + 1.0)
            total = total + w * (bce_fg + dice_fg + bce_bd + dice_bd)
    return total


def decode_bc_watershed(p_fg, p_bd, thres1=0.85, thres2=0.50, thres3=0.55, seed_min=20, min_size=64):
    """PyTorch Connectomics / MitoEM 2.0 marker-controlled 3D BC watershed."""
    seed_mask = (p_fg > thres1) & (p_bd < thres2)
    fg_mask = p_fg > thres3
    markers, _ = cc_label(seed_mask)
    if markers.max() > 0:
        m_counts = np.bincount(markers.ravel())
        keep_m = m_counts >= seed_min
        keep_m[0] = False
        markers = (np.cumsum(keep_m, dtype=np.int32) * keep_m)[markers]
    if markers.max() == 0:
        seg, _ = cc_label(fg_mask)
    else:
        seg = watershed(-p_fg, markers=markers, mask=fg_mask)
    counts = np.bincount(seg.ravel())
    keep = counts >= min_size
    keep[0] = False
    return (np.cumsum(keep, dtype=np.int32) * keep)[seg]


def norm_tile(raw_gpu):
    std, mean = torch.std_mean(raw_gpu, correction=0)
    return ((raw_gpu - mean) / std.clamp_min(1e-6))[None, None]


@torch.no_grad()
def evaluate_bc_val(model, val_iter):
    model.eval()
    rows = []
    for _, raw, gt_np in val_iter:
        x = norm_tile(raw.cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = model(x)[0][0].float().sigmoid().cpu().numpy()
        pred = decode_bc_watershed(prob[0], prob[1])
        rows.append(instance_metrics(pred, gt_np))
    return aggregate(rows)


@torch.no_grad()
def score_bc_test128(model, test_source_dir: Path, run_dir: Path):
    """50% Z-overlap Hann-blended probability stitching + global 3D BC watershed on 128-slice Beta."""
    model.eval()
    rows = []
    tot_gt = tot_pred = tot_tp = tot_dup = tot_merge = tot_split = 0
    patch_z, step_z = ME2_PATCH[0], ME2_PATCH[0] // 2
    z_weight = np.hanning(patch_z + 2)[1:-1].astype(np.float32)[:, None, None]

    for idx in (1, 2, 3):
        case = f"me2-beta_test0{idx}"
        if (test_source_dir / "inputs" / case / "raw.npy").is_file():
            raw_128 = np.load(test_source_dir / "inputs" / case / "raw.npy", mmap_mode="r")
            gt_128 = np.load(test_source_dir / "evaluation" / case / "labels.npy", mmap_mode="r")
        else:
            raw_full = np.load(test_source_dir / f"{case}-raw.npy", mmap_mode="r")
            gt_full = np.load(test_source_dir / f"{case}-gt.npy", mmap_mode="r")
            sz = [(n - e) // 2 for n, e in zip(raw_full.shape, (128, 512, 512))]
            raw_128 = np.asarray(raw_full[sz[0]:sz[0] + 128, sz[1]:sz[1] + 512, sz[2]:sz[2] + 512])
            gt_128 = np.asarray(gt_full[sz[0]:sz[0] + 128, sz[1]:sz[1] + 512, sz[2]:sz[2] + 512])

        acc_prob = np.zeros((2, 128, 512, 512), dtype=np.float32)
        acc_w = np.zeros((1, 128, 512, 512), dtype=np.float32)
        starts = list(range(0, 128 - patch_z + 1, step_z))
        if starts[-1] != 128 - patch_z:
            starts.append(128 - patch_z)

        for z0 in starts:
            slab = torch.from_numpy(raw_128[z0:z0 + patch_z].astype(np.float32) / 255.0).cuda()
            x = norm_tile(slab)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # 4-way XY mirror TTA
                logits = model(x)[0].float()
                logits += model(x.flip(3))[0].float().flip(3)
                logits += model(x.flip(4))[0].float().flip(4)
                logits += model(x.flip((3, 4)))[0].float().flip((3, 4))
                p_slab = (logits[0] * 0.25).sigmoid().cpu().numpy()
            acc_prob[:, z0:z0 + patch_z] += p_slab * z_weight[None]
            acc_w[:, z0:z0 + patch_z] += z_weight[None]

        probs = acc_prob / np.maximum(acc_w, 1e-6)
        pred_128 = decode_bc_watershed(probs[0], probs[1])
        np.save(run_dir / f"{case}_pred128.npy", pred_128)

        area = np.bincount(gt_128.ravel(), minlength=int(gt_128.max()) + 1)
        gids = np.flatnonzero(area[1:]) + 1
        n_p = int(pred_128.max()) + 1
        hist = np.zeros((len(area), n_p), dtype=np.int64)
        for gy, pp in zip(gt_128, pred_128):
            hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)

        cols = [hist[:, j] for j in range(1, n_p) if hist[:, j].sum() > 0]
        counts = np.stack(cols, axis=1) if cols else np.empty((len(area), 0), np.int64)
        p_size = counts.sum(axis=0)
        t_size = area[gids, None]
        inter = counts[gids]
        iou = inter / np.maximum(t_size + p_size - inter, 1)
        good = iou >= 0.5
        benefit = good * (min(iou.shape) + 1 + iou) if iou.size else iou
        rr, cc = linear_sum_assignment(-benefit) if iou.size else ([], [])
        matched = [(r, c) for r, c in zip(rr, cc) if good[r, c]]
        matched_c = {c for _, c in matched}
        dup = sum(bool(good[:, j].any()) for j in range(counts.shape[1]) if j not in matched_c)
        sig = (inter > 0) & (inter >= 0.1 * p_size) & (inter >= 0.1 * t_size)
        merges = int(np.count_nonzero(sig.sum(axis=0) >= 2))
        splits = int(np.count_nonzero(sig.sum(axis=1) >= 2))
        n_gt, n_pred, tp = len(gids), counts.shape[1], len(matched)
        f1 = 2.0 * tp / max(n_gt + n_pred, 1)
        fg_inter = int(((pred_128 > 0) & (gt_128 > 0)).sum())
        fg_dice = 2.0 * fg_inter / max(int((pred_128 > 0).sum()) + int((gt_128 > 0).sum()), 1)
        row = {
            "case": case, "gt": n_gt, "pred": n_pred, "tp": tp,
            "fp": n_pred - tp, "fn": n_gt - tp, "f1": f1, "fg_dice": fg_dice,
            "duplicate_fp": dup, "merge_predictions": merges, "fragmented_or_duplicated_gt": splits,
        }
        rows.append(row)
        tot_gt += n_gt
        tot_pred += n_pred
        tot_tp += tp
        tot_dup += dup
        tot_merge += merges
        tot_split += splits

    combined_f1 = 2.0 * tot_tp / max(tot_gt + tot_pred, 1)
    res = {
        "per_case": rows,
        "combined": {
            "gt": tot_gt, "pred": tot_pred, "tp": tot_tp,
            "fp": tot_pred - tot_tp, "fn": tot_gt - tot_tp,
            "combined_f1": combined_f1,
            "mean_case_f1": float(np.mean([r["f1"] for r in rows])),
            "mean_fg_dice": float(np.mean([r["fg_dice"] for r in rows])),
            "duplicate_fp": tot_dup, "merge_predictions": tot_merge, "splits": tot_split,
        },
    }
    write_json(run_dir / "mitoem2_beta_test128.json", res)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026120109)
    p.add_argument("--me2-train-dir", type=Path, default=Path("/tmp/mitoem2-beta-train"))
    p.add_argument("--me2-test-dir", type=Path, default=Path("/tmp/mitoem2-complete-size-source"))
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    train_vols, val_vol = load_mitoem2_beta(args.me2_train_dir)
    plan = make_mitoem2_beta_plan(train_vols, args.epochs, seed=2026120109)
    dataset = MitoEM2BetaDataset(train_vols, plan)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=single, pin_memory=True)

    model = PlainUNet3DBC().cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5)
    total_steps = len(plan)
    best_f1, best_step = -1.0, 0
    t_run = time.monotonic()

    try:
        for step, (raw, labels, _) in enumerate(loader, 1):
            model.train()
            lr = 0.01 * ((1.0 - step / (total_steps + 1)) ** 0.9)
            for g in optimizer.param_groups:
                g["lr"] = lr

            x = norm_tile(raw.cuda(non_blocking=True))
            tgt = compute_bc_targets_gpu(labels.cuda(non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model(x)
                loss = bc_deep_supervision_loss(outs, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0, error_if_nonfinite=True)
            optimizer.step()
            append(args.run_dir / "train.jsonl", {"step": step, "loss": float(loss.detach())})

            if step in (168, 560, 1120, 1680) or step % (STEPS_PER_EPOCH * 5) == 0 or step == total_steps:
                met = evaluate_bc_val(model, mitoem2_beta_val_iter(val_vol))
                f1 = met["f1"]
                if f1 > best_f1:
                    best_f1, best_step = f1, step
                    torch.save({"model": model.state_dict(), "step": step, "metrics": met}, args.run_dir / "best.pt")
                print(json.dumps({
                    "step": step, "ep": round(step / STEPS_PER_EPOCH, 1),
                    "val_f1": round(f1, 4), "fg_dice": round(met["foreground_dice"], 4),
                    "counts": met["f1_counts"], "best_f1": round(best_f1, 4),
                    "elapsed_min": round((time.monotonic() - t_run) / 60.0, 2),
                }), flush=True)

        best_ckpt = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["model"], strict=True)
        res = score_bc_test128(model, args.me2_test_dir, args.run_dir)
        write_json(args.run_dir / "COMPLETE.json", {"best_step": best_step, "best_val_f1": best_f1, "test128": res["combined"]})
        print(json.dumps({"bc_test128": res}), flush=True)
    except BaseException:
        (args.run_dir / "FAILED.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
