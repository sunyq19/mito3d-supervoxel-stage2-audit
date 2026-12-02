"""Read-only diagnostic anatomy of 3D Query and Bottom-Up Mitochondria Segmentation.

Subcommands:
  1. flow: Measures 3-stage Foreground-to-Query voxel flow (GT fg & sem_fg -> All Raw Queries ->
           Score-Kept Queries -> Final Pred > 0) and exact object-level FN causes.
  2. beta128: Measures Beta 128-slice FN/FP anatomy, inter-instance contact-cleft geometry,
              contact-cleft bridge cut oracle, and split-location (seam vs cropped U-turn vs interior).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt, label as cc_label, maximum_filter, minimum_filter
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
_r50_dir = ROOT.parent / "mito_3d_r50_in_domain_20261120"
if not _r50_dir.is_dir():
    _r50_dir = ROOT.parent / "mito_3d_r50_baselines_20261120"
sys.path.insert(0, str(ROOT))
if str(_r50_dir) not in sys.path:
    sys.path.append(str(_r50_dir))
if str(ROOT.parent / "mito_object_aggregation_20261116") not in sys.path:
    sys.path.append(str(ROOT.parent / "mito_object_aggregation_20261116"))

from backbone import ResNetFPN  # noqa: E402
from model_v2 import DecoupledSegmenterV2  # noqa: E402
from train_v2 import (  # noqa: E402
    M2F_SCORE_THRESH,
    decode_m2f_volume,
    load_data,
    load_mitoem2_beta,
    load_mitoem_hr,
    mitoem2_beta_val_iter,
    mitoem_hr_val_iter,
    validation_data,
)


def _match_and_decompose_window(pred_np, gt_np, raw_union_np=None, kept_union_np=None, sem_fg_np=None):
    """Exact 1-to-1 IoU>=0.5 matching + voxel flow + mutually exclusive FN & FP decomposition."""
    gt_bin = gt_np > 0
    pred_bin = pred_np > 0
    gt_vox = int(gt_bin.sum())
    pred_vox = int(pred_bin.sum())
    final_hit_vox = int((gt_bin & pred_bin).sum())

    vox = {
        "gt_vox": gt_vox,
        "pred_vox": pred_vox,
        "final_hit_vox": final_hit_vox,
        "raw_union_hit_vox": int((gt_bin & raw_union_np).sum()) if raw_union_np is not None else None,
        "kept_union_hit_vox": int((gt_bin & kept_union_np).sum()) if kept_union_np is not None else None,
        "sem_fg_vox": int(sem_fg_np.sum()) if sem_fg_np is not None else None,
        "sem_gt_hit_vox": int((gt_bin & sem_fg_np).sum()) if sem_fg_np is not None else None,
        "sem_in_raw_vox": int((sem_fg_np & raw_union_np).sum()) if (sem_fg_np is not None and raw_union_np is not None) else None,
        "sem_in_kept_vox": int((sem_fg_np & kept_union_np).sum()) if (sem_fg_np is not None and kept_union_np is not None) else None,
        "sem_in_final_vox": int((sem_fg_np & pred_bin).sum()) if sem_fg_np is not None else None,
        "unclaimed_gt_vox_on_tp": 0,
        "unclaimed_gt_vox_on_fn": 0,
    }

    area = np.bincount(gt_np.ravel(), minlength=int(gt_np.max()) + 1)
    gids = np.flatnonzero(area[1:]) + 1
    n_p = int(pred_np.max()) + 1
    hist = np.zeros((len(area), n_p), dtype=np.int64)
    for gy, pp in zip(gt_np, pred_np):
        hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)

    pids = [j for j in range(1, n_p) if hist[:, j].sum() > 0]
    counts = np.stack([hist[:, j] for j in pids], axis=1) if pids else np.empty((len(area), 0), np.int64)
    p_size = counts.sum(axis=0)
    t_size = area[gids, None]
    inter = counts[gids] if len(gids) and counts.shape[1] else np.zeros((len(gids), counts.shape[1]), dtype=np.int64)
    iou = inter / np.maximum(t_size + p_size - inter, 1) if inter.size else np.zeros((len(gids), counts.shape[1]), dtype=np.float64)
    good = iou >= 0.5
    benefit = good * (min(iou.shape) + 1 + iou) if iou.size else iou
    rr, cc = linear_sum_assignment(-benefit) if iou.size else ([], [])
    matched_r = {r for r, c in zip(rr, cc) if good[r, c]}
    matched_c = {c for r, c in zip(rr, cc) if good[r, c]}

    sig = (inter > 0) & (inter >= 0.1 * p_size) & (inter >= 0.1 * t_size) if inter.size else np.zeros_like(inter, dtype=bool)
    pred_is_merge = sig.sum(axis=0) >= 2 if inter.size else np.zeros(counts.shape[1], dtype=bool)
    gt_is_split = sig.sum(axis=1) >= 2 if inter.size else np.zeros(len(gids), dtype=bool)

    fn_buckets = {
        "total_fn": 0,
        "unclaimed_never_in_raw": 0,
        "unclaimed_killed_by_score_or_filter": 0,
        "unclaimed_final_lt50": 0,
        "unclaimed_but_sem_ge50": 0,
        "claimed_merged": 0,
        "claimed_split": 0,
        "claimed_bg_bleed_or_partial": 0,
    }
    fp_buckets = {
        "total_fp": 0,
        "pure_bg_lt10_gt": 0,
        "merge_pred": 0,
        "split_piece": 0,
        "single_gt_low_iou": 0,
    }

    for r, gid in enumerate(gids):
        gt_mask = gt_np == gid
        g_vol = int(area[gid])
        cov_final = float((gt_mask & pred_bin).sum() / max(g_vol, 1))
        uncl = int((gt_mask & (~pred_bin)).sum())
        if r in matched_r:
            vox["unclaimed_gt_vox_on_tp"] += uncl
            continue
        vox["unclaimed_gt_vox_on_fn"] += uncl
        fn_buckets["total_fn"] += 1

        if cov_final < 0.50:
            fn_buckets["unclaimed_final_lt50"] += 1
            if sem_fg_np is not None and float((gt_mask & sem_fg_np).sum() / max(g_vol, 1)) >= 0.50:
                fn_buckets["unclaimed_but_sem_ge50"] += 1
            if raw_union_np is not None:
                cov_raw = float((gt_mask & raw_union_np).sum() / max(g_vol, 1))
                if cov_raw < 0.50:
                    fn_buckets["unclaimed_never_in_raw"] += 1
                else:
                    fn_buckets["unclaimed_killed_by_score_or_filter"] += 1
        else:
            # Foreground IS covered >=50% by final pred > 0, yet failed IoU>=0.50!
            row_inter = inter[r] if inter.shape[1] > 0 else np.array([])
            best_c = int(np.argmax(row_inter)) if len(row_inter) else -1
            if best_c >= 0 and pred_is_merge[best_c]:
                fn_buckets["claimed_merged"] += 1
            elif gt_is_split[r] or (best_c >= 0 and row_inter[best_c] / max(g_vol, 1) < 0.50):
                fn_buckets["claimed_split"] += 1
            else:
                fn_buckets["claimed_bg_bleed_or_partial"] += 1

    for c in range(counts.shape[1]):
        if c in matched_c:
            continue
        fp_buckets["total_fp"] += 1
        gt_ov = float(inter[:, c].sum() / max(p_size[c], 1)) if len(gids) else 0.0
        if gt_ov < 0.10:
            fp_buckets["pure_bg_lt10_gt"] += 1
        elif pred_is_merge[c]:
            fp_buckets["merge_pred"] += 1
        else:
            sig_g = np.flatnonzero(sig[:, c]) if len(gids) else np.array([])
            if len(sig_g) == 1 and gt_is_split[sig_g[0]]:
                fp_buckets["split_piece"] += 1
            else:
                fp_buckets["single_gt_low_iou"] += 1

    return {
        "gt": len(gids),
        "pred": counts.shape[1],
        "tp": len(matched_r),
        "fp": counts.shape[1] - len(matched_r),
        "fn": len(gids) - len(matched_r),
        "merges": int(pred_is_merge.sum()),
        "splits": int(gt_is_split.sum()),
        "vox": vox,
        "fn_buckets": fn_buckets,
        "fp_buckets": fp_buckets,
    }


def _aggregate_flow_rows(rows):
    gt = sum(r["gt"] for r in rows)
    pred = sum(r["pred"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    f1 = 2.0 * tp / max(gt + pred, 1)
    v_keys = list(rows[0]["vox"].keys())
    vox = {}
    for k in v_keys:
        vals = [r["vox"][k] for r in rows if r["vox"][k] is not None]
        vox[k] = sum(vals) if vals else None
    fn_b = {k: sum(r["fn_buckets"][k] for r in rows) for k in rows[0]["fn_buckets"]}
    fp_b = {k: sum(r["fp_buckets"][k] for r in rows) for k in rows[0]["fp_buckets"]}

    gt_v = max(vox["gt_vox"], 1)
    pred_v = max(vox["pred_vox"], 1)
    ratios = {
        "final_fg_dice": 2.0 * vox["final_hit_vox"] / max(vox["gt_vox"] + vox["pred_vox"], 1),
        "gt_in_raw_queries_pct": 100.0 * vox["raw_union_hit_vox"] / gt_v if vox["raw_union_hit_vox"] is not None else None,
        "gt_in_kept_queries_pct": 100.0 * vox["kept_union_hit_vox"] / gt_v if vox["kept_union_hit_vox"] is not None else None,
        "gt_in_final_pred_pct": 100.0 * vox["final_hit_vox"] / gt_v,
        "final_pred_precision_pct": 100.0 * vox["final_hit_vox"] / pred_v,
        "unclaimed_gt_on_tp_share_pct": 100.0 * vox["unclaimed_gt_vox_on_tp"] / max(vox["gt_vox"] - vox["final_hit_vox"], 1),
        "unclaimed_gt_on_fn_share_pct": 100.0 * vox["unclaimed_gt_vox_on_fn"] / max(vox["gt_vox"] - vox["final_hit_vox"], 1),
    }
    if vox["sem_fg_vox"] is not None:
        sv = max(vox["sem_fg_vox"], 1)
        ratios["sem_fg_dice"] = 2.0 * vox["sem_gt_hit_vox"] / max(vox["gt_vox"] + vox["sem_fg_vox"], 1)
        ratios["sem_gt_recall_pct"] = 100.0 * vox["sem_gt_hit_vox"] / gt_v
        ratios["own_sem_in_raw_queries_pct"] = 100.0 * vox["sem_in_raw_vox"] / sv if vox["sem_in_raw_vox"] is not None else None
        ratios["own_sem_in_kept_queries_pct"] = 100.0 * vox["sem_in_kept_vox"] / sv if vox["sem_in_kept_vox"] is not None else None
        ratios["own_sem_in_final_pred_pct"] = 100.0 * vox["sem_in_final_vox"] / sv

    return {
        "gt": gt, "pred": pred, "tp": tp, "fp": pred - tp, "fn": gt - tp, "f1": f1,
        "merges": sum(r["merges"] for r in rows),
        "splits": sum(r["splits"] for r in rows),
        "ratios": {k: (round(v, 3) if v is not None else None) for k, v in ratios.items()},
        "fn_buckets": fn_b,
        "fp_buckets": fp_b,
    }


@torch.no_grad()
def eval_v2_flow(ckpt_path: Path, arm: str, dataset: str, me2_train_dir: Path, score_thresh: float = M2F_SCORE_THRESH):
    spacing = (40.0, 8.0, 8.0) if dataset == "in_domain" else ((30.0, 8.0, 8.0) if dataset == "mitoem_hr" else (16.0, 16.0, 16.0))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DecoupledSegmenterV2(ResNetFPN(), arm=arm, spacing_zyx_nm=spacing).cuda()
    sd = dict(ckpt["model"])
    if model.decoupled and "head.orth_steps" not in sd:
        sd["head.orth_steps"] = torch.tensor(56, dtype=torch.long)
    model.load_state_dict(sd, strict=True)
    model.eval()

    if dataset == "in_domain":
        _, val_recs, data = load_data()
        stream = list(validation_data(val_recs, data))
    elif dataset == "mitoem_hr":
        _, val_vols = load_mitoem_hr()
        stream = list(mitoem_hr_val_iter(val_vols))
    else:
        _, val_vol = load_mitoem2_beta(me2_train_dir)
        stream = list(mitoem2_beta_val_iter(val_vol, patch_zyx=(16, 512, 512)))

    rows = []
    for _, raw, gt_np in stream:
        d, h, w = gt_np.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, out = model(raw.cuda(), target=None, predict=True, criterion_fn=None)
        scores = out["scores"]
        masks = out["masks"]
        sem_fg_l = out.get("sem_fg_logit", None)

        kept_mask = scores > score_thresh
        raw_u = np.zeros((d, h, w), dtype=bool)
        kept_u = np.zeros((d, h, w), dtype=bool)
        sem_u = np.zeros((d, h, w), dtype=bool) if sem_fg_l is not None else None

        for z in range(d):
            pz = F.interpolate(masks[:, z, None].float(), (h, w), mode="bilinear", align_corners=False)[:, 0].sigmoid()
            bz = pz >= 0.5
            raw_u[z] = bz.any(dim=0).cpu().numpy()
            if kept_mask.any():
                kept_u[z] = bz[kept_mask].any(dim=0).cpu().numpy()
            if sem_fg_l is not None:
                sp = F.interpolate(sem_fg_l[z, None, None].float(), (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid()
                sem_u[z] = (sp >= 0.5).cpu().numpy()

        pred_np, _ = decode_m2f_volume(out, (d, h, w), score_thresh=score_thresh)
        rows.append(_match_and_decompose_window(pred_np, gt_np, raw_u, kept_u, sem_u))

    return _aggregate_flow_rows(rows)


@torch.no_grad()
def eval_focus_flow(ckpt_path: Path, dataset: str, me2_train_dir: Path, focus_root: Path):
    sys.path.insert(0, str(focus_root / "code"))
    from common import native_prediction
    from focus_baseline import Baseline

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Baseline().cuda()
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    if dataset == "in_domain":
        _, val_recs, data = load_data()
        stream = list(validation_data(val_recs, data))
    elif dataset == "mitoem_hr":
        _, val_vols = load_mitoem_hr()
        stream = list(mitoem_hr_val_iter(val_vols))
    else:
        _, val_vol = load_mitoem2_beta(me2_train_dir)
        stream = list(mitoem2_beta_val_iter(val_vol, patch_zyx=(16, 512, 512)))

    rows = []
    for _, raw, gt_np in stream:
        d, h, w = gt_np.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, classes, masks = model(raw.cuda())
        # classes: [Q, 2], masks: [Q, D_m, H_m, W_m] (already squeezed!)
        cls_t = classes[0] if classes.ndim == 3 else classes
        m_logits = masks[0].float() if masks.ndim == 5 else masks.float()
        probs_cls = cls_t.float().softmax(-1)[:, 0]
        kept_idx = probs_cls > 0.5
        if m_logits.shape[1] != d:
            m_logits = F.interpolate(m_logits[None], size=(d, *m_logits.shape[-2:]), mode="trilinear", align_corners=False)[0]
        raw_u = np.zeros((d, h, w), dtype=bool)
        kept_u = np.zeros((d, h, w), dtype=bool)
        for z in range(d):
            pz = F.interpolate(m_logits[:, z, None], (h, w), mode="bilinear", align_corners=False)[:, 0].sigmoid()
            bz = pz >= 0.5
            raw_u[z] = bz.any(dim=0).cpu().numpy()
            if kept_idx.any():
                kept_u[z] = bz[kept_idx].any(dim=0).cpu().numpy()
        pred_np = native_prediction(classes, masks).astype(np.int32)
        rows.append(_match_and_decompose_window(pred_np, gt_np, raw_u, kept_u, None))

    return _aggregate_flow_rows(rows)


def analyze_beta128_method(method_name: str, pred_paths: dict, gt_vols: dict):
    """Exact FN/FP decomposition, contact-cleft bridge cut test, and split-location anatomy on Beta 128-slice."""
    seam_zs = set(range(4, 128, 8))  # 16-slice step-8 midpoint seams: 4, 12, 20, ..., 116
    window_rows = []
    merge_details = []
    split_details = []
    gt_contact_stats = {"total_gt": 0, "gt_touch_2vox": 0, "gt_touch_4vox": 0, "gt_fg_vox": 0, "cleft2_vox": 0, "cleft4_vox": 0}
    oracle_cut_rows = []

    for case in ("me2-beta_test01", "me2-beta_test02", "me2-beta_test03"):
        gt_np = np.asarray(gt_vols[case], dtype=np.int32)
        pred_np = np.asarray(np.load(pred_paths[case]), dtype=np.int32)
        base = _match_and_decompose_window(pred_np, gt_np)
        window_rows.append(base)

        # Compute GT inter-instance contact bands (<=2 vox = 32nm, <=4 vox = 64nm)
        # Fast morphological test on integer labels:
        big = int(gt_np.max()) + 100
        pos_or_big = np.where(gt_np > 0, gt_np, big)
        cleft2 = (maximum_filter(gt_np, size=5) > 0) & (minimum_filter(pos_or_big, size=5) < big) & (
            maximum_filter(gt_np, size=5) != minimum_filter(pos_or_big, size=5)
        )
        cleft4 = (maximum_filter(gt_np, size=9) > 0) & (minimum_filter(pos_or_big, size=9) < big) & (
            maximum_filter(gt_np, size=9) != minimum_filter(pos_or_big, size=9)
        )
        gt_bin = gt_np > 0
        gt_contact_stats["gt_fg_vox"] += int(gt_bin.sum())
        gt_contact_stats["cleft2_vox"] += int((cleft2 & gt_bin).sum())
        gt_contact_stats["cleft4_vox"] += int((cleft4 & gt_bin).sum())

        area = np.bincount(gt_np.ravel(), minlength=int(gt_np.max()) + 1)
        gids = np.flatnonzero(area[1:]) + 1
        gt_contact_stats["total_gt"] += len(gids)
        touch2_ids = set(np.unique(gt_np[cleft2 & gt_bin]).tolist())
        touch4_ids = set(np.unique(gt_np[cleft4 & gt_bin]).tolist())
        gt_contact_stats["gt_touch_2vox"] += sum(int(g in touch2_ids) for g in gids)
        gt_contact_stats["gt_touch_4vox"] += sum(int(g in touch4_ids) for g in gids)

        # Contingency table for exact merge & split inspection
        n_p = int(pred_np.max()) + 1
        hist = np.zeros((len(area), n_p), dtype=np.int64)
        for gy, pp in zip(gt_np, pred_np):
            hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)
        pids = [j for j in range(1, n_p) if hist[:, j].sum() > 0]
        counts = np.stack([hist[:, j] for j in pids], axis=1) if pids else np.empty((len(area), 0), np.int64)
        p_size = counts.sum(axis=0)
        t_size = area[gids, None]
        inter = counts[gids]
        sig = (inter > 0) & (inter >= 0.1 * p_size) & (inter >= 0.1 * t_size)

        # 1. Inspect every merge prediction + oracle contact-cleft cut!
        pred_cut = pred_np.copy()
        next_new_id = int(pred_cut.max()) + 1
        for c_idx, pid in enumerate(pids):
            merged_rs = np.flatnonzero(sig[:, c_idx])
            if len(merged_rs) < 2:
                continue
            merged_gids = [int(gids[r]) for r in merged_rs]
            pm = pred_np == pid
            # Measure min physical distance between top-2 merged GTs
            top2_r = merged_rs[np.argsort(-inter[merged_rs, c_idx])[:2]]
            g1, g2 = int(gids[top2_r[0]]), int(gids[top2_r[1]])
            # Bounding box crop around union of g1, g2 for fast exact EDT
            u12 = (gt_np == g1) | (gt_np == g2)
            zz, yy, xx = np.nonzero(u12)
            sl = np.s_[max(0, zz.min() - 2):zz.max() + 3, max(0, yy.min() - 2):yy.max() + 3, max(0, xx.min() - 2):xx.max() + 3]
            d1 = distance_transform_edt(gt_np[sl] != g1)
            min_dist_vox = float(d1[gt_np[sl] == g2].min())

            # Bridge cut test: delete ONLY predicted voxels in cleft2 inside this merged pred!
            cut_vox = int((pm & cleft2).sum())
            pm_cut = pm & (~cleft2)
            cc_map, n_cc = cc_label(pm_cut)
            # Check if g1 and g2 now sit in DIFFERENT connected components!
            cc_g1 = cc_map[gt_np == g1]
            cc_g1 = cc_g1[cc_g1 > 0]
            cc_g2 = cc_map[gt_np == g2]
            cc_g2 = cc_g2[cc_g2 > 0]
            separated_by_cleft2 = False
            if len(cc_g1) and len(cc_g2):
                dom1 = int(np.bincount(cc_g1).argmax())
                dom2 = int(np.bincount(cc_g2).argmax())
                separated_by_cleft2 = (dom1 != dom2)
                if separated_by_cleft2:
                    # Apply clean relabeling to pred_cut for oracle F1 test
                    pred_cut[pm] = 0
                    for cid in range(1, n_cc + 1):
                        cm = cc_map == cid
                        if int(cm.sum()) >= 64:
                            pred_cut[cm] = next_new_id
                            next_new_id += 1

            merge_details.append({
                "case": case, "pid": pid, "merged_gids": merged_gids,
                "min_dist_vox": round(min_dist_vox, 2),
                "min_dist_nm": round(min_dist_vox * 16.0, 1),
                "cleft2_cut_vox": cut_vox,
                "pred_vox": int(pm.sum()),
                "separated_by_cleft2": separated_by_cleft2,
            })

        oracle_cut_rows.append(_match_and_decompose_window(pred_cut, gt_np))

        # 2. Inspect every split GT!
        for r_idx, gid in enumerate(gids):
            split_cs = np.flatnonzero(sig[r_idx, :])
            if len(split_cs) < 2:
                continue
            gt_m = gt_np == gid
            _, n_gt_cc = cc_label(gt_m, structure=np.ones((3, 3, 3), dtype=int))
            top2_c = split_cs[np.argsort(-inter[r_idx, split_cs])[:2]]
            p1, p2 = int(pids[top2_c[0]]), int(pids[top2_c[1]])
            # Find Z ranges of the two pieces inside gt_m
            z1 = np.flatnonzero((gt_m & (pred_np == p1)).any((1, 2)))
            z2 = np.flatnonzero((gt_m & (pred_np == p2)).any((1, 2)))
            # Check if transition between p1 and p2 occurs right at a 16-slice seam (z % 8 == 4 +/- 1)
            z_low_end = min(int(z1.max()), int(z2.max()))
            z_hi_start = max(int(z1.min()), int(z2.min()))
            z_overlap = int(z_low_end - z_hi_start)
            boundary_zs = []
            for z in range(127):
                a1 = (gt_m[z] & (pred_np[z] == p1)).sum()
                b1 = (gt_m[z + 1] & (pred_np[z + 1] == p2)).sum()
                a2 = (gt_m[z] & (pred_np[z] == p2)).sum()
                b2 = (gt_m[z + 1] & (pred_np[z + 1] == p1)).sum()
                if (a1 > 0 and b1 > 0 and (gt_m[z] & (pred_np[z] == p2)).sum() == 0) or (
                    a2 > 0 and b2 > 0 and (gt_m[z] & (pred_np[z] == p1)).sum() == 0
                ):
                    boundary_zs.append(z + 1)
            at_seam = any(any(abs(bz - sz) <= 1 for sz in seam_zs) for bz in boundary_zs) or (
                abs(z_low_end - z_hi_start) <= 2 and any(abs(z_hi_start - sz) <= 1 or abs(z_low_end - sz) <= 1 for sz in seam_zs)
            )
            if n_gt_cc >= 2:
                # Check if p1 and p2 sit mainly on different disconnected GT components
                gt_cc, _ = cc_label(gt_m, structure=np.ones((3, 3, 3), dtype=int))
                c1 = gt_cc[gt_m & (pred_np == p1)]
                c2 = gt_cc[gt_m & (pred_np == p2)]
                diff_gt_cc = int(np.bincount(c1).argmax()) != int(np.bincount(c2).argmax())
            else:
                diff_gt_cc = False

            split_cat = "cropped_disconnected_gt" if diff_gt_cc else ("at_16slice_seam" if at_seam else "interior_or_xy_split")
            split_details.append({
                "case": case, "gid": int(gid), "n_gt_cc": int(n_gt_cc),
                "p1": p1, "p2": p2, "z1_range": [int(z1.min()), int(z1.max())],
                "z2_range": [int(z2.min()), int(z2.max())],
                "z_overlap": z_overlap, "category": split_cat,
            })

    agg = _aggregate_flow_rows(window_rows)
    agg_cut = _aggregate_flow_rows(oracle_cut_rows)

    merge_summary = {
        "total_merges": len(merge_details),
        "dist_le_2vox_32nm": sum(m["min_dist_vox"] <= 2.01 for m in merge_details),
        "dist_2_to_4vox_64nm": sum(2.01 < m["min_dist_vox"] <= 4.01 for m in merge_details),
        "dist_gt_4vox_64nm": sum(m["min_dist_vox"] > 4.01 for m in merge_details),
        "separated_by_cleft2_cut": sum(m["separated_by_cleft2"] for m in merge_details),
        "oracle_cleft2_cut_f1": round(agg_cut["f1"], 4),
        "oracle_cleft2_cut_tp_fp_fn": [agg_cut["tp"], agg_cut["fp"], agg_cut["fn"]],
        "oracle_cleft2_cut_merges_left": agg_cut["merges"],
    }
    split_summary = {
        "total_splits": len(split_details),
        "at_16slice_seam": sum(s["category"] == "at_16slice_seam" for s in split_details),
        "cropped_disconnected_gt": sum(s["category"] == "cropped_disconnected_gt" for s in split_details),
        "interior_or_xy_split": sum(s["category"] == "interior_or_xy_split" for s in split_details),
    }

    return {
        "method": method_name,
        "summary": agg,
        "gt_contact_geometry": {
            **gt_contact_stats,
            "pct_gt_touching_32nm": round(100.0 * gt_contact_stats["gt_touch_2vox"] / max(gt_contact_stats["total_gt"], 1), 2),
            "pct_gt_touching_64nm": round(100.0 * gt_contact_stats["gt_touch_4vox"] / max(gt_contact_stats["total_gt"], 1), 2),
            "pct_fg_vox_in_cleft2_32nm": round(100.0 * gt_contact_stats["cleft2_vox"] / max(gt_contact_stats["gt_fg_vox"], 1), 3),
            "pct_fg_vox_in_cleft4_64nm": round(100.0 * gt_contact_stats["cleft4_vox"] / max(gt_contact_stats["gt_fg_vox"], 1), 3),
        },
        "merge_anatomy": merge_summary,
        "split_anatomy": split_summary,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("flow_remote", "flow_local", "beta128_remote", "beta128_local"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    res = {}
    if args.mode == "flow_remote":
        base = Path("/mnt/sda/yaqi/mito_3d_decoupled_query_20261201")
        me2_tr = base / "me2_beta_train"
        focus_root = Path("/mnt/sda/yaqi/mito_literature_baselines_20261117")
        jobs = [
            ("in_domain_clean", "v2", base / "v2_in_domain_clean_s09/best.pt", "clean_query", "in_domain", M2F_SCORE_THRESH),
            ("in_domain_decoupled", "v2", base / "v21_in_domain_decoupled_matched/best.pt", "decoupled_query", "in_domain", M2F_SCORE_THRESH),
            ("in_domain_focus", "focus", focus_root / "focus_pretrained_40ep_20261117/best.pt", None, "in_domain", 0.5),
            ("mitoem_hr_clean", "v2", base / "v2_mitoem_hr_clean_8ep/best.pt", "clean_query", "mitoem_hr", M2F_SCORE_THRESH),
            ("mitoem_hr_joint", "v2", base / "v21_mitoem_hr_joint_naive_8ep/best.pt", "joint_naive", "mitoem_hr", M2F_SCORE_THRESH),
            ("mitoem_hr_decoupled", "v2", base / "v21_mitoem_hr_decoupled_8ep/best.pt", "decoupled_query", "mitoem_hr", M2F_SCORE_THRESH),
            ("mitoem_hr_focus", "focus", Path("/mnt/sda/yaqi/semantic_instance_study_20261124/public_mitoem_v1/query_focus_8ep/best.pt"), None, "mitoem_hr", 0.5),
            ("beta16_val_joint", "v2", base / "v21_me2_beta16_joint_naive_matched/best.pt", "joint_naive", "mitoem2_beta", M2F_SCORE_THRESH),
            ("beta16_val_decoupled", "v2", base / "v21_me2_beta16_decoupled_query_matched/best.pt", "decoupled_query", "mitoem2_beta", M2F_SCORE_THRESH),
            ("beta16_val_focus", "focus", base / "focus_beta16_matched/best.pt", None, "mitoem2_beta", 0.5),
        ]
        for name, kind, ckpt, arm, ds, th in jobs:
            if not ckpt.is_file():
                print(f"SKIP missing {name}: {ckpt}", flush=True)
                continue
            print(f"Running flow: {name} ...", flush=True)
            if kind == "v2":
                res[name] = eval_v2_flow(ckpt, arm, ds, me2_tr, score_thresh=th)
            else:
                res[name] = eval_focus_flow(ckpt, ds, me2_tr, focus_root)
            print(json.dumps({name: res[name]}), flush=True)

    elif args.mode == "flow_local":
        ckpt = Path("/tmp/v21_me2_beta16_clean/best.pt")
        res["beta16_val_clean"] = eval_v2_flow(ckpt, "clean_query", "mitoem2_beta", Path("/tmp/mitoem2-beta-train"), score_thresh=0.38)
        print(json.dumps(res, indent=2), flush=True)

    elif args.mode == "beta128_remote":
        c128 = Path("/mnt/sda/yaqi/mitoem2_identity_20261201/complete128")
        gt_vols = {f"me2-beta_test0{i}": np.load(c128 / f"evaluation/me2-beta_test0{i}/labels.npy") for i in (1, 2, 3)}
        base = Path("/mnt/sda/yaqi/mito_3d_decoupled_query_20261201")
        methods = {
            "focus16": {f"me2-beta_test0{i}": base / f"focus_beta16_matched/me2-beta_test0{i}_pred128.npy" for i in (1, 2, 3)},
            "joint16": {f"me2-beta_test0{i}": base / f"v21_me2_beta16_joint_naive_matched/me2-beta_test0{i}_pred128.npy" for i in (1, 2, 3)},
            "decoupled16": {f"me2-beta_test0{i}": base / f"v21_me2_beta16_decoupled_query_matched/me2-beta_test0{i}_pred128.npy" for i in (1, 2, 3)},
            "official_apg": {f"me2-beta_test0{i}": c128 / f"predictions/me2-beta_test0{i}/official_apg.npy" for i in (1, 2, 3)},
            "official_ais": {f"me2-beta_test0{i}": c128 / f"predictions/me2-beta_test0{i}/official_ais.npy" for i in (1, 2, 3)},
        }
        for mname, paths in methods.items():
            print(f"Analyzing Beta 128-slice: {mname} ...", flush=True)
            res[mname] = analyze_beta128_method(mname, paths, gt_vols)
            print(json.dumps({mname: res[mname]}), flush=True)

    elif args.mode == "beta128_local":
        src = Path("/tmp/mitoem2-complete-size-source")
        gt_vols = {}
        for i in (1, 2, 3):
            case = f"me2-beta_test0{i}"
            g_full = np.load(src / f"{case}-gt.npy", mmap_mode="r")
            sz = [(n - e) // 2 for n, e in zip(g_full.shape, (128, 512, 512))]
            gt_vols[case] = np.asarray(g_full[sz[0]:sz[0] + 128, sz[1]:sz[1] + 512, sz[2]:sz[2] + 512])
        methods = {
            "clean16": {f"me2-beta_test0{i}": Path(f"/tmp/v21_me2_beta16_clean/me2-beta_test0{i}_pred128.npy") for i in (1, 2, 3)},
            "unet_bc": {f"me2-beta_test0{i}": Path(f"/tmp/me2_beta_unet_bc_s09/me2-beta_test0{i}_pred128.npy") for i in (1, 2, 3)},
        }
        for mname, paths in methods.items():
            print(f"Analyzing Beta 128-slice local: {mname} ...", flush=True)
            res[mname] = analyze_beta128_method(mname, paths, gt_vols)
            print(json.dumps({mname: res[mname]}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
