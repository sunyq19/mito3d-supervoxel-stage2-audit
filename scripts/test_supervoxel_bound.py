"""15-minute falsification test for Whole-Volume 3D Supervoxel-Graph Query paradigm.

Uses the ALREADY-TRAINED PlainUNet3DBC checkpoint (/tmp/me2_beta_unet_bc_s09/best.pt) with
zero retraining to measure on MitoEM 2.0 Beta 128-slice (me2-beta_test01..03, 193 GTs):
  1. Number of 3D supervoxel tokens per 128x512x512 volume
  2. Supervoxel purity (how close to 0 merges before Stage-2 grouping)
  3. Foreground Dice / Recall preserved by the supervoxel partition
  4. Exact Oracle Grouping Upper Bound (both WITH and WITHOUT background supervoxel filtering)
  5. Direct 3D RAG 1-hop connectivity of same-GT supervoxels
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label, maximum_filter
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import watershed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_me2_bc import ME2_PATCH, PlainUNet3DBC, norm_tile  # noqa: E402


def truth_score(pred, gt):
    area = np.bincount(gt.ravel(), minlength=int(gt.max()) + 1)
    gids = np.flatnonzero(area[1:]) + 1
    n_p = int(pred.max()) + 1
    hist = np.zeros((len(area), n_p), dtype=np.int64)
    for gy, pp in zip(gt, pred):
        hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)
    cols = [hist[:, j] for j in range(1, n_p) if hist[:, j].sum() > 0]
    counts = np.stack(cols, axis=1) if cols else np.empty((len(area), 0), np.int64)
    p_size = counts.sum(axis=0)
    t_size = area[gids, None]
    inter = counts[gids] if len(gids) and counts.shape[1] else np.zeros((len(gids), counts.shape[1]), dtype=np.int64)
    iou = inter / np.maximum(t_size + p_size - inter, 1) if inter.size else np.zeros((len(gids), counts.shape[1]))
    good = iou >= 0.5
    benefit = good * (min(iou.shape) + 1 + iou) if iou.size else iou
    rr, cc = linear_sum_assignment(-benefit) if iou.size else ([], [])
    matched = [(r, c) for r, c in zip(rr, cc) if good[r, c]]
    sig = (inter > 0) & (inter >= 0.1 * p_size) & (inter >= 0.1 * t_size) if inter.size else np.zeros_like(inter, dtype=bool)
    merges = int(np.count_nonzero(sig.sum(axis=0) >= 2)) if inter.size else 0
    splits = int(np.count_nonzero(sig.sum(axis=1) >= 2)) if inter.size else 0
    return {
        "gt": len(gids), "pred": counts.shape[1], "tp": len(matched),
        "fp": counts.shape[1] - len(matched), "fn": len(gids) - len(matched),
        "merges": merges, "splits": splits,
    }


def evaluate_supervoxel_partition(sv, gt):
    """Measure purity, token count, raw F1, oracle grouping upper bounds, and RAG connectivity."""
    n_sv = int(sv.max())
    gt_bin = gt > 0
    sv_bin = sv > 0
    fg_inter = int((gt_bin & sv_bin).sum())
    fg_dice = 2.0 * fg_inter / max(int(gt_bin.sum() + sv_bin.sum()), 1)
    fg_rec = fg_inter / max(int(gt_bin.sum()), 1)

    area_gt = np.bincount(gt.ravel(), minlength=int(gt.max()) + 1)
    n_p = n_sv + 1
    hist = np.zeros((len(area_gt), n_p), dtype=np.int64)
    for gy, pp in zip(gt, sv):
        hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)

    sv_sizes = hist.sum(axis=0)
    # Voxel purity of foreground supervoxels (majority label / total voxels, including bg)
    maj_gt_all = hist.argmax(axis=0)
    maj_pos_gt = hist[1:].argmax(axis=0) + 1 if len(area_gt) > 1 else np.zeros(n_p, dtype=np.int64)
    maj_pos_cnt = hist[1:].max(axis=0) if len(area_gt) > 1 else np.zeros(n_p, dtype=np.int64)

    # Pure-foreground purity (among GT-overlapping voxels of each SV, what fraction belongs to its majority GT)
    pos_sum = hist[1:].sum(axis=0)
    fg_sv_mask = pos_sum > 0
    voxel_purity_on_gt = float(maj_pos_cnt[fg_sv_mask].sum() / max(int(pos_sum[fg_sv_mask].sum()), 1))
    bg_sv_count = int(np.sum((sv_sizes[1:] > 0) & (maj_gt_all[1:] == 0)))

    # 1. Raw ungrouped supervoxel score
    raw_sc = truth_score(sv, gt)

    # 2. Oracle grouping WITH bg-SV filtering (every SV assigned to its majority label including 0)
    lut_with_bg = np.zeros(n_p, dtype=np.int32)
    lut_with_bg[1:] = maj_gt_all[1:]
    pred_oracle_bg = lut_with_bg[sv]
    or_bg = truth_score(pred_oracle_bg, gt)

    # 3. Oracle grouping WITHOUT bg-SV filtering (majority-GT SVs grouped by GT, majority-bg SVs kept as separate FPs)
    lut_no_bg = np.zeros(n_p, dtype=np.int32)
    next_id = int(gt.max()) + 1
    for sid in range(1, n_p):
        if sv_sizes[sid] == 0:
            continue
        if maj_gt_all[sid] > 0:
            lut_no_bg[sid] = maj_gt_all[sid]
        else:
            lut_no_bg[sid] = next_id
            next_id += 1
    pred_oracle_nobg = lut_no_bg[sv]
    or_nobg = truth_score(pred_oracle_nobg, gt)

    # 4. 1-hop 3D RAG connectivity among same-GT supervoxels (6-connected touching SVs)
    adj = {}
    for axis in (0, 1, 2):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[axis] = slice(0, -1)
        sl_b[axis] = slice(1, None)
        a = sv[tuple(sl_a)]
        b = sv[tuple(sl_b)]
        diff = (a > 0) & (b > 0) & (a != b)
        if diff.any():
            pa = a[diff]
            pb = b[diff]
            pairs = np.unique(np.stack([np.minimum(pa, pb), np.maximum(pa, pb)], axis=1), axis=0)
            for u, v in pairs:
                u, v = int(u), int(v)
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)

    # Group majority-GT supervoxels ONLY along 1-hop touching RAG edges (no teleporting across gaps!)
    rag_lut = np.zeros(n_p, dtype=np.int32)
    visited = set()
    cur_gid = 1
    multi_sv_gts = 0
    rag_connected_multi_sv_gts = 0
    gt_to_svs = {}
    for sid in range(1, n_p):
        g = int(maj_gt_all[sid])
        if g > 0:
            gt_to_svs.setdefault(g, []).append(sid)

    for g, sids in gt_to_svs.items():
        if len(sids) >= 2:
            multi_sv_gts += 1
        s_set = set(sids)
        n_comp = 0
        for s0 in sids:
            if s0 in visited:
                continue
            n_comp += 1
            stack = [s0]
            visited.add(s0)
            while stack:
                u = stack.pop()
                rag_lut[u] = cur_gid
                for nb in adj.get(u, ()):
                    if nb in s_set and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            cur_gid += 1
        if len(sids) >= 2 and n_comp == 1:
            rag_connected_multi_sv_gts += 1

    pred_rag_oracle = rag_lut[sv]
    or_rag = truth_score(pred_rag_oracle, gt)

    return {
        "n_sv": int(np.sum(sv_sizes[1:] > 0)),
        "bg_sv": bg_sv_count,
        "fg_dice": fg_dice,
        "fg_rec": fg_rec,
        "voxel_purity_on_gt": voxel_purity_on_gt,
        "raw": raw_sc,
        "oracle_group_with_bg_filter": or_bg,
        "oracle_group_no_bg_filter": or_nobg,
        "oracle_1hop_rag_only": or_rag,
        "multi_sv_gts": multi_sv_gts,
        "rag_connected_multi_sv_gts": rag_connected_multi_sv_gts,
    }


def gen_bc_watershed(p_fg, p_bd, seed_fg=0.85, seed_bd=0.50, fg_th=0.55, use_bd_elev=False, min_size=64):
    seed = (p_fg > seed_fg) & (p_bd < seed_bd)
    fg = p_fg > fg_th
    markers, _ = cc_label(seed)
    if markers.max() > 0:
        mc = np.bincount(markers.ravel())
        kp = mc >= 16
        kp[0] = False
        markers = (np.cumsum(kp, dtype=np.int32) * kp)[markers]
    elev = (p_bd - 0.5 * p_fg) if use_bd_elev else (-p_fg)
    seg = watershed(elev, markers=markers, mask=fg) if markers.max() > 0 else cc_label(fg)[0]
    c = np.bincount(seg.ravel())
    kp = c >= min_size
    kp[0] = False
    return (np.cumsum(kp, dtype=np.int32) * kp)[seg]


def gen_edt_peak_supervoxels(p_fg, p_bd, core_bd=0.35, min_dist=7, fg_th=0.55, min_size=64):
    """Conservative 3D EDT local-maxima supervoxels: splits touching dumbbells even if p_bd leaks."""
    fg = p_fg > fg_th
    core = fg & (p_bd < core_bd)
    edt = distance_transform_edt(core).astype(np.float32)
    edt_s = gaussian_filter(edt, sigma=1.2)
    loc_max = (edt_s == maximum_filter(edt_s, size=min_dist)) & (edt >= 1.5) & core
    markers, _ = cc_label(loc_max)
    # Also ensure small valid foreground components without an EDT>=1.5 peak still get a seed!
    fg_cc, n_fg = cc_label(fg)
    covered_cc = set(np.unique(fg_cc[markers > 0]).tolist())
    next_m = int(markers.max()) + 1
    if n_fg > 0:
        fg_counts = np.bincount(fg_cc.ravel())
        for cid in range(1, n_fg + 1):
            if cid not in covered_cc and fg_counts[cid] >= min_size:
                markers[fg_cc == cid] = next_m
                next_m += 1
    elev = (2.5 * p_bd - 0.5 * p_fg - 0.05 * edt_s).astype(np.float32)
    seg = watershed(elev, markers=markers, mask=fg)
    c = np.bincount(seg.ravel())
    kp = c >= min_size
    kp[0] = False
    return (np.cumsum(kp, dtype=np.int32) * kp)[seg]


@torch.no_grad()
def infer_probs(model, src_dir: Path):
    patch_z, step_z = ME2_PATCH[0], ME2_PATCH[0] // 2
    z_weight = np.hanning(patch_z + 2)[1:-1].astype(np.float32)[:, None, None]
    out = {}
    for idx in (1, 2, 3):
        case = f"me2-beta_test0{idx}"
        raw_full = np.load(src_dir / f"{case}-raw.npy", mmap_mode="r")
        gt_full = np.load(src_dir / f"{case}-gt.npy", mmap_mode="r")
        sz = [(n - e) // 2 for n, e in zip(raw_full.shape, (128, 512, 512))]
        raw_128 = np.asarray(raw_full[sz[0]:sz[0] + 128, sz[1]:sz[1] + 512, sz[2]:sz[2] + 512])
        gt_128 = np.asarray(gt_full[sz[0]:sz[0] + 128, sz[1]:sz[1] + 512, sz[2]:sz[2] + 512], dtype=np.int32)

        acc_prob = np.zeros((2, 128, 512, 512), dtype=np.float32)
        acc_w = np.zeros((1, 128, 512, 512), dtype=np.float32)
        starts = list(range(0, 128 - patch_z + 1, step_z))
        if starts[-1] != 128 - patch_z:
            starts.append(128 - patch_z)
        for z0 in starts:
            slab = torch.from_numpy(raw_128[z0:z0 + patch_z].astype(np.float32) / 255.0).cuda()
            x = norm_tile(slab)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)[0].float()
                logits += model(x.flip(3))[0].float().flip(3)
                logits += model(x.flip(4))[0].float().flip(4)
                logits += model(x.flip((3, 4)))[0].float().flip((3, 4))
                p_slab = (logits[0] * 0.25).sigmoid().cpu().numpy()
            acc_prob[:, z0:z0 + patch_z] += p_slab * z_weight[None]
            acc_w[:, z0:z0 + patch_z] += z_weight[None]
        out[case] = (acc_prob / np.maximum(acc_w, 1e-6), gt_128)
    return out


def agg_cases(rows):
    def _f1(key):
        gt = sum(r[key]["gt"] for r in rows)
        pr = sum(r[key]["pred"] for r in rows)
        tp = sum(r[key]["tp"] for r in rows)
        return {
            "f1": round(2.0 * tp / max(gt + pr, 1), 4),
            "tp_fp_fn": [tp, pr - tp, gt - tp],
            "merges": sum(r[key]["merges"] for r in rows),
            "splits": sum(r[key]["splits"] for r in rows),
        }

    m_tot = sum(r["multi_sv_gts"] for r in rows)
    m_con = sum(r["rag_connected_multi_sv_gts"] for r in rows)
    return {
        "n_sv_per_case": [r["n_sv"] for r in rows],
        "mean_n_sv": round(float(np.mean([r["n_sv"] for r in rows])), 1),
        "total_bg_sv": sum(r["bg_sv"] for r in rows),
        "mean_fg_dice": round(float(np.mean([r["fg_dice"] for r in rows])), 4),
        "mean_fg_rec": round(float(np.mean([r["fg_rec"] for r in rows])), 4),
        "mean_voxel_purity_on_gt": round(float(np.mean([r["voxel_purity_on_gt"] for r in rows])), 4),
        "raw_sv": _f1("raw"),
        "oracle_1hop_rag_only": _f1("oracle_1hop_rag_only"),
        "oracle_group_no_bg_filter": _f1("oracle_group_no_bg_filter"),
        "oracle_group_with_bg_filter": _f1("oracle_group_with_bg_filter"),
        "rag_connected_multi_sv_gts": f"{m_con}/{m_tot}",
    }


def main():
    t0 = time.monotonic()
    ckpt = torch.load("/tmp/me2_beta_unet_bc_s09/best.pt", map_location="cpu", weights_only=True)
    model = PlainUNet3DBC().cuda()
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    print("Inferring stitched continuous (p_fg, p_bd) fields on Beta test01..03...", flush=True)
    data = infer_probs(model, Path("/tmp/mitoem2-complete-size-source"))
    print(f"Inference done in {time.monotonic() - t0:.1f}s", flush=True)

    configs = [
        ("baseline_bc_ws", lambda pf, pb: gen_bc_watershed(pf, pb, 0.85, 0.50, 0.55, use_bd_elev=False)),
        ("bc_ws_bdElev_bd035", lambda pf, pb: gen_bc_watershed(pf, pb, 0.80, 0.35, 0.55, use_bd_elev=True)),
        ("bc_ws_bdElev_bd020", lambda pf, pb: gen_bc_watershed(pf, pb, 0.75, 0.20, 0.55, use_bd_elev=True)),
        ("edt_peaks_d9_bd035", lambda pf, pb: gen_edt_peak_supervoxels(pf, pb, core_bd=0.35, min_dist=9)),
        ("edt_peaks_d7_bd030", lambda pf, pb: gen_edt_peak_supervoxels(pf, pb, core_bd=0.30, min_dist=7)),
        ("edt_peaks_d5_bd025", lambda pf, pb: gen_edt_peak_supervoxels(pf, pb, core_bd=0.25, min_dist=5)),
    ]

    summary = {}
    for name, fn in configs:
        tc = time.monotonic()
        rows = []
        for case in ("me2-beta_test01", "me2-beta_test02", "me2-beta_test03"):
            probs, gt = data[case]
            sv = fn(probs[0], probs[1])
            rows.append(evaluate_supervoxel_partition(sv, gt))
        summary[name] = agg_cases(rows)
        print(f"[{name}] ({time.monotonic() - tc:.1f}s): {json.dumps(summary[name])}", flush=True)

    out_path = Path("/home/yaqi.sun/Documents/Codex/2026-11-12/nucleus-3d-query-query-2/query-repo/outputs/mito-3d-error-anatomy-20261202/supervoxel_upper_bound.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
