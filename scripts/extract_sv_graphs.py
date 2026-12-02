"""Extract 128x512x512 3D supervoxel graphs + frozen U-Net-BC visual/edge features for Stage-2.

Strictly separates splits:
  - train:       32 cubes from official train02, train03, train04
  - val:          4 disjoint cubes from official val volume train01
  - test_center:  3 dev-inspected geometric-center cubes from test01..03 (193 GTs)
  - test_unseen:  6 completely unseen outer-Z cubes from test01..03 (zero overlap with test_center!)

Zero GT is ever used in supervoxel generation or feature extraction.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.segmentation import watershed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_me2_bc import ME2_PATCH, PlainUNet3DBC, decode_bc_watershed, norm_tile  # noqa: E402


def truth_score_fast(pred, gt):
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
    n_gt, n_pred, tp = len(gids), counts.shape[1], len(matched)
    fg_i = int(((pred > 0) & (gt > 0)).sum())
    fg_d = 2.0 * fg_i / max(int((pred > 0).sum() + (gt > 0).sum()), 1)
    return {
        "gt": n_gt, "pred": n_pred, "tp": tp, "fp": n_pred - tp, "fn": n_gt - tp,
        "f1": round(2.0 * tp / max(n_gt + n_pred, 1), 4), "fg_dice": round(fg_d, 4), "merges": merges, "splits": splits,
    }


@torch.no_grad()
def infer_probs_and_feat(model, raw_128):
    """50% Z-overlap Hann-blended (p_fg, p_bd) [2, 128, 512, 512] + penultimate 32-ch dec feature [32, 128, 512, 512]."""
    patch_z, step_z = ME2_PATCH[0], ME2_PATCH[0] // 2
    z_weight = np.hanning(patch_z + 2)[1:-1].astype(np.float32)[:, None, None]

    captured = {}

    def _hook(_mod, inp, _out):
        captured["h"] = inp[0].detach()

    hk = model.heads[-1].register_forward_hook(_hook)
    try:
        acc_prob = np.zeros((2, 128, 512, 512), dtype=np.float32)
        acc_feat = np.zeros((32, 128, 512, 512), dtype=np.float32)
        acc_w = np.zeros((1, 128, 512, 512), dtype=np.float32)
        starts = list(range(0, 128 - patch_z + 1, step_z))
        if starts[-1] != 128 - patch_z:
            starts.append(128 - patch_z)
        for z0 in starts:
            slab = torch.from_numpy(np.asarray(raw_128[z0:z0 + patch_z], dtype=np.float32) / 255.0).cuda()
            x = norm_tile(slab)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)[0].float()
                h0 = captured["h"][0].float()
                logits += model(x.flip(3))[0].float().flip(3)
                h0 += captured["h"][0].float().flip(2)
                logits += model(x.flip(4))[0].float().flip(4)
                h0 += captured["h"][0].float().flip(3)
                logits += model(x.flip((3, 4)))[0].float().flip((3, 4))
                h0 += captured["h"][0].float().flip((2, 3))
                p_slab = (logits[0] * 0.25).sigmoid().cpu().numpy()
                f_slab = (h0 * 0.25).cpu().numpy()
            acc_prob[:, z0:z0 + patch_z] += p_slab * z_weight[None]
            acc_feat[:, z0:z0 + patch_z] += f_slab * z_weight[None]
            acc_w[:, z0:z0 + patch_z] += z_weight[None]
    finally:
        hk.remove()
    inv_w = 1.0 / np.maximum(acc_w, 1e-6)
    return (acc_prob * inv_w).astype(np.float32), (acc_feat * inv_w).astype(np.float16)


@torch.no_grad()
def pool_visual_features_gpu(feat_f16, n_sv, pos_idx, pos_sv, edge_vox_flat, edge_vox_eid, n_e):
    """Pool 32-ch penultimate U-Net features for nodes and edges on GPU in ~30 ms."""
    f_flat = torch.from_numpy(feat_f16.reshape(32, -1)).cuda(non_blocking=True)  # [32, V] fp16

    # Node mean pooling
    p_idx = torch.from_numpy(pos_idx).long().cuda()
    p_sv = torch.from_numpy(pos_sv).long().cuda()
    vals = f_flat[:, p_idx].float()  # [32, M]
    node_sum = torch.zeros((32, n_sv), dtype=torch.float32, device="cuda")
    node_sum.index_add_(1, p_sv, vals)
    node_cnt = torch.bincount(p_sv, minlength=n_sv).float().clamp_min(1.0)
    node_vis = (node_sum / node_cnt[None, :]).T.cpu().numpy()  # [n_sv, 32]

    # Edge mean pooling
    if n_e > 0 and len(edge_vox_flat) > 0:
        e_idx = torch.from_numpy(edge_vox_flat).long().cuda()
        e_id = torch.from_numpy(edge_vox_eid).long().cuda()
        evals = f_flat[:, e_idx].float()
        edge_sum = torch.zeros((32, n_e), dtype=torch.float32, device="cuda")
        edge_sum.index_add_(1, e_id, evals)
        edge_cnt = torch.bincount(e_id, minlength=n_e).float().clamp_min(1.0)
        edge_vis = (edge_sum / edge_cnt[None, :]).T.cpu().numpy()
    else:
        edge_vis = np.zeros((n_e, 32), dtype=np.float32)

    del f_flat
    return node_vis, edge_vis


def build_sv_geometry_cpu(args_tuple):
    """Pure CPU worker (no feat_f16 IPC!): EDT-peak supervoxels + geometric features + voxel indices for GPU pooling."""
    name, p_fg, p_bd, gt_128, save_vol_path, gap_vox = args_tuple
    t0 = time.monotonic()

    fg = p_fg > 0.55
    core = fg & (p_bd < 0.35)
    edt = distance_transform_edt(core).astype(np.float32)
    edt_s = gaussian_filter(edt, sigma=1.2)
    loc_max = (edt_s == maximum_filter(edt_s, size=9)) & (edt >= 1.5) & core
    markers, _ = cc_label(loc_max)
    fg_cc, n_fg = cc_label(fg)
    covered_cc = set(np.unique(fg_cc[markers > 0]).tolist())
    next_m = int(markers.max()) + 1
    if n_fg > 0:
        fg_counts = np.bincount(fg_cc.ravel())
        for cid in range(1, n_fg + 1):
            if cid not in covered_cc and fg_counts[cid] >= 64:
                markers[fg_cc == cid] = next_m
                next_m += 1
    elev = (2.5 * p_bd - 0.5 * p_fg - 0.05 * edt_s).astype(np.float32)
    seg = watershed(elev, markers=markers, mask=fg)
    counts = np.bincount(seg.ravel())
    keep = counts >= 64
    keep[0] = False
    sv = ((np.cumsum(keep, dtype=np.int32) * keep)[seg]).astype(np.uint16)
    n_sv = int(sv.max())

    base_bc_score = None
    if save_vol_path is not None:
        np.savez_compressed(save_vol_path, sv=sv, gt=gt_128.astype(np.uint16))
        base_pred = decode_bc_watershed(p_fg, p_bd)
        base_bc_score = truth_score_fast(base_pred, gt_128)

    if n_sv == 0:
        return {"name": name, "n_sv": 0, "empty": True, "base_bc_score": base_bc_score}

    D, H, W = sv.shape
    HW = H * W
    sv_flat = sv.ravel()
    pos_idx = np.flatnonzero(sv_flat > 0).astype(np.int32)
    pos_sv = (sv_flat[pos_idx] - 1).astype(np.int32)
    order = np.argsort(pos_sv, kind="mergesort")
    pos_idx_s = pos_idx[order]
    pos_sv_s = pos_sv[order]
    splits = np.searchsorted(pos_sv_s, np.arange(n_sv + 1))

    fg_flat = p_fg.ravel()
    bd_flat = p_bd.ravel()
    edt_flat = edt.ravel()
    gt_flat = gt_128.ravel()

    node_geo = np.zeros((n_sv, 16), dtype=np.float32)
    node_centroids = np.zeros((n_sv, 3), dtype=np.float32)
    node_vols = np.zeros(n_sv, dtype=np.int64)
    node_maj_gt = np.zeros(n_sv, dtype=np.int32)
    node_fg_frac = np.zeros(n_sv, dtype=np.float32)

    for i in range(n_sv):
        s0, s1 = splits[i], splits[i + 1]
        idx = pos_idx_s[s0:s1]
        vol = len(idx)
        node_vols[i] = vol
        if vol == 0:
            continue
        fv = fg_flat[idx]
        bv = bd_flat[idx]
        ev = edt_flat[idx]
        zz = idx // HW
        rem = idx % HW
        yy = rem // W
        xx = rem % W
        cz, cy, cx = float(zz.mean()), float(yy.mean()), float(xx.mean())
        node_centroids[i] = [cz, cy, cx]
        dz = float(zz.max() - zz.min() + 1)
        dy = float(yy.max() - yy.min() + 1)
        dx = float(xx.max() - xx.min() + 1)
        is_border = float(
            (zz.min() == 0) or (zz.max() == D - 1) or (yy.min() == 0) or (yy.max() == H - 1) or (xx.min() == 0) or (xx.max() == W - 1)
        )
        node_geo[i] = [
            np.log1p(vol) / 12.0,
            float(fv.mean()), float(fv.std()), float(np.percentile(fv, 90)),
            float(bv.mean()), float(bv.std()), float(np.percentile(bv, 90)),
            float(ev.mean()) / 10.0, float(ev.max()) / 10.0,
            cz / D, cy / H, cx / W,
            dz / D, dy / H, dx / W,
            is_border,
        ]
        gv = gt_flat[idx]
        node_fg_frac[i] = float((gv > 0).mean())
        node_maj_gt[i] = int(np.bincount(gv).argmax())

    # 3. Fast vectorized 1-hop touching pairs
    touch_flat_list = []
    touch_keys_list = []
    for axis in (0, 1, 2):
        sl_a, sl_b = [slice(None)] * 3, [slice(None)] * 3
        sl_a[axis], sl_b[axis] = slice(0, -1), slice(1, None)
        a, b = sv[tuple(sl_a)], sv[tuple(sl_b)]
        diff = (a > 0) & (b > 0) & (a != b)
        if diff.any():
            coords = np.argwhere(diff)
            flat_i = (coords[:, 0] * HW + coords[:, 1] * W + coords[:, 2]).astype(np.int32)
            la = a[diff].astype(np.int32) - 1
            lb = b[diff].astype(np.int32) - 1
            u = np.minimum(la, lb)
            v = np.maximum(la, lb)
            keys = u.astype(np.int64) * n_sv + v.astype(np.int64)
            touch_flat_list.append(flat_i)
            touch_keys_list.append(keys)

    touch_vox = {}
    if touch_keys_list:
        all_tk = np.concatenate(touch_keys_list)
        all_tf = np.concatenate(touch_flat_list)
        ord_t = np.argsort(all_tk, kind="mergesort")
        all_tk = all_tk[ord_t]
        all_tf = all_tf[ord_t]
        ukeys, start_idx = np.unique(all_tk, return_index=True)
        end_idx = np.append(start_idx[1:], len(all_tk))
        for k, s0, s1 in zip(ukeys, start_idx, end_idx):
            touch_vox[(int(k // n_sv), int(k % n_sv))] = all_tf[s0:s1]

    # Short-gap candidate edges (surface dist <= gap_vox)
    eroded_diff = np.zeros_like(sv, dtype=bool)
    for axis in (0, 1, 2):
        sl_a, sl_b = [slice(None)] * 3, [slice(None)] * 3
        sl_a[axis], sl_b[axis] = slice(0, -1), slice(1, None)
        d = sv[tuple(sl_a)] != sv[tuple(sl_b)]
        eroded_diff[tuple(sl_a)] |= d
        eroded_diff[tuple(sl_b)] |= d
    surf_coords = np.argwhere((sv > 0) & eroded_diff)
    surf_labels = sv[surf_coords[:, 0], surf_coords[:, 1], surf_coords[:, 2]].astype(np.int32) - 1
    tree = cKDTree(surf_coords.astype(np.float32))
    pair_idx = tree.query_pairs(r=float(gap_vox), output_type="ndarray")

    gap_best = {}
    if len(pair_idx) > 0:
        la = surf_labels[pair_idx[:, 0]]
        lb = surf_labels[pair_idx[:, 1]]
        diff = la != lb
        if diff.any():
            p0 = pair_idx[diff, 0]
            p1 = pair_idx[diff, 1]
            la, lb = la[diff], lb[diff]
            u = np.minimum(la, lb)
            v = np.maximum(la, lb)
            dists = np.linalg.norm(surf_coords[p0].astype(np.float32) - surf_coords[p1].astype(np.float32), axis=1)
            ord_d = np.argsort(dists)
            for idx_k in ord_d:
                pair = (int(u[idx_k]), int(v[idx_k]))
                if pair in touch_vox or pair in gap_best:
                    continue
                gap_best[pair] = (float(dists[idx_k]), surf_coords[p0[idx_k]], surf_coords[p1[idx_k]])

    all_edges = sorted(set(touch_vox.keys()) | set(gap_best.keys()))
    n_e = len(all_edges)
    edge_index = np.zeros((2, n_e), dtype=np.int32)
    edge_geo = np.zeros((n_e, 14), dtype=np.float32)
    edge_same_gt = np.zeros(n_e, dtype=np.int32)
    edge_is_touch = np.zeros(n_e, dtype=np.int32)

    edge_vox_flat_parts = []
    edge_vox_eid_parts = []

    for ei, (u, v) in enumerate(all_edges):
        edge_index[0, ei] = u
        edge_index[1, ei] = v
        edge_same_gt[ei] = int(node_maj_gt[u] > 0 and node_maj_gt[u] == node_maj_gt[v])
        dc = np.abs(node_centroids[u] - node_centroids[v])

        if (u, v) in touch_vox:
            edge_is_touch[ei] = 1
            f_idx = touch_vox[(u, v)]
            bv = bd_flat[f_idx]
            fv = fg_flat[f_idx]
            if_cnt = len(f_idx)
            ratio_min = float(if_cnt / max(min(node_vols[u], node_vols[v]), 1))
            gap_d = 0.0
        else:
            edge_is_touch[ei] = 0
            gap_d, pa, pb = gap_best[(u, v)]
            ts = np.linspace(0.0, 1.0, 7)[:, None]
            pts = np.round(pa[None, :] * (1.0 - ts) + pb[None, :] * ts).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, D - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            pts[:, 2] = np.clip(pts[:, 2], 0, W - 1)
            f_idx = (pts[:, 0] * HW + pts[:, 1] * W + pts[:, 2]).astype(np.int32)
            bv = bd_flat[f_idx]
            fv = fg_flat[f_idx]
            if_cnt = 0
            ratio_min = 0.0

        edge_vox_flat_parts.append(f_idx)
        edge_vox_eid_parts.append(np.full(len(f_idx), ei, dtype=np.int32))
        edge_geo[ei] = [
            float(edge_is_touch[ei]),
            np.log1p(if_cnt) / 8.0,
            min(ratio_min, 1.0),
            float(bv.mean()), float(bv.min()), float(bv.max()),
            float(np.percentile(bv, 10)), float(np.percentile(bv, 90)),
            float(fv.mean()), float(fv.min()),
            gap_d / 10.0,
            dc[0] / D, dc[1] / H, dc[2] / W,
        ]

    edge_vox_flat = np.concatenate(edge_vox_flat_parts) if edge_vox_flat_parts else np.empty(0, dtype=np.int32)
    edge_vox_eid = np.concatenate(edge_vox_eid_parts) if edge_vox_eid_parts else np.empty(0, dtype=np.int32)

    return {
        "name": name,
        "n_sv": n_sv,
        "n_edges": n_e,
        "n_touch": int(edge_is_touch.sum()),
        "n_pos_edges": int(edge_same_gt.sum()),
        "n_bg_nodes": int((node_maj_gt == 0).sum()),
        "node_geo": node_geo,
        "node_centroids": node_centroids,
        "node_vols": node_vols,
        "node_maj_gt": node_maj_gt,
        "node_fg_frac": node_fg_frac,
        "edge_index": edge_index,
        "edge_geo": edge_geo,
        "edge_same_gt": edge_same_gt,
        "edge_is_touch": edge_is_touch,
        "base_bc_score": base_bc_score,
        "pos_idx": pos_idx_s,
        "pos_sv": pos_sv_s,
        "edge_vox_flat": edge_vox_flat,
        "edge_vox_eid": edge_vox_eid,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main():
    t_all = time.monotonic()
    out_dir = Path("/tmp/stage2_sv_graphs_beta")
    vol_dir = out_dir / "vols"
    vol_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load("/tmp/me2_beta_unet_bc_s09/best.pt", map_location="cpu", weights_only=True)
    model = PlainUNet3DBC().cuda()
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    tr_dir = Path("/tmp/mitoem2-beta-train")
    te_dir = Path("/tmp/mitoem2-complete-size-source")

    specs = []
    train_z_grid = {
        "me2-beta_train02": (64, 224, 384, 544, 704, 864),
        "me2-beta_train03": (64, 224, 384, 544, 704),
        "me2-beta_train04": (64, 224, 384, 544, 704),
    }
    for case, zs in train_z_grid.items():
        rp, gp = tr_dir / f"{case}-raw.npy", tr_dir / f"{case}-gt.npy"
        sh = np.load(rp, mmap_mode="r").shape
        xy_list = [(0, 0), (sh[1] - 512, sh[2] - 512)]
        for z0 in zs:
            if z0 + 128 <= sh[0]:
                for xy_i, (y0, x0) in enumerate(xy_list):
                    specs.append(("train", f"{case}_z{z0}_xy{xy_i}", rp, gp, z0, y0, x0, False))

    rp_v, gp_v = tr_dir / "me2-beta_train01-raw.npy", tr_dir / "me2-beta_train01-gt.npy"
    sh_v = np.load(rp_v, mmap_mode="r").shape
    yv, xv = (sh_v[1] - 512) // 2, (sh_v[2] - 512) // 2
    for z0 in (128, 352, 576, 800):
        if z0 + 128 <= sh_v[0]:
            specs.append(("val", f"me2-beta_train01_z{z0}", rp_v, gp_v, z0, yv, xv, True))

    for idx in (1, 2, 3):
        case = f"me2-beta_test0{idx}"
        rp, gp = te_dir / f"{case}-raw.npy", te_dir / f"{case}-gt.npy"
        sh = np.load(rp, mmap_mode="r").shape
        sz = [(n - e) // 2 for n, e in zip(sh, (128, 512, 512))]
        specs.append(("test_center", case, rp, gp, sz[0], sz[1], sz[2], True))
        z_low = max(0, sz[0] - 192)
        z_hi = min(sh[0] - 128, sz[0] + 192)
        assert z_low + 128 <= sz[0] and z_hi >= sz[0] + 128
        specs.append(("test_unseen", f"{case}_outer_lo_z{z_low}", rp, gp, z_low, sz[1], sz[2], True))
        specs.append(("test_unseen", f"{case}_outer_hi_z{z_hi}", rp, gp, z_hi, sz[1], sz[2], True))

    print(f"Total cubes to extract: {len(specs)}", flush=True)

    split_graphs = {"train": [], "val": [], "test_center": [], "test_unseen": []}
    chunk_size = 4
    with ProcessPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(specs), chunk_size):
            batch = specs[start:start + chunk_size]
            futs = []
            feats_cache = []
            for split, name, rp, gp, z0, y0, x0, save_vol in batch:
                raw_m = np.load(rp, mmap_mode="r")
                gt_m = np.load(gp, mmap_mode="r")
                raw_128 = np.asarray(raw_m[z0:z0 + 128, y0:y0 + 512, x0:x0 + 512])
                gt_128 = np.asarray(gt_m[z0:z0 + 128, y0:y0 + 512, x0:x0 + 512], dtype=np.int32)
                probs, feat_f16 = infer_probs_and_feat(model, raw_128)
                svp = (vol_dir / f"{name}.npz") if save_vol else None
                # Submit immediately so CPU workers run while GPU runs the next cube!
                futs.append((split, pool.submit(build_sv_geometry_cpu, (name, probs[0], probs[1], gt_128, svp, 6))))
                feats_cache.append(feat_f16)

            for (sp, fut), feat_f16 in zip(futs, feats_cache):
                g = fut.result()
                if g.get("empty"):
                    continue
                node_vis, edge_vis = pool_visual_features_gpu(
                    feat_f16, g["n_sv"],
                    g.pop("pos_idx"), g.pop("pos_sv"),
                    g.pop("edge_vox_flat"), g.pop("edge_vox_eid"),
                    g["n_edges"],
                )
                g["node_feats"] = np.concatenate([node_vis, g.pop("node_geo")], axis=1)
                g["edge_feats"] = np.concatenate([edge_vis, g.pop("edge_geo")], axis=1)
                g["vol_path"] = str(vol_dir / f"{g['name']}.npz") if sp != "train" else None
                split_graphs[sp].append(g)
                bc_s = f", base_bc_f1={g['base_bc_score']['f1']:.4f}" if g.get("base_bc_score") else ""
                print(
                    f"[{sp}] {g['name']}: n_sv={g['n_sv']}, edges={g['n_edges']} (touch={g['n_touch']}), "
                    f"pos_e={g['n_pos_edges']}, bg_sv={g['n_bg_nodes']}{bc_s} ({g['elapsed_s']}s)",
                    flush=True,
                )
            del feats_cache

    def agg_bc(glist):
        rows = [g["base_bc_score"] for g in glist if g.get("base_bc_score")]
        if not rows:
            return None
        gt_t = sum(r["gt"] for r in rows)
        pr_t = sum(r["pred"] for r in rows)
        tp_t = sum(r["tp"] for r in rows)
        return {
            "f1": round(2.0 * tp_t / max(gt_t + pr_t, 1), 4),
            "tp": tp_t, "fp": pr_t - tp_t, "fn": gt_t - tp_t,
            "merges": sum(r["merges"] for r in rows), "splits": sum(r["splits"] for r in rows),
            "per_case": [{"name": g["name"], **g["base_bc_score"]} for g in glist if g.get("base_bc_score")],
        }

    for sp, glist in split_graphs.items():
        torch.save(glist, out_dir / f"{sp}_graphs.pt")
    meta = {
        sp: {
            "n_cubes": len(glist),
            "total_sv": sum(g["n_sv"] for g in glist),
            "total_edges": sum(g["n_edges"] for g in glist),
            "baseline_unet_bc": agg_bc(glist),
        }
        for sp, glist in split_graphs.items()
    }
    meta["total_elapsed_s"] = round(time.monotonic() - t_all, 1)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
