"""Exact 2x2 Oracle Decomposition (Contact-Graph vs Short-Gap Graph vs Global x Keep-BG vs GT-BG-Filter)
and strict voxel-support verification on me2-beta_test01..03 using frozen PlainUNet3DBC.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, label as cc_label
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_me2_bc import PlainUNet3DBC  # noqa: E402
from test_supervoxel_bound import gen_bc_watershed, gen_edt_peak_supervoxels, infer_probs, truth_score  # noqa: E402


def build_rag_and_short_gap_edges(sv, gap_vox=6):
    """Return 1-hop 6-connected touching edges AND short-gap edges (surface dist <= gap_vox)."""
    touch_edges = set()
    for axis in (0, 1, 2):
        sl_a, sl_b = [slice(None)] * 3, [slice(None)] * 3
        sl_a[axis], sl_b[axis] = slice(0, -1), slice(1, None)
        a, b = sv[tuple(sl_a)], sv[tuple(sl_b)]
        diff = (a > 0) & (b > 0) & (a != b)
        if diff.any():
            pa, pb = a[diff], b[diff]
            pairs = np.unique(np.stack([np.minimum(pa, pb), np.maximum(pa, pb)], axis=1), axis=0)
            for u, v in pairs:
                touch_edges.add((int(u), int(v)))

    # Surface voxels of each supervoxel for fast exact short-gap KDTree
    eroded_diff = np.zeros_like(sv, dtype=bool)
    for axis in (0, 1, 2):
        sl_a, sl_b = [slice(None)] * 3, [slice(None)] * 3
        sl_a[axis], sl_b[axis] = slice(0, -1), slice(1, None)
        d = sv[tuple(sl_a)] != sv[tuple(sl_b)]
        eroded_diff[tuple(sl_a)] |= d
        eroded_diff[tuple(sl_b)] |= d
    surf_mask = (sv > 0) & eroded_diff
    coords = np.argwhere(surf_mask)
    labels = sv[coords[:, 0], coords[:, 1], coords[:, 2]]
    # Subsample surface voxels by 2 if huge (still exact within 1 vox for gap=6)
    tree = cKDTree(coords.astype(np.float32))
    short_gap_edges = set(touch_edges)
    # Query pairs within gap_vox
    pair_idx = tree.query_pairs(r=float(gap_vox), output_type="ndarray")
    if len(pair_idx) > 0:
        la = labels[pair_idx[:, 0]]
        lb = labels[pair_idx[:, 1]]
        diff = la != lb
        if diff.any():
            ua = np.minimum(la[diff], lb[diff])
            ub = np.maximum(la[diff], lb[diff])
            for u, v in np.unique(np.stack([ua, ub], axis=1), axis=0):
                short_gap_edges.add((int(u), int(v)))
    return touch_edges, short_gap_edges


def oracle_eval_graph(sv, gt, edges, filter_bg: bool):
    """Group majority-GT supervoxels strictly along allowed `edges`; bg SVs either dropped or kept."""
    n_sv = int(sv.max())
    n_p = n_sv + 1
    area_gt = np.bincount(gt.ravel(), minlength=int(gt.max()) + 1)
    hist = np.zeros((len(area_gt), n_p), dtype=np.int64)
    for gy, pp in zip(gt, sv):
        hist += np.bincount(gy.astype(np.int64).ravel() * n_p + pp.ravel(), minlength=hist.size).reshape(hist.shape)
    sv_sizes = hist.sum(axis=0)
    maj_gt = hist.argmax(axis=0)

    adj = {}
    if edges is not None:
        for u, v in edges:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    lut = np.zeros(n_p, dtype=np.int32)
    next_id = 1
    if edges is None:
        # Global grouping: all SVs sharing same positive maj_gt get same ID
        gt_to_id = {}
        for sid in range(1, n_p):
            if sv_sizes[sid] == 0:
                continue
            g = int(maj_gt[sid])
            if g > 0:
                if g not in gt_to_id:
                    gt_to_id[g] = next_id
                    next_id += 1
                lut[sid] = gt_to_id[g]
            elif not filter_bg:
                lut[sid] = next_id
                next_id += 1
    else:
        visited = set()
        for sid in range(1, n_p):
            if sv_sizes[sid] == 0 or sid in visited:
                continue
            g = int(maj_gt[sid])
            if g == 0:
                visited.add(sid)
                if not filter_bg:
                    lut[sid] = next_id
                    next_id += 1
                continue
            # Connected component restricted to SVs with the SAME maj_gt == g
            stack = [sid]
            visited.add(sid)
            while stack:
                u = stack.pop()
                lut[u] = next_id
                for nb in adj.get(u, ()):
                    if nb not in visited and int(maj_gt[nb]) == g:
                        visited.add(nb)
                        stack.append(nb)
            next_id += 1

    pred = lut[sv]
    return truth_score(pred, gt)


def agg(rows):
    gt = sum(r["gt"] for r in rows)
    pr = sum(r["pred"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    return {
        "f1": round(2.0 * tp / max(gt + pr, 1), 4),
        "tp": tp, "fp": pr - tp, "fn": gt - tp,
        "merges": sum(r["merges"] for r in rows),
        "splits": sum(r["splits"] for r in rows),
    }


def main():
    t0 = time.monotonic()
    ckpt = torch.load("/tmp/me2_beta_unet_bc_s09/best.pt", map_location="cpu", weights_only=True)
    model = PlainUNet3DBC().cuda()
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    data = infer_probs(model, Path("/tmp/mitoem2-complete-size-source"))

    cells = {k: [] for k in (
        "touch_keep_bg", "touch_filter_bg",
        "gap6_keep_bg", "gap6_filter_bg",
        "global_keep_bg", "global_filter_bg",
    )}
    edge_counts = []
    voxel_support_diffs = []

    for case in ("me2-beta_test01", "me2-beta_test02", "me2-beta_test03"):
        probs, gt = data[case]
        sv_base = gen_bc_watershed(probs[0], probs[1], 0.85, 0.50, 0.55, use_bd_elev=False)
        sv = gen_edt_peak_supervoxels(probs[0], probs[1], core_bd=0.35, min_dist=9)

        # Exact voxel-support diff between baseline watershed and EDT supervoxels
        b_bin = sv_base > 0
        e_bin = sv > 0
        raw_fg = probs[0] > 0.55
        voxel_support_diffs.append({
            "case": case,
            "raw_fg_vox": int(raw_fg.sum()),
            "base_ws_vox": int(b_bin.sum()),
            "edt_sv_vox": int(e_bin.sum()),
            "edt_vs_raw_fg_missing_vox": int((raw_fg & (~e_bin)).sum()),
            "edt_vs_base_xor_vox": int((b_bin ^ e_bin).sum()),
            "edt_vs_base_iou": round(float((b_bin & e_bin).sum() / max(int((b_bin | e_bin).sum()), 1)), 6),
        })

        touch_e, gap6_e = build_rag_and_short_gap_edges(sv, gap_vox=6)
        edge_counts.append({"case": case, "n_sv": int(sv.max()), "touch_edges": len(touch_e), "gap6_edges": len(gap6_e)})

        cells["touch_keep_bg"].append(oracle_eval_graph(sv, gt, touch_e, filter_bg=False))
        cells["touch_filter_bg"].append(oracle_eval_graph(sv, gt, touch_e, filter_bg=True))
        cells["gap6_keep_bg"].append(oracle_eval_graph(sv, gt, gap6_e, filter_bg=False))
        cells["gap6_filter_bg"].append(oracle_eval_graph(sv, gt, gap6_e, filter_bg=True))
        cells["global_keep_bg"].append(oracle_eval_graph(sv, gt, None, filter_bg=False))
        cells["global_filter_bg"].append(oracle_eval_graph(sv, gt, None, filter_bg=True))

    out = {
        "config": "edt_peaks_d9_bd035",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "voxel_support_audit": voxel_support_diffs,
        "graph_sizes": edge_counts,
        "oracle_2x2_plus_gap6": {k: agg(v) for k, v in cells.items()},
    }
    p = Path("/home/yaqi.sun/Documents/Codex/2026-11-12/nucleus-3d-query-query-2/query-repo/outputs/mito-3d-error-anatomy-20261202/oracle_2x2_audit.json")
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
