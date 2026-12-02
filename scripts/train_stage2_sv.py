"""Controlled Multi-Seed Stage-2 Learning Experiment on 3D Supervoxel Graphs (MitoEM 2.0 Beta).

Fair controlled arms sharing IDENTICAL EDT supervoxels, IDENTICAL visual+spatial+edge inputs,
IDENTICAL candidate graph E (1-hop touching + short-gap <= 6 vox), IDENTICAL shared BG filter,
and IDENTICAL training splits/seeds:
  - Arm 0 (local_edge):          Local symmetric Edge MLP + GAEC/KL Multicut partition
  - Arm 1 (global_rel):          6-layer Full-Volume Edge-Biased Graph Transformer + GAEC/KL partition
  - Arm 2a (obj_query_part):     Same 6-layer encoder + K=96 Object Queries feeding co-membership &
                                 object summaries into the EXACT SAME symmetric EdgeHead + GAEC/KL partition
  - Arm 2b (obj_query_direct):   Same Object Queries with direct kMaX argmax assignment readout
  - Arm 2c (obj_query_joint_bg): Tests whether object-query context additionally improves BG rejection

Strict protocol:
  - Train ONLY on me2-beta_train02..04 (32 cubes)
  - Checkpoint & scalar threshold selection ONLY on me2-beta_train01 (4 disjoint val cubes)
  - Final evaluation on both test_center (3 dev-inspected center crops) and test_unseen (6 unseen outer-Z cubes)
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
        "f1": 2.0 * tp / max(n_gt + n_pred, 1), "fg_dice": fg_d, "merges": merges, "splits": splits,
    }


def solve_gaec_kl(n_nodes, edge_index_np, edge_weights_np, keep_mask_np):
    """Standard deterministic Greedy Additive Edge Contraction (GAEC) + Kernighan-Lin swap refinement."""
    # Active nodes only
    active = np.flatnonzero(keep_mask_np)
    if len(active) == 0:
        return np.zeros(n_nodes, dtype=np.int32)

    # Build adjacency map among active nodes
    adj = {int(u): {} for u in active}
    u_arr, v_arr = edge_index_np[0], edge_index_np[1]
    for e_i in range(len(edge_weights_np)):
        u, v = int(u_arr[e_i]), int(v_arr[e_i])
        if keep_mask_np[u] and keep_mask_np[v] and u != v:
            w = float(edge_weights_np[e_i])
            adj[u][v] = adj[u].get(v, 0.0) + w
            adj[v][u] = adj[v].get(u, 0.0) + w

    # Phase 1: GAEC (contract pair of clusters with max positive summed edge weight)
    clusters = {int(u): [int(u)] for u in active}
    c_adj = {int(u): dict(adj[int(u)]) for u in active}

    while True:
        best_w = 0.0
        best_pair = None
        for ca, nbs in c_adj.items():
            for cb, w in nbs.items():
                if ca < cb and w > best_w:
                    best_w = w
                    best_pair = (ca, cb)
        if best_pair is None:
            break
        ca, cb = best_pair
        # Merge cb into ca
        clusters[ca].extend(clusters.pop(cb))
        cb_nbs = c_adj.pop(cb)
        c_adj[ca].pop(cb, None)
        for nb, w in cb_nbs.items():
            if nb == ca:
                continue
            c_adj[nb].pop(cb, None)
            new_w = c_adj[ca].get(nb, 0.0) + w
            c_adj[ca][nb] = new_w
            c_adj[nb][ca] = new_w

    # Initial cluster assignment
    node_cid = {}
    for cid_idx, members in enumerate(clusters.values(), 1):
        for u in members:
            node_cid[u] = cid_idx

    # Phase 2: Kernighan-Lin single-node swap refinement (2 passes)
    for _ in range(2):
        changed = False
        for u in active:
            u = int(u)
            cur_c = node_cid[u]
            nbs = adj[u]
            if not nbs:
                continue
            c_scores = {}
            for nb, w in nbs.items():
                c_nb = node_cid[nb]
                c_scores[c_nb] = c_scores.get(c_nb, 0.0) + w
            cur_score = c_scores.get(cur_c, 0.0)
            best_c = cur_c
            best_sc = cur_score
            # Also consider splitting u into its own singleton cluster (score 0.0)
            if 0.0 > best_sc + 1e-6:
                best_sc = 0.0
                best_c = -1
            for cand_c, sc in c_scores.items():
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_c = cand_c
            if best_c != cur_c:
                if best_c == -1:
                    best_c = max(node_cid.values()) + 1
                node_cid[u] = best_c
                changed = True
        if not changed:
            break

    # Compact positive IDs 1..M
    out = np.zeros(n_nodes, dtype=np.int32)
    remap = {}
    nxt = 1
    for u in active:
        c = node_cid[int(u)]
        if c not in remap:
            remap[c] = nxt
            nxt += 1
        out[int(u)] = remap[c]
    return out


# ---------------- Models ---------------- #

class FullVolumeGraphLayer(nn.Module):
    """Full-volume Transformer layer over ALL ~200 supervoxels with edge bias + 3D spatial distance bias."""

    def __init__(self, dim=192, heads=6, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.hdim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Linear(dim, heads)
        self.dist_bias = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, heads))
        self.edge_upd = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.ne = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, edge_index, pair_rel):
        n = h.shape[0]
        qkv = self.qkv(h).reshape(n, 3, self.heads, self.hdim)
        q, k, v = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)  # [H, N, D]
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.hdim)  # [H, N, N]
        # Smooth 3D physical relative-distance bias across ALL pairs in the 128-slice volume
        attn = attn + self.dist_bias(pair_rel).permute(2, 0, 1)
        # Explicit learned edge-evidence bias on candidate edges (symmetric)
        if edge_index.shape[1] > 0:
            eb = self.edge_bias(e).T  # [H, E]
            u, v_i = edge_index[0], edge_index[1]
            bias_mat = attn.new_zeros((self.heads, n, n))
            bias_mat[:, u, v_i] = eb
            bias_mat[:, v_i, u] = eb
            attn = attn + bias_mat

        w = self.drop(attn.softmax(dim=-1))
        out = (w @ v).transpose(0, 1).reshape(n, self.dim)
        h = self.n1(h + self.drop(self.out_proj(out)))
        h = self.n2(h + self.ffn(h))

        if edge_index.shape[1] > 0:
            u, v_i = edge_index[0], edge_index[1]
            e_in = torch.cat([e, h[u] + h[v_i], (h[u] - h[v_i]).abs()], dim=-1)
            e = self.ne(e + self.edge_upd(e_in))
        return h, e


class SharedGraphEncoder(nn.Module):
    def __init__(self, node_in=48, edge_in=46, dim=192, layers=6, heads=6, dropout=0.1):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(node_in, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.edge_enc = nn.Sequential(nn.Linear(edge_in, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.layers = nn.ModuleList(FullVolumeGraphLayer(dim, heads, dropout) for _ in range(layers))

    def forward(self, node_x, edge_x, edge_index, centroids):
        h = self.node_enc(node_x)
        e = self.edge_enc(edge_x) if edge_x.shape[0] > 0 else h.new_zeros((0, h.shape[1]))
        # Normalized 3D relative distance [N, N, 4]
        dc = (centroids[:, None, :] - centroids[None, :, :]).abs() / centroids.new_tensor([128.0, 512.0, 512.0])
        r = (dc * dc).sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
        pair_rel = torch.cat([dc, r], dim=-1)
        for layer in self.layers:
            h, e = layer(h, e, edge_index, pair_rel)
        return h, e


class SharedNodeBGModel(nn.Module):
    """Shared node-level foreground/background classifier frozen across all grouping arms."""

    def __init__(self, node_in=48, edge_in=46, dim=128):
        super().__init__()
        self.enc = SharedGraphEncoder(node_in, edge_in, dim=dim, layers=4, heads=4, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    def forward(self, node_x, edge_x, edge_index, centroids):
        h, _ = self.enc(node_x, edge_x, edge_index, centroids)
        return self.head(h).squeeze(-1)


class LocalEdgeModel(nn.Module):
    """Arm 0: Local-only symmetric Edge MLP (no global graph attention)."""

    def __init__(self, node_in=48, edge_in=46, dim=192):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(node_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )

    def forward(self, node_x, edge_x, edge_index, centroids, keep_mask=None):
        h = self.node_enc(node_x)
        e = self.edge_enc(edge_x)
        u, v = edge_index[0], edge_index[1]
        inp = torch.cat([h[u] + h[v], (h[u] - h[v]).abs(), e], dim=-1)
        return {"edge_logits": self.mlp(inp).squeeze(-1)}


class GlobalRelationalModel(nn.Module):
    """Arm 1: Full-Volume 6-Layer Edge-Biased Graph Transformer (NO object queries)."""

    def __init__(self, node_in=48, edge_in=46, dim=192, layers=6):
        super().__init__()
        self.enc = SharedGraphEncoder(node_in, edge_in, dim=dim, layers=layers, heads=6, dropout=0.15)
        self.edge_head = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )

    def forward(self, node_x, edge_x, edge_index, centroids, keep_mask=None):
        h, e = self.enc(node_x, edge_x, edge_index, centroids)
        u, v = edge_index[0], edge_index[1]
        inp = torch.cat([h[u] + h[v], (h[u] - h[v]).abs(), e], dim=-1)
        return {"edge_logits": self.edge_head(inp).squeeze(-1)}


class ObjectQueryGraphModel(nn.Module):
    """Arm 2: EXACT SAME 6-layer encoder + K=96 kMaX-style Object Queries over the full 128-slice graph."""

    def __init__(self, node_in=48, edge_in=46, dim=192, layers=6, num_queries=96, q_layers=4):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        self.enc = SharedGraphEncoder(node_in, edge_in, dim=dim, layers=layers, heads=6, dropout=0.15)
        self.q_prior = nn.Embedding(num_queries, dim)
        self.node_k = nn.ModuleList(nn.Linear(dim, dim) for _ in range(q_layers))
        self.node_v = nn.ModuleList(nn.Linear(dim, dim) for _ in range(q_layers))
        self.q_proj = nn.ModuleList(nn.Linear(dim, dim) for _ in range(q_layers))
        self.q_sa = nn.ModuleList(nn.MultiheadAttention(dim, 6, dropout=0.1, batch_first=True) for _ in range(q_layers))
        self.q_n1 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(q_layers))
        self.q_n2 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(q_layers))
        self.q_n3 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(q_layers))
        self.q_ffn = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 2, dim))
            for _ in range(q_layers)
        )
        self.mask_embed = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.node_mask_proj = nn.Linear(dim, dim)
        self.q_cls = nn.Linear(dim, 2)  # [is_mito_object, no_object]
        self.bg_slot = nn.Parameter(torch.randn(1, dim) * 0.02)

        # Symmetric edge head combining encoder (h, e) + explicit object-query summaries & co-membership!
        self.edge_head = nn.Sequential(
            nn.Linear(dim * 5 + 2, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )
        # Separate optional node BG head informed by object summary (only used in Arm 2c!)
        self.joint_bg_head = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    @torch.no_grad()
    def _fps_indices(self, centroids, k):
        """Deterministic 3D farthest-point sampling (100% GT-free) to seed object queries across the volume."""
        n = centroids.shape[0]
        if n <= k:
            idx = torch.arange(n, device=centroids.device)
            if n < k:
                pad = torch.arange(k - n, device=centroids.device) % n
                idx = torch.cat([idx, pad], dim=0)
            return idx
        # Start from the node closest to volume center for determinism
        center = centroids.mean(dim=0, keepdim=True)
        cur = int(((centroids - center) ** 2).sum(-1).argmin().item())
        chosen = [cur]
        min_d = ((centroids - centroids[cur:cur + 1]) ** 2).sum(-1)
        for _ in range(k - 1):
            nxt = int(min_d.argmax().item())
            chosen.append(nxt)
            d_new = ((centroids - centroids[nxt:nxt + 1]) ** 2).sum(-1)
            min_d = torch.minimum(min_d, d_new)
        return torch.tensor(chosen, dtype=torch.long, device=centroids.device)

    def forward(self, node_x, edge_x, edge_index, centroids, keep_mask=None):
        h, e = self.enc(node_x, edge_x, edge_index, centroids)
        n = h.shape[0]
        seed_idx = self._fps_indices(centroids, self.num_queries)
        q = h[seed_idx] + self.q_prior.weight  # [K, D]

        q_stages = []
        nf = self.node_mask_proj(h)  # [N, D]
        for l_i in range(len(self.q_sa)):
            # kMaX-style cluster-wise assignment: softmax OVER QUERIES per node!
            logits_nk = (self.node_k[l_i](h) @ self.q_proj[l_i](q).T) / math.sqrt(self.dim)  # [N, K]
            assign_nk = logits_nk.softmax(dim=-1)  # each node distributes mass across K queries
            # Normalize per query to aggregate assigned node summaries
            denom = assign_nk.sum(dim=0, keepdim=True).clamp_min(1e-4)  # [1, K]
            q_agg = (assign_nk.T @ self.node_v[l_i](h)) / denom.T  # [K, D]
            q = self.q_n1[l_i](q + q_agg)
            sa_out = self.q_sa[l_i](q[None], q[None], q[None], need_weights=False)[0][0]
            q = self.q_n2[l_i](q + sa_out)
            q = self.q_n3[l_i](q + self.q_ffn[l_i](q))

            me = self.mask_embed(q)  # [K, D]
            m_logits = (nf @ me.T) / math.sqrt(self.dim)  # [N, K]
            bg_l = (nf @ self.bg_slot.T) / math.sqrt(self.dim)  # [N, 1]
            q_stages.append({"mask_logits": m_logits, "bg_logit": bg_l, "cls_logits": self.q_cls(q), "q": q})

        last = q_stages[-1]
        # Full K+1 categorical assignment [N, K+1] where col 0 is background slot
        cat_l = torch.cat([last["bg_logit"], last["mask_logits"]], dim=-1)  # [N, K+1]
        p_all = cat_l.softmax(dim=-1)
        p_obj = p_all[:, 1:]  # [N, K]
        # Object-level summary attached to each node
        q_node = p_obj @ last["q"]  # [N, D]

        u, v = edge_index[0], edge_index[1]
        # Co-membership probability across object queries (excluding bg slot!)
        co_mem = (p_obj[u] * p_obj[v]).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
        co_logit = torch.log(co_mem / (1.0 - co_mem))
        q_cos = F.cosine_similarity(q_node[u], q_node[v], dim=-1, eps=1e-6)

        e_inp = torch.cat([
            h[u] + h[v], (h[u] - h[v]).abs(), e,
            q_node[u] + q_node[v], (q_node[u] - q_node[v]).abs(),
            co_logit[:, None], q_cos[:, None],
        ], dim=-1)
        edge_logits = self.edge_head(e_inp).squeeze(-1)
        joint_bg_logit = self.joint_bg_head(torch.cat([h, q_node], dim=-1)).squeeze(-1)

        return {
            "edge_logits": edge_logits,
            "q_stages": q_stages,
            "cat_logits": cat_l,
            "joint_bg_logit": joint_bg_logit,
        }


# ---------------- Losses & Evaluation ---------------- #

def compute_edge_loss(edge_logits, edge_same_gt, node_maj_gt, edge_index):
    """Balanced BCE over candidate edges (only edges where at least one endpoint is GT fg or both)."""
    u, v = edge_index[0], edge_index[1]
    # Supervise all edges between foreground nodes (hardest & most relevant) + 0.3x edges involving bg nodes
    both_fg = (node_maj_gt[u] > 0) & (node_maj_gt[v] > 0)
    y = edge_same_gt.float()
    pos_cnt = y[both_fg].sum().clamp_min(1.0)
    neg_cnt = (1.0 - y[both_fg]).sum().clamp_min(1.0)
    pw = (neg_cnt / pos_cnt).clamp(0.5, 4.0)
    bce_all = F.binary_cross_entropy_with_logits(edge_logits, y, pos_weight=pw, reduction="none")
    w = torch.where(both_fg, 1.0, 0.25)
    return (bce_all * w).sum() / w.sum().clamp_min(1.0)


def compute_query_set_loss(q_stages, node_maj_gt, node_vols):
    """Volume-weighted Hungarian 1-to-1 set matching loss + categorical partition loss over supervoxel nodes."""
    device = node_maj_gt.device
    gids = torch.unique(node_maj_gt)
    gids = gids[gids > 0]
    n_nodes = len(node_maj_gt)
    vol_w = node_vols.float().clamp_min(1.0).sqrt()
    vol_w = vol_w / vol_w.mean().clamp_min(1e-4)

    if len(gids) == 0:
        return sum(
            F.cross_entropy(st["cls_logits"], torch.ones(st["cls_logits"].shape[0], dtype=torch.long, device=device))
            for st in q_stages
        )

    truth = (node_maj_gt[:, None] == gids[None, :]).float()  # [N, G]
    losses = []
    for st in q_stages:
        ml = st["mask_logits"]  # [N, K]
        cl = st["cls_logits"]   # [K, 2]
        bg = st["bg_logit"]     # [N, 1]
        k_cnt = ml.shape[1]

        with torch.no_grad():
            prob = ml.sigmoid()  # [N, K]
            # Weighted Dice cost [K, G]
            inter = (prob * vol_w[:, None]).T @ truth  # [K, G]
            denom = (prob * vol_w[:, None]).sum(0)[:, None] + (truth * vol_w[:, None]).sum(0)[None, :]
            dice_cost = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            bce_cost = (F.softplus(-ml).T @ truth + F.softplus(ml).T @ (1.0 - truth)) / max(n_nodes, 1)
            cls_p = cl.softmax(-1)[:, 0:1]
            cost = -1.5 * cls_p + 4.0 * bce_cost + 4.0 * dice_cost
            qi_np, gi_np = linear_sum_assignment(cost.cpu().numpy())
            qi = torch.as_tensor(qi_np, dtype=torch.long, device=device)
            gi = torch.as_tensor(gi_np, dtype=torch.long, device=device)

        cls_t = torch.ones(k_cnt, dtype=torch.long, device=device)
        cls_t[qi] = 0
        l_cls = F.cross_entropy(cl, cls_t, weight=cl.new_tensor([1.0, 0.35]))

        ml_m = ml[:, qi]       # [N, M]
        tr_m = truth[:, gi]    # [N, M]
        l_bce = (F.binary_cross_entropy_with_logits(ml_m, tr_m, reduction="none") * vol_w[:, None]).mean()
        pm = ml_m.sigmoid()
        inter_m = (pm * tr_m * vol_w[:, None]).sum(0)
        denom_m = ((pm + tr_m) * vol_w[:, None]).sum(0)
        l_dice = (1.0 - (2.0 * inter_m + 1.0) / (denom_m + 1.0)).mean()

        # Categorical partition loss over all nodes: [bg_slot, matched queries]
        part_t = torch.zeros(n_nodes, dtype=torch.long, device=device)
        for m_i in range(len(gi)):
            part_t[node_maj_gt == gids[gi[m_i]]] = m_i + 1
        cat_m = torch.cat([bg, ml_m], dim=-1)  # [N, M+1]
        l_part = (F.cross_entropy(cat_m, part_t, reduction="none") * vol_w).mean()

        losses.append(1.0 * l_cls + 2.0 * l_bce + 2.0 * l_dice + 1.0 * l_part)
    return torch.stack(losses).mean()


def prepare_tensors(g, device, augment=False):
    nx = torch.from_numpy(g["node_feats"]).float().to(device)
    ex = torch.from_numpy(g["edge_feats"]).float().to(device)
    ei = torch.from_numpy(g["edge_index"]).long().to(device)
    ce = torch.from_numpy(g["node_centroids"]).float().to(device)
    nv = torch.from_numpy(g["node_vols"]).float().to(device)
    mg = torch.from_numpy(g["node_maj_gt"]).long().to(device)
    eg = torch.from_numpy(g["edge_same_gt"]).long().to(device)
    if augment:
        # Mild feature/probability jitter to counter frozen-UNet train-vs-val sharpness gap
        nx = nx + torch.randn_like(nx) * 0.04
        if ex.shape[0] > 0:
            ex = ex + torch.randn_like(ex) * 0.04
        # Random 3D flip/rotation of normalized centroid coordinates (preserves relative distances)
        if random.random() < 0.5:
            ce[:, 0] = 128.0 - ce[:, 0]
            nx[:, 41] = 1.0 - nx[:, 41]
        if random.random() < 0.5:
            ce[:, 1] = 512.0 - ce[:, 1]
            nx[:, 42] = 1.0 - nx[:, 42]
        if random.random() < 0.5:
            ce[:, 2] = 512.0 - ce[:, 2]
            nx[:, 43] = 1.0 - nx[:, 43]
    return nx, ex, ei, ce, nv, mg, eg


@torch.no_grad()
def eval_partition_on_split(graphs, vol_cache, keep_masks, edge_probs_list, beta=0.0):
    rows = []
    for g, km, ep in zip(graphs, keep_masks, edge_probs_list):
        p = np.clip(ep, 1e-5, 1.0 - 1e-5)
        w = np.log(p / (1.0 - p)) - beta
        node_ids = solve_gaec_kl(g["n_sv"], g["edge_index"], w, km)
        sv, gt = vol_cache[g["name"]]
        lut = np.zeros(g["n_sv"] + 1, dtype=np.int32)
        lut[1:] = node_ids
        pred = lut[sv]
        sc = truth_score_fast(pred, gt)
        rows.append({"name": g["name"], **sc})
    gt_t = sum(r["gt"] for r in rows)
    pr_t = sum(r["pred"] for r in rows)
    tp_t = sum(r["tp"] for r in rows)
    return {
        "f1": round(2.0 * tp_t / max(gt_t + pr_t, 1), 4),
        "tp": tp_t, "fp": pr_t - tp_t, "fn": gt_t - tp_t,
        "merges": sum(r["merges"] for r in rows),
        "splits": sum(r["splits"] for r in rows),
        "mean_fg_dice": round(float(np.mean([r["fg_dice"] for r in rows])), 4),
        "per_case": rows,
    }


@torch.no_grad()
def eval_direct_query_on_split(graphs, vol_cache, keep_masks, cat_logits_list, q_cls_list, cls_th=0.35):
    rows = []
    for g, km, cat_l, q_cls in zip(graphs, keep_masks, cat_logits_list, q_cls_list):
        # Assign each surviving node to highest-scoring active object query
        active_q = q_cls > cls_th  # [K]
        obj_l = cat_l[:, 1:]       # [N, K]
        node_ids = np.zeros(g["n_sv"], dtype=np.int32)
        if active_q.any():
            masked_l = np.where(active_q[None, :], obj_l, -1e9)
            win = masked_l.argmax(axis=1) + 1
            node_ids = np.where(km, win, 0).astype(np.int32)
            # Compact IDs
            u_ids = [int(x) for x in np.unique(node_ids) if x > 0]
            rmap = {u: i + 1 for i, u in enumerate(u_ids)}
            node_ids = np.array([rmap.get(int(x), 0) for x in node_ids], dtype=np.int32)
        sv, gt = vol_cache[g["name"]]
        lut = np.zeros(g["n_sv"] + 1, dtype=np.int32)
        lut[1:] = node_ids
        pred = lut[sv]
        sc = truth_score_fast(pred, gt)
        rows.append({"name": g["name"], **sc})
    gt_t = sum(r["gt"] for r in rows)
    pr_t = sum(r["pred"] for r in rows)
    tp_t = sum(r["tp"] for r in rows)
    return {
        "f1": round(2.0 * tp_t / max(gt_t + pr_t, 1), 4),
        "tp": tp_t, "fp": pr_t - tp_t, "fn": gt_t - tp_t,
        "merges": sum(r["merges"] for r in rows),
        "splits": sum(r["splits"] for r in rows),
        "mean_fg_dice": round(float(np.mean([r["fg_dice"] for r in rows])), 4),
        "per_case": rows,
    }


def train_shared_bg(train_g, val_g, device, seed=17, epochs=80):
    set_seed(seed)
    model = SharedNodeBGModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc = -1.0
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_g)))
        random.shuffle(order)
        for i in order:
            nx, ex, ei, ce, nv, mg, _ = prepare_tensors(train_g[i], device, augment=True)
            y = (mg > 0).float()
            logits = model(nx, ex, ei, ce)
            # Mild pos/neg weighting for bg rejection precision
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            tot_tp = tot_fp = tot_fn = 0
            with torch.no_grad():
                for g in val_g:
                    nx, ex, ei, ce, _, mg, _ = prepare_tensors(g, device, augment=False)
                    p = model(nx, ex, ei, ce).sigmoid() >= 0.5
                    y = mg > 0
                    tot_tp += int((p & y).sum())
                    tot_fp += int((p & (~y)).sum())
                    tot_fn += int(((~p) & y).sum())
            f1_n = 2.0 * tot_tp / max(2 * tot_tp + tot_fp + tot_fn, 1)
            if f1_n > best_acc:
                best_acc = f1_n
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()

    # Select BG probability threshold strictly on val node F1
    val_probs = []
    with torch.no_grad():
        for g in val_g:
            nx, ex, ei, ce, _, mg, _ = prepare_tensors(g, device, augment=False)
            val_probs.append((model(nx, ex, ei, ce).sigmoid().cpu().numpy(), (g["node_maj_gt"] > 0)))
    best_th, best_f1 = 0.5, -1.0
    for th in (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75):
        tp = sum(int(((p >= th) & y).sum()) for p, y in val_probs)
        fp = sum(int(((p >= th) & (~y)).sum()) for p, y in val_probs)
        fn = sum(int(((p < th) & y).sum()) for p, y in val_probs)
        f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return model, best_th, best_f1


@torch.no_grad()
def predict_bg_masks(bg_model, graphs, th, device):
    bg_model.eval()
    masks = []
    for g in graphs:
        nx, ex, ei, ce, _, _, _ = prepare_tensors(g, device, augment=False)
        p = bg_model(nx, ex, ei, ce).sigmoid().cpu().numpy()
        masks.append(p >= th)
    return masks


def train_one_arm(arm_name, train_g, val_g, vol_cache, val_km, device, seed, epochs=120):
    set_seed(seed)
    if arm_name == "local_edge":
        model = LocalEdgeModel().to(device)
    elif arm_name == "global_rel":
        model = GlobalRelationalModel().to(device)
    else:
        model = ObjectQueryGraphModel().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_f1 = -1.0
    best_beta = 0.0
    best_sd = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_g)))
        random.shuffle(order)
        for i in order:
            nx, ex, ei, ce, nv, mg, eg = prepare_tensors(train_g[i], device, augment=True)
            if ei.shape[1] == 0:
                continue
            out = model(nx, ex, ei, ce)
            loss = compute_edge_loss(out["edge_logits"], eg, mg, ei)
            if "q_stages" in out:
                loss = loss + 0.5 * compute_query_set_loss(out["q_stages"], mg, nv)
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(out["joint_bg_logit"], (mg > 0).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep in (20, 40, 60, 80, 100, 120):
            model.eval()
            val_ep = []
            with torch.no_grad():
                for g in val_g:
                    nx, ex, ei, ce, _, _, _ = prepare_tensors(g, device, augment=False)
                    out = model(nx, ex, ei, ce)
                    val_ep.append(out["edge_logits"].sigmoid().cpu().numpy())
            # Sweep beta strictly on val!
            ep_best_f1, ep_best_b = -1.0, 0.0
            for b in (-0.8, -0.4, 0.0, 0.4, 0.8, 1.2):
                sc = eval_partition_on_split(val_g, vol_cache, val_km, val_ep, beta=b)
                if sc["f1"] > ep_best_f1:
                    ep_best_f1, ep_best_b = sc["f1"], b
            if ep_best_f1 > best_val_f1:
                best_val_f1, best_beta, best_ep = ep_best_f1, ep_best_b, ep
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return model, best_beta, best_val_f1, best_ep


@torch.no_grad()
def predict_arm_outputs(model, graphs, device):
    model.eval()
    ep_list, cat_list, cls_list, jbg_list = [], [], [], []
    for g in graphs:
        nx, ex, ei, ce, _, _, _ = prepare_tensors(g, device, augment=False)
        out = model(nx, ex, ei, ce)
        ep_list.append(out["edge_logits"].sigmoid().cpu().numpy())
        if "cat_logits" in out:
            cat_list.append(out["cat_logits"].cpu().numpy())
            cls_list.append(out["q_stages"][-1]["cls_logits"].softmax(-1)[:, 0].cpu().numpy())
            jbg_list.append(out["joint_bg_logit"].sigmoid().cpu().numpy())
    return ep_list, cat_list, cls_list, jbg_list


def main():
    t0 = time.monotonic()
    device = torch.device("cuda")
    g_dir = Path("/tmp/stage2_sv_graphs_beta")
    train_g = torch.load(g_dir / "train_graphs.pt", weights_only=False)
    val_g = torch.load(g_dir / "val_graphs.pt", weights_only=False)
    test_c_g = torch.load(g_dir / "test_center_graphs.pt", weights_only=False)
    test_u_g = torch.load(g_dir / "test_unseen_graphs.pt", weights_only=False)

    # Preload evaluation volumes into RAM once for fast exact Truth.score evaluation
    vol_cache = {}
    for glist in (val_g, test_c_g, test_u_g):
        for g in glist:
            z = np.load(g["vol_path"])
            vol_cache[g["name"]] = (z["sv"].astype(np.int32), z["gt"].astype(np.int32))
    print(f"Loaded graphs: train={len(train_g)}, val={len(val_g)}, test_center={len(test_c_g)}, test_unseen={len(test_u_g)}", flush=True)

    # Step 1: Train ONE shared BG node classifier (identical keep_mask for all grouping arms!)
    bg_model, bg_th, bg_val_node_f1 = train_shared_bg(train_g, val_g, device, seed=17, epochs=80)
    val_km = predict_bg_masks(bg_model, val_g, bg_th, device)
    tc_km = predict_bg_masks(bg_model, test_c_g, bg_th, device)
    tu_km = predict_bg_masks(bg_model, test_u_g, bg_th, device)

    def bg_stats(glist, kms):
        tp = sum(int((km & (g["node_maj_gt"] > 0)).sum()) for g, km in zip(glist, kms))
        fp = sum(int((km & (g["node_maj_gt"] == 0)).sum()) for g, km in zip(glist, kms))
        fn = sum(int(((~km) & (g["node_maj_gt"] > 0)).sum()) for g, km in zip(glist, kms))
        return {"node_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4), "tp": tp, "fp": fp, "fn": fn}

    bg_report = {
        "val_selected_th": bg_th,
        "val_node_stats": bg_stats(val_g, val_km),
        "test_center_node_stats": bg_stats(test_c_g, tc_km),
        "test_unseen_node_stats": bg_stats(test_u_g, tu_km),
    }
    print("Shared BG classifier:", json.dumps(bg_report), flush=True)

    # Compute exact gap6 oracle ceilings under (no_bg, shared_learned_bg, gt_bg) on val / test_center / test_unseen
    oracles = {}
    for sp_name, glist, learned_km in (("val", val_g, val_km), ("test_center", test_c_g, tc_km), ("test_unseen", test_u_g, tu_km)):
        gt_ep = [g["edge_same_gt"].astype(np.float32) for g in glist]
        no_km = [np.ones(g["n_sv"], dtype=bool) for g in glist]
        gt_km = [g["node_maj_gt"] > 0 for g in glist]
        oracles[sp_name] = {
            "gap6_keep_bg": eval_partition_on_split(glist, vol_cache, no_km, gt_ep, beta=0.0),
            "gap6_shared_learned_bg": eval_partition_on_split(glist, vol_cache, learned_km, gt_ep, beta=0.0),
            "gap6_gt_bg": eval_partition_on_split(glist, vol_cache, gt_km, gt_ep, beta=0.0),
        }
    print("Gap6 Oracle ceilings (val/tc/tu):", {
        sp: {k: v["f1"] for k, v in d.items()} for sp, d in oracles.items()
    }, flush=True)

    seeds = (17, 42, 53)
    results = {"shared_bg": bg_report, "oracles_gap6": oracles, "seeds": list(seeds), "arms": {}}

    for arm in ("local_edge", "global_rel", "obj_query_part"):
        seed_rows = []
        direct_rows = []
        jbg_rows = []
        for s in seeds:
            ts = time.monotonic()
            model, beta, val_f1, best_ep = train_one_arm(arm, train_g, val_g, vol_cache, val_km, device, seed=s, epochs=120)
            v_ep, v_cat, v_cls, v_jbg = predict_arm_outputs(model, val_g, device)
            tc_ep, tc_cat, tc_cls, tc_jbg = predict_arm_outputs(model, test_c_g, device)
            tu_ep, tu_cat, tu_cls, tu_jbg = predict_arm_outputs(model, test_u_g, device)

            sc_val = eval_partition_on_split(val_g, vol_cache, val_km, v_ep, beta=beta)
            sc_tc = eval_partition_on_split(test_c_g, vol_cache, tc_km, tc_ep, beta=beta)
            sc_tu = eval_partition_on_split(test_u_g, vol_cache, tu_km, tu_ep, beta=beta)
            # Also evaluate WITHOUT BG filter (keep all SVs) to isolate BG vs grouping contribution!
            sc_tc_nobg = eval_partition_on_split(
                test_c_g, vol_cache, [np.ones(g["n_sv"], dtype=bool) for g in test_c_g], tc_ep, beta=beta
            )
            sc_tu_nobg = eval_partition_on_split(
                test_u_g, vol_cache, [np.ones(g["n_sv"], dtype=bool) for g in test_u_g], tu_ep, beta=beta
            )
            row = {
                "seed": s, "best_ep": best_ep, "val_beta": beta, "elapsed_s": round(time.monotonic() - ts, 1),
                "val": sc_val, "test_center": sc_tc, "test_center_no_bg_filter": sc_tc_nobg,
                "test_unseen": sc_tu, "test_unseen_no_bg_filter": sc_tu_nobg,
            }
            seed_rows.append(row)
            print(
                f"[{arm} s={s}] ep={best_ep} beta={beta:+.1f} | val={sc_val['f1']:.4f} | "
                f"test_center={sc_tc['f1']:.4f} (noBG={sc_tc_nobg['f1']:.4f}, M={sc_tc['merges']}, S={sc_tc['splits']}) | "
                f"test_unseen={sc_tu['f1']:.4f} (noBG={sc_tu_nobg['f1']:.4f}, M={sc_tu['merges']}, S={sc_tu['splits']})",
                flush=True,
            )

            if arm == "obj_query_part":
                # Arm 2b: Direct kMaX assignment readout (select cls_th strictly on val)
                b_cth, b_df1 = 0.35, -1.0
                for cth in (0.15, 0.25, 0.35, 0.45, 0.55):
                    dsc = eval_direct_query_on_split(val_g, vol_cache, val_km, v_cat, v_cls, cls_th=cth)
                    if dsc["f1"] > b_df1:
                        b_df1, b_cth = dsc["f1"], cth
                d_val = eval_direct_query_on_split(val_g, vol_cache, val_km, v_cat, v_cls, cls_th=b_cth)
                d_tc = eval_direct_query_on_split(test_c_g, vol_cache, tc_km, tc_cat, tc_cls, cls_th=b_cth)
                d_tu = eval_direct_query_on_split(test_u_g, vol_cache, tu_km, tu_cat, tu_cls, cls_th=b_cth)
                direct_rows.append({"seed": s, "val_cls_th": b_cth, "val": d_val, "test_center": d_tc, "test_unseen": d_tu})
                print(
                    f"[obj_query_direct s={s}] cls_th={b_cth} | val={d_val['f1']:.4f} | "
                    f"test_center={d_tc['f1']:.4f} (M={d_tc['merges']}, S={d_tc['splits']}) | "
                    f"test_unseen={d_tu['f1']:.4f}",
                    flush=True,
                )

                # Arm 2c: Object-query refined BG filter + same partition readout (select jbg_th strictly on val)
                b_jth, b_jf1 = 0.5, -1.0
                for jth in (0.35, 0.45, 0.50, 0.55, 0.65):
                    jkm = [p >= jth for p in v_jbg]
                    jsc = eval_partition_on_split(val_g, vol_cache, jkm, v_ep, beta=beta)
                    if jsc["f1"] > b_jf1:
                        b_jf1, b_jth = jsc["f1"], jth
                j_val = eval_partition_on_split(val_g, vol_cache, [p >= b_jth for p in v_jbg], v_ep, beta=beta)
                j_tc = eval_partition_on_split(test_c_g, vol_cache, [p >= b_jth for p in tc_jbg], tc_ep, beta=beta)
                j_tu = eval_partition_on_split(test_u_g, vol_cache, [p >= b_jth for p in tu_jbg], tu_ep, beta=beta)
                jbg_rows.append({"seed": s, "val_jbg_th": b_jth, "val": j_val, "test_center": j_tc, "test_unseen": j_tu})
                print(
                    f"[obj_query_joint_bg s={s}] jbg_th={b_jth} | val={j_val['f1']:.4f} | "
                    f"test_center={j_tc['f1']:.4f} | test_unseen={j_tu['f1']:.4f}",
                    flush=True,
                )

        def summarize(rlist):
            out_s = {}
            for sp in ("val", "test_center", "test_unseen"):
                f1s = [r[sp]["f1"] for r in rlist]
                ms = [r[sp]["merges"] for r in rlist]
                ss = [r[sp]["splits"] for r in rlist]
                out_s[sp] = {
                    "f1_mean": round(float(np.mean(f1s)), 4),
                    "f1_std": round(float(np.std(f1s)), 4),
                    "f1_seeds": f1s,
                    "merges_mean": round(float(np.mean(ms)), 1),
                    "splits_mean": round(float(np.mean(ss)), 1),
                }
            return out_s

        results["arms"][arm] = {"summary": summarize(seed_rows), "per_seed": seed_rows}
        if arm == "obj_query_part":
            results["arms"]["obj_query_direct"] = {"summary": summarize(direct_rows), "per_seed": direct_rows}
            results["arms"]["obj_query_joint_bg"] = {"summary": summarize(jbg_rows), "per_seed": jbg_rows}

    results["total_elapsed_s"] = round(time.monotonic() - t0, 1)
    out_path = Path("/home/yaqi.sun/Documents/Codex/2026-11-12/nucleus-3d-query-query-2/query-repo/outputs/mito-3d-stage2-supervoxel-20261202/stage2_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    for k, v in results["arms"].items():
        print(k, json.dumps(v["summary"]), flush=True)


if __name__ == "__main__":
    main()
