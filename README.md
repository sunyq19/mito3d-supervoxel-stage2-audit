# MitoEM 2.0 Beta — 3D Atomic Supervoxel & Controlled Stage-2 Grouping Audit

This repository archives the exact scripts and raw JSON evaluation outputs from our falsification-driven Stage-2 study on **MitoEM 2.0 Beta** (`128 × 512 × 512`, isotropic `16 nm`), built on top of a frozen 3D `PlainUNet3DBC` backbone.

> **For full technical details, split-hygiene proofs, 2×2 oracle decomposition, per-seed/per-case counts, and failure-mode anatomy, read [`AUDIT_REPORT.md`](./AUDIT_REPORT.md).**

---

## Executive Summary

1. **Compact 3D EDT-Peak Supervoxels + Stage-2 Graph Partitioning yields large, reproducible gains across all splits** (zero retraining of the frozen 3D U-Net-BC backbone):
   - **`val` (`me2-beta_train01`, 4 disjoint cubes, 289 GTs)**: `U-Net-BC 0.4583` → `global_rel 0.7222 ± 0.0120` (**+26.4 pts**) / `obj_query_part 0.7304 ± 0.0049` (**+27.2 pts**).
   - **`test_center` (3 dev-inspected center crops, 193 GTs)**: `U-Net-BC 0.4826` → `local_edge 0.7396 ± 0.0084` (**+25.7 pts**) / `global_rel 0.7390 ± 0.0091` (**+25.6 pts**). Reference baselines on this crop: `FOCUS-3D 0.636` (GT-relink `0.688`), `μSAM2 APG 0.629`.
   - **`test_unseen` (6 completely unseen outer-Z crops, 382 GTs, ≥32-slice buffer from center)**: `U-Net-BC 0.4650` → `local_edge 0.5955 ± 0.0074` (**+13.1 pts**) / `global_rel 0.6176 ± 0.0277` (**+15.3 pts**).
2. **Under strictly fair controls, explicit Object Queries do NOT beat a fair full-volume relational baseline**:
   - Holding supervoxels, inputs, candidate graph (`1-hop touch + gap <= 6 vox`), shared learned BG filter, and GAEC+KL readout identical, `obj_query_part` (`0.7308` center / `0.6132` unseen) does not outperform `global_rel` (`0.7390` center / `0.6176` unseen).
   - Direct kMaX query readout (`obj_query_direct`) suffered slot collapse (`F1 = 0.0000` on all 3 seeds).
3. **Both learned grouping and learned node BG rejection contribute substantially**:
   - On `test_center`, pure Stage-2 grouping without any BG filter (`noBG`) lifts `0.4826 → 0.6385` (**+15.6 pts**), and the shared learned node BG classifier adds another **+10.1 pts** (`0.6385 → 0.7390`).
   - On `test_unseen`, pure grouping (`noBG`) lifts `0.4650 → 0.5500` (**+8.5 pts**), and shared BG adds **+6.8 pts** (`0.5500 → 0.6176`), with two clearly localized failure cubes (`test02_outer_lo_z255` heavy OOD background, `test03_outer_lo_z200` dense over-segmentation).

---

## Repository Structure

```text
├── AUDIT_REPORT.md                     # Complete expert-audit report (protocol, tables, code line refs, caveats)
├── scripts/                            # Exact executed Python scripts (verbatim)
│   ├── train_me2_bc.py                 # Stage-1 frozen 3D PlainUNet3DBC + marker-controlled watershed baseline
│   ├── diagnose_anatomy.py             # 3-stage voxel flow & Beta 128-slice error anatomy (contact geometry, merges/splits)
│   ├── test_supervoxel_bound.py        # Supervoxel parameter sweep (baseline WS vs tight BD vs EDT peaks d=9/7/5)
│   ├── complete_oracle_2x2.py          # Complete 2×2+gap6 oracle decomposition + exact voxel-support equality audit
│   ├── extract_sv_graphs.py            # Zero-GT 3D EDT supervoxel & gap6 graph + frozen feature extraction (45 cubes)
│   └── train_stage2_sv.py              # 3-seed controlled Stage-2 benchmark (SharedNodeBG + 5 arms + gap6 oracles)
└── results/                            # Exact raw JSON outputs produced by the scripts above
    ├── error_anatomy/
    │   ├── flow_local.json             # 3-stage voxel flow (local checkpoints)
    │   ├── flow_remote.json            # 3-stage voxel flow (FOCUS-3D / CleanQuery / Joint / Decoupled)
    │   ├── beta128_local.json          # Beta 128-slice error anatomy (local)
    │   ├── beta128_remote.json         # Beta 128-slice error anatomy (remote baselines + contact-band deletion test)
    │   ├── supervoxel_upper_bound.json # Supervoxel granularity sweep results
    │   └── oracle_2x2_audit.json       # Complete 6-cell oracle decomposition + voxel-support audit
    └── stage2/
        ├── meta.json                   # Per-split graph counts & exact U-Net-BC baselines on val/test_center/test_unseen
        └── stage2_results.json         # Complete 3-seed per-arm, per-split, per-case metrics & gap6 oracle ceilings
```

## Reproduction Overview

1. **Stage-1 U-Net-BC training** (`scripts/train_me2_bc.py`): Trained on official `me2-beta_train02..04` with `me2-beta_train01` validation, frozen at `/tmp/me2_beta_unet_bc_s09/best.pt`.
2. **2×2 Oracle & Voxel-Support Audit**: `python scripts/complete_oracle_2x2.py` → `results/error_anatomy/oracle_2x2_audit.json`.
3. **Zero-GT Supervoxel Graph Extraction**: `python scripts/extract_sv_graphs.py` → `/tmp/stage2_sv_graphs_beta/{train,val,test_center,test_unseen}_graphs.pt` + `meta.json`.
4. **3-Seed Controlled Stage-2 Benchmark**: `python scripts/train_stage2_sv.py` → `results/stage2/stage2_results.json`.
