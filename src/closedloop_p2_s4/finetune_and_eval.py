#!/usr/bin/env python3
"""Warm-start fine-tune softplus reg_pred (4 epochs, frozen encoder) + 3-mode UAV closed-loop benchmark."""
import json
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

DST = "/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop"
sys.path.insert(0, DST)

from p2_block_detector import V0BaseClosedLoopDetector
from train_eval_exp1_closedloop import (
    SeqDetDataset,
    collate_det,
    collect_records,
    compute_det_loss,
    run_3mode_benchmark,
    seed_everything,
)

seed_everything(42)
device = torch.device("cuda")
tr, va, nc = collect_records("seadronessee", "/content/data/seadronessee", 1800, 355)
train_ds = SeqDetDataset(tr, img_size=(1024, 768), num_classes=nc, dataset_type="seadronessee", augment=True)
val_ds = SeqDetDataset(va, img_size=(1024, 768), num_classes=nc, dataset_type="seadronessee", augment=False)
train_loader = DataLoader(
    train_ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_det, drop_last=True
)

model = V0BaseClosedLoopDetector(
    num_classes=nc, dim=64, head_dim=128, head_convs=4, use_radar_gate=False, pretrained=False
).to(device)
ckpt = torch.load(f"{DST}/weights/exp1_v0base_seadronessee.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model"], strict=True)

# Reset ONLY reg_pred so softplus starts cleanly with bias=2.5 while keeping trained S2/obj/cls weights!
nn.init.normal_(model.p2_head.reg_pred.weight, std=0.01)
nn.init.constant_(model.p2_head.reg_pred.bias, 2.5)

for p in model.encoder.parameters():
    p.requires_grad = False
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=1e-5)
scaler = torch.amp.GradScaler("cuda")

for ep in range(1, 5):
    model.train()
    tot_l, st = 0.0, 0
    t0 = time.perf_counter()
    for batch in train_loader:
        img = batch["image"].to(device, non_blocking=True)
        rad = torch.zeros_like(batch["radar5"].to(device, non_blocking=True))
        bt = {k: batch[k].to(device, non_blocking=True) for k in ["act_gt", "obj_gt", "reg_gt", "cls_gt", "pos_mask"]}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(img, rad)
            loss = compute_det_loss(out, bt)
            pos = bt["pos_mask"] > 0.5
            if pos.any():
                p_r = out["reg_pred"].float().permute(0, 2, 3, 1)[pos]
                g_r = bt["reg_gt"].float().permute(0, 2, 3, 1)[pos]
                loss = loss + 0.25 * F.smooth_l1_loss(p_r, g_r)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        tot_l += float(loss.item())
        st += 1
    sched.step()
    print(f"[FineTune reg_pred] Ep {ep}/4 | loss={tot_l/max(st,1):.4f} | time={time.perf_counter()-t0:.1f}s", flush=True)

wpath = f"{DST}/weights/exp1_v0base_seadronessee_fixed.pth"
torch.save({"model": model.state_dict()}, wpath)

all_reports = {}
for athr in [0.15, 0.30, 0.45, 0.60]:
    rep = run_3mode_benchmark(
        model, val_ds, device, use_radar=False,
        act_thresh=athr, tile_size=32, halo=4,
        score_thresh=0.30, wakeup_interval=10,
    )
    all_reports[f"act_thr_{athr:.2f}"] = rep
    m1, m2, m3 = rep["mode1_dense"], rep["mode2_sparse_nofb"], rep["mode3_sparse_closedloop"]
    acc = rep["miss_and_recovery_accounting"]
    print(
        f"\n=== BENCHMARK [seadronessee 1024x768 | score_thr=0.30 | act_thr={athr:.2f}] ===\n"
        f"  Mode1 Dense      : Rec={m1['recall']:.4f} SmRec={m1['small_recall']:.4f} Prec={m1['precision']:.4f} F1={m1['f1']:.4f} | P2={m1['p2_mean_ms']}ms ({m1['p2_gflops']}G) | E2E Mean={m1['latency']['mean_ms']}ms P95={m1['latency']['p95_ms']}ms\n"
        f"  Mode2 SparseNoFB : Rec={m2['recall']:.4f} SmRec={m2['small_recall']:.4f} Prec={m2['precision']:.4f} F1={m2['f1']:.4f} | Tiles={m2['active_tile_pct']}% | P2={m2['p2_mean_ms']}ms ({m2['p2_speedup']}x, -{m2['p2_gflops_saved_pct']}% GFLOPs) | E2E Mean={m2['latency']['mean_ms']}ms P95={m2['latency']['p95_ms']}ms ({m2['speedup_vs_dense']}x)\n"
        f"  Mode3 ClosedLoop : Rec={m3['recall']:.4f} SmRec={m3['small_recall']:.4f} Prec={m3['precision']:.4f} F1={m3['f1']:.4f} | Tiles={m3['active_tile_pct']}% | P2={m3['p2_mean_ms']}ms ({m3['p2_speedup']}x, -{m3['p2_gflops_saved_pct']}% GFLOPs) S4={m3['s4_mean_ms']}ms | E2E Mean={m3['latency']['mean_ms']}ms P95={m3['latency']['p95_ms']}ms ({m3['speedup_vs_dense']}x, +{m3['extra_ms_over_m2']}ms)\n"
        f"  Miss & Recovery  : M1_hit={acc['m1_detected']}/{acc['gt_total']} | Missed_by_M2={acc['missed_by_m2_vs_m1']} | Recovered_by_M3={acc['recovered_by_m3']} ({acc['recovery_rate_pct']}%) | SmallMissed={acc['small_missed_by_m2']} -> SmallRecov={acc['small_recovered_by_m3']}",
        flush=True,
    )

out_json = f"{DST}/results/exp1_closedloop_seadronessee_report.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(all_reports, f, indent=2, ensure_ascii=False)
print("SAVED ->", out_json, flush=True)
