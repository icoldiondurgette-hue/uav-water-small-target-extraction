# 实验 06（Exp2b）：轻量 S2 学生续训与预训练 `MobileNetV3-Small` 蒸馏达标实验

## 1. 实验目的与背景
实验 05 表明，在 `1024×768` 下 `v0_base` 的 S2 主干本身占整帧 TensorRT 耗时的 `77%`（`14.89 ms`）。此前探索性 Exp2（从零初始化的 `0.18M` DSConv 学生）虽将 L4 TensorRT 纯 S2 压至 `0.96 ms`，但独立 `eval` 小目标召回落后教师超 `21 pp`（`53.63%` vs `74.86%`）。

本轮（Exp2b）在保留全部 `v0_base` 锁定配置与 Exp2 源产物只读不变的前提下，按两阶段严格验证能否获得**精度追平教师、且参数显著压缩**的轻量 S2 学生：
1. **开跑前双基线复测（`calib`：413 帧 / 2,310 个小目标）**：核对教师 `v0_base`（`0.60 + A`）与旧学生 `S2_best.pth`（`act_thr = 0.75`）与上轮参考值口径一致；
2. **Stage 1（续训旧学生 6 轮）**：显式仅加载 `S2_best.pth` 模型权重（不恢复旧优化器与旧调度），以全新 `AdamW (lr=5e-5 → 1e-6)` 续训 6 轮；
3. **Stage 2（ImageNet 预训练 `MobileNetV3-Small` 学生）**：替换编码器为 `timm` ImageNet 预训练 `mobilenetv3_small_100`（总参 `2.213M`，`S2 = 1.103M` 较教师 `3.79M` 压缩 **`3.44×`**，`P2 = 1.109M` 以教师权重初始化并联合微调），沿用常规 `S2` 蒸馏与 GT 监督（不加 `S3` 难例块加权），先后完成：
   - **1,800 张同架构对照组**（24 轮 = `5,400` 优化步）；
   - **8,930 张官方全量训练集组**（从完全相同的 `seed=42` 确定性初始权重 `stage2_mnv3_init_seed42.pth` 出发，与 `calib / eval / legacy354` 严格零重叠）。

---

## 2. 统一停止条件与评估口径
- **仅在 `calib`（413 帧 / 2,310 小目标）上选权重、选激活阈值与判定早停**：
  - 口径：`1024×768` 输入坐标下标注框面积 `≤ 1024 px²`，类无关一对一匹配 `IoU ≥ 0.50`，`score_thresh = 0.30`，S4 开启，位置反馈与周期全图巡检关闭；
  - 激活阈值在固定 16 点网格 `[0.10, 0.15, ..., 0.85]` 上搜索；
  - **同时满足**：稀疏小目标召回 **`≥ 64.31%`（≥ 1,486 / 2,310）** 且 平均误检 **`≤ 4.26 FP/帧`**；多个阈值达标时选平均激活块最少者，并从磁盘重载权重在 `calib` 上复核一次确认后立即早停；
- **独立 `eval`（412 帧 / 2,303 小目标）**：全程不参与调参，仅在权重与阈值锁定后执行单次最终确认。

---

## 3. 开跑前 `calib` 双基线复测结果

| 模型与配置 | `calib` 类无关小目标召回 | 类感知小目标召回 | 平均误检（FP/帧） | 平均激活块 | A100 PyTorch FP16 P95（单独标注） | 相对上轮参考值偏差 |
|:---|---:|---:|---:|---:|---:|:---|
| 教师 `v0_base`（`0.60 + A`） | **64.76%** (`1,496/2,310`) | 64.07% | **3.886** | 6.74 (`14.03%`) | 22.79 ms | `-0.05 pp` / `+0.014 FP/f`（1 框 FP16 舍入） |
| 旧学生 `S2_best.pth`（`act_thr=0.75`） | **38.44%** (`888/2,310`) | 32.81% | **6.354** | 6.97 (`14.53%`) | 15.37 ms | `0.00 pp`（完全一致） |

原始 JSON：[baseline_calib_check.json](../../results/exp2b_s2_cont_and_mnv3/baseline_calib_check.json)

---

## 4. 三组训练阶段对照结果（`calib`）

| 阶段 / 实验组 | 架构与数据 | 实际轮次 / 步数 | `calib` 稀疏最优表现 | 是否达标 |
|:---|:---|---:|:---|:---:|
| **Stage 1（续训旧学生）** | `0.18M` DSConv（显式初始化自 `S2_best.pth`），1,800 张，`lr=5e-5→1e-6` | 6 ep / 1,350 步 | Ep 02 (`thr=0.40`)：`40.91%` (`945/2,310`)，`FP/f=5.893`，`Tiles=10.20`（无阈值满足 `FP≤4.26`） | 未达标 |
| **Stage 2 对照组（1,800 张）** | ImageNet 预训练 `MobileNetV3-Small`（`2.213M` / `S2=1.103M`），`enc_lr=5e-5, other_lr=2e-4` | 24 ep / 5,400 步 | 召回峰值 Ep 18 (`thr=0.65`)：**`65.54%`** (`1,514/2,310`)，`FP/f=4.683`；FP 达标最优 Ep 12 (`thr=0.70`)：`60.87%` (`1,406/2,310`)，`FP/f=3.988`，`Tiles=6.58` | 未达标（保留对照） |
| **Stage 2 全量组（8,930 张）** | **相同 `seed=42` 初始权重** (`stage2_mnv3_init_seed42.pth`)；官方全量 `train = 8,930` 张（`57,751` 框 / `48,019` 小目标） | **3 ep / 3,348 步**（提前于 5,400 步预算早停） | Ep 03 多个阈值同时达标（`thr=0.75`：`64.89% / 3.959 FP/f / 6.30 块`）；按最少激活块锁定 **`act_thr = 0.85`** | **达标并复核通过** |

- **全量组第 3 轮落盘后重载复核（`calib`, `act_thr = 0.85`）**：
  - 权重：`stage2_full_target_met_ep03.pth`
  - 结果：**`ok = True`** | **类无关小目标召回 = `64.81%` (`1,497 / 2,310`)**（≥ 1,486，追平教师上轮 `64.81%`）| **类感知 = `62.60%`** | **平均误检 = `3.959 FP/帧`**（≤ 4.26）| **平均激活块 = `5.94 / 48`（`12.37%`）**。
- 原始 JSON：[stage1_summary.json](../../results/exp2b_s2_cont_and_mnv3/stage1_summary.json) · [stage2_summary.json](../../results/exp2b_s2_cont_and_mnv3/stage2_summary.json) · [stage2_full_summary.json](../../results/exp2b_s2_cont_and_mnv3/stage2_full_summary.json)

---

## 5. 独立 `eval`（412 帧 / 2,303 个小目标）单次最终确认

| 指标（独立 `eval`，`score_thresh=0.30`, S4 ON, PosFB OFF, Wakeup OFF） | **本次达标学生 (`mnv3_small`, `act_thr=0.85`)** | 自身 Dense 对照 | 教师 `v0_base`（`0.60+A` 参考） | Exp2 旧学生 `S2`（参考） |
|:---|---:|---:|---:|---:|
| **类无关小目标召回** | **73.69%** (`1,697/2,303`) | 73.69% (`1,697/2,303`) | 74.86% | 53.63% |
| **类感知小目标召回** | **72.86%** | 72.86% | — | 50.46% |
| **COCO `AP_small`** | **0.2485** | 0.2483 | 0.2520 | 0.0846 |
| **COCO `AP50_small`** | **0.5761** | 0.5757 | — | — |
| **COCO `AP50`** | **0.5944** | 0.5934 | 0.5794 | — |
| **COCO `mAP50-95`** | **0.2627** | 0.2622 | 0.2569 | — |
| **平均误检（FP/帧）** | **4.816** | 4.850 | 4.97 | — |
| **平均激活块数 / 比例** | **5.77 / 48（12.02%）** | 48.0 / 48（100%） | 6.30 / 48（13.12%） | — |
| **估算 P2 计算量（GFLOPs）** | **20.44**（相对 Dense 削减 **81.22%**） | 108.84 | — | — |
| **小目标预测块覆盖率 / GT 块覆盖率** | **99.94% / 97.61%** | 100% / 100% | — | — |

- **A100 延迟单独标注（NVIDIA A100-SXM4-40GB，PyTorch Eager FP16，GPU 预载图像，严禁与上轮 L4 TensorRT 11.5 P95 直接混比）**：
  - 稀疏（`act_thr = 0.85`）：`e2e_mean = 17.54 ms`，`P50 = 17.31 ms`，**`P95 = 18.98 ms`**，`P99 = 20.11 ms`（分段均值：`S2 12.12 / 取块 0.42 / P2 1.86 / 解码 1.88 / S4 0.94 ms`）；
  - 全图 Dense：`P95 = 17.86 ms`（PyTorch Eager 下轻主干受小算子 launch 开销主导；如需与上轮 L4 `20.49–20.78 ms` P95 直接对比，应导出单文件动态 `K` ONNX 后在同一 **L4 TensorRT 11.5** 配置下复测）。
- 原始 JSON：[final_eval_confirmation.json](../../results/exp2b_s2_cont_and_mnv3/final_eval_confirmation.json) · [master_final_report.json](../../results/exp2b_s2_cont_and_mnv3/master_final_report.json)

---

## 6. 复现代码与模型权重托管（GitHub Release + Google Drive）
- **核心复现代码（本仓库 Git 管理）**：`src/s2_distillation/`
  - `mnv3_student.py`、`verify_baselines_calib.py`、`run_exp2b_train.py`、`train_stage2_full8930.py`、`eval_final_locked.py`、`master_orchestrator_exp2b.py`（以及共享底座 `data_splits.py`、`distill_losses.py`、`eval_metrics.py`、`student_model.py`）
- **模型权重与划分清单（托管于本私有仓库 GitHub Release `exp2b-mnv3-v1.0` 及 Google Drive 双备份）**：
  - 锁定达标权重：`stage2_full_target_met_ep03.pth`（`8.66 MiB`，SHA256: `6f46df75526ece12d501e32859626e4248da2dd3e07277ae41f5c21c80123e30`）
  - 完整可续训断点：`stage2_full_ckpt_ep03.pth`（`25.76 MiB`，SHA256: `c6d2e07c10d0f804f26bbb862785a13421eea7d7e7b71740a570332befa80c5a`）
  - 同起点初始化权重：`stage2_mnv3_init_seed42.pth`（`8.65 MiB`，SHA256: `684753562d924777f26e5372084c39d85660cd6c555cc7c05d6fbea0d35f8c05`）
  - 对照组与 Stage 1 关键权重、全量划分清单 `split_manifest_full8930.json` 及完整 SHA256 见 [docs/WEIGHTS_AND_DATA_MANIFEST.md](../../docs/WEIGHTS_AND_DATA_MANIFEST.md) 与 [configs/assets_sha256.json](../../configs/assets_sha256.json)。
