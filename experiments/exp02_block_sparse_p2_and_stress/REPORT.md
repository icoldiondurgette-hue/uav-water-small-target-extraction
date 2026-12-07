# 实验 02：按块稀疏 P2 检测 + S4 闭环三模式验证与高阈值压测

## 1. 实验目的
将定型主干 `v0_base` 接入 4 层 P2 解耦检测头（总参数 `4.90M`）与 S4 时序核验闭环，在真实连续低空航拍视频上验证：
1. **数学等价性**：按块稀疏（开启 `force_full=True`）是否与全图稠密输出完全一致；
2. **常规稀疏收益**：常规阈值（`0.15~0.60`）下能削减多少 P2 算力、是否漏检；
3. **高阈值压测闭环挽救**：强剪枝（`0.75 / 0.85 / 0.92`）导致稀疏漏检时，闭环能否找回小目标；
4. **纯 P2 卷积算子加速比**：`1024×768` 与 `1920×1080` 下 20% 激活块的纯 P2 卷积真实提速。

## 2. 实验设置与复现资产
- **硬件**：NVIDIA L4
- **数据集**：`SeaDronesSee ODv2` 真实连续验证视频片段（354 连续帧、2,486 GT 目标、1,751 小目标 `<32×32 px`，`1024×768`，`tile=32, halo=4`）
- **代码与原始数据**：
  - 代码：`src/closedloop_p2_s4/`（`p2_block_detector.py`, `s4_observability_verifier.py`, `train_eval_exp1_closedloop.py`, `finetune_and_eval.py`, `stress_profile.py`）
  - 整理 CSV：[exp02_3mode_summary.csv](exp02_3mode_summary.csv)、[exp02_p2_conv_profiling.csv](exp02_p2_conv_profiling.csv)
  - 原始 JSON：[exp1_closedloop_seadronessee_report.json](../../results/exp1_closedloop/exp1_closedloop_seadronessee_report.json)、[exp1_closedloop_seadronessee_stress_report.json](../../results/exp1_closedloop/exp1_closedloop_seadronessee_stress_report.json)

## 3. 核心实测结果

### 3.1 三模式核心指标对比（代表阈值 `0.60 / 0.85 / 0.92`）

| `act_thr` | 模式 | 激活块(%) | P2 GFLOPs (省算力%) | Recall | SmallRec | Precision | F1 | Mode2 漏检(小目标) | Mode3 找回(小目标) |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|:---|
| **0.60** | Mode 1 Dense | 100.00 | 108.84 (0.0%) | 0.9006 | 0.9309 | 0.7718 | 0.8313 | — | — |
| **0.60** | Mode 2 SparseNoFB | **19.69** | **33.49 (-69.23%)** | **0.9006** | **0.9309** | 0.7715 | 0.8311 | **0 (0)** | — |
| 0.60 | Mode 3 ClosedLoop | 34.70 | 59.01 (-45.78%) | 0.8982 | 0.9298 | **0.7879** | **0.8395** | 0 (0) | — |
| 0.85 | Mode 2 SparseNoFB | 17.46 | 29.70 (-72.72%) | 0.8998 | 0.9303 | 0.7770 | 0.8339 | 2 (1) | — |
| 0.85 | Mode 3 ClosedLoop | 34.10 | 57.99 (-46.72%) | 0.8982 | 0.9298 | 0.7882 | 0.8396 | 2 (1) | **2/2 (100%) / 1/1 (100%)** |
| **0.92** | Mode 2 SparseNoFB | **14.65** | **24.91 (-77.11%)** | 0.8500 | 0.8744 | 0.7777 | 0.8122 | **127 (100)** | — |
| **0.92** | Mode 3 ClosedLoop | 33.30 | 56.63 (-47.97%) | **0.8926** | **0.9263** | **0.7891** | **0.8377** | 127 (100) | **112/127 (88.2%) / 93/100 (93.0%)** |

### 3.2 纯 P2 卷积算子剖析（NVIDIA L4, 20% 激活块）

| 分辨率 | Dense P2 Mean / P95 | Sparse(20%) P2 Mean / P95 | 纯 P2 提速比 | P2 GFLOPs 削减 |
|:---|---:|---:|---:|---:|
| `1024×768` | `3.49 ms / 3.52 ms` | `1.94 ms / 1.98 ms` | **`1.80×`** | `-70.7%` |
| `1920×1080` | `11.87 ms / 12.20 ms` | **`2.97 ms / 3.02 ms`** | **`4.00×`** | `-66.7%` |

## 4. 结论与引出的下一个问题
- 数学等价性验证通过（`Dense=7 boxes` vs `BlockSparse(force_full=True)=7 boxes`），`act_thr=0.60` 实现 0 漏检削减 `69.23%` P2 计算量，`act_thr=0.92` 下闭环找回 `93%` 小目标漏检。
- **引出实验 03**：Mode 3 同时开了「位置反馈」与「每 10 帧全图巡检」，需做严格 2×2 正交归因拆解。
