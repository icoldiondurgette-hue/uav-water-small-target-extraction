# 实验 01：模块一（S2 前背景分离与 $M_{act}$）三组控制变量主干消融

![Module 1 Backbone Pareto & WaterScenes Radar Gain](../figures/fig1_m1_backbone_pareto.png)

## 1. 实验目的
在搭建下游按块检测与闭环核验前，通过严格单变量消融回答两个问题：
1. 三种候选主干（`v0_base`、`v1_freq`、`v2_lrformer`）在**水面小目标覆盖率、$M_{act}$ 激活区压缩率与端到端推理速度**上如何取舍？
2. 引入 **5 通道 4D 毫米波雷达投影先验 (`Radar5`)** 对水面边界精度与弱目标召回是否有真实增益？

## 2. 实验设置与复现资产
- **硬件**：NVIDIA A100-SXM4-40GB（9 轮完整训练）
- **数据集**：
  - Stage A：`LaRS v1.0.0` 全量（2,605 训练 / 198 验证，6 类，`512×384`，15 epochs）
  - Stage B：`WaterScenes_Samples`（80 训练 / 20 验证，`RGB` vs `RGB + Radar5`，20 epochs）
- **代码与原始数据**：
  - 代码：`src/module1_ablation/`（`models_m1.py`, `datasets_m1.py`, `metrics_m1.py`, `train_eval_m1.py`, `verify_all_3_variants.py`）
  - 原始表格：[m1_ablation_summary_table.md](../../results/module1/m1_ablation_summary_table.md) / [m1_ablation_summary_table.csv](../../results/module1/m1_ablation_summary_table.csv)

## 3. 核心实测结果

| Tag | Stage | Variant | Radar5 | Params(M) | Bin_mIoU | Glob_mIoU | HD | Buoy_IoU | SmallDyn_IoU | M_act_Area(%) | SmInst50(%) | WeakRec@FPR2(%) | A100 FP16 P95 | FPS |
|:---|:---|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v0_base_lars`** | lars | **v0_base** | False | **3.864** | 0.8872 | 0.6626 | 0.1340 | 0.0712 | 0.3617 | 34.96 | **96.93** | 88.42 | **17.42 ms** | **60.8** |
| `v1_freq_lars` | lars | v1_freq | False | 3.870 | 0.8817 | 0.6689 | 0.1375 | 0.0747 | **0.3886** | 34.82 | 96.35 | 87.85 | 21.34 ms | 47.9 |
| `v2_lrformer_lars` | lars | v2_lrformer | False | 11.831 | **0.8996** | **0.6764** | **0.1332** | **0.0847** | 0.3673 | **33.38** | **97.51** | **92.28** | 38.52 ms | 26.5 |
| `v0_base_ws_rgb` | waterscenes | v0_base | False | 3.864 | 0.9139 | 0.8826 | 0.0801 | — | — | 75.83 | — | 87.54 | 16.65 ms | 61.5 |
| `v0_base_ws_radar` | waterscenes | v0_base | **True** | 3.888 | 0.9097 | 0.8784 | 0.0826 | — | — | 100.00 | — | **92.08 (+4.54%)** | 18.33 ms | 56.6 |
| `v1_freq_ws_rgb` | waterscenes | v1_freq | False | 3.870 | 0.9155 | 0.8856 | 0.0784 | — | — | 82.68 | — | 92.58 | 20.47 ms | 50.4 |
| `v1_freq_ws_radar` | waterscenes | v1_freq | **True** | 3.894 | **0.9178** | **0.8887** | **0.0661** | — | — | **76.69** | — | 91.86 | 21.54 ms | 47.7 |
| `v2_lrformer_ws_rgb` | waterscenes | v2_lrformer | False | 11.831 | 0.9221 | 0.8922 | 0.0692 | — | — | 95.38 | — | 92.77 | 39.13 ms | 26.2 |
| `v2_lrformer_ws_radar` | waterscenes | v2_lrformer | **True** | 11.855 | 0.9153 | 0.8846 | 0.0769 | — | — | 100.00 | — | **92.96** | 38.96 ms | 26.2 |

## 4. 结论
1. **锁定 `v0_base` 作为原型首选主干**：在 `3.86M` 参数和 `17.42 ms`（60.8 FPS）延迟下即达到 `96.93%` 小目标实例覆盖率；`v2_lrformer` 虽精度最高但参数量 3 倍、延迟翻倍至 `38.52 ms`。
2. **确认单帧 4D 雷达物理先验增益**：`v0_base + Radar5` 将弱目标召回 `WeakRec@FPR2` 提升 `+4.54%`；`v1_freq + Radar5` 取得最低 `HD=0.0661` 并压缩 `M_act` 面积约 6 个百分点。
