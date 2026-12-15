# 五轮递进实验成果总索引

本目录按实验先后顺序完整归档了专利项目《一种利用无人设备快速提取水面中小型目标的方法与装置》的 **5 轮核心实验成果**（含每轮独立报告、原始 JSON/CSV 数据链接、复现脚本与可视化汇总图）。

| 实验编号 | 成果目录 | 硬件与数据 | 核心目的 | 关键结论 |
|:---:|:---|:---|:---|:---|
| **实验 01** | [exp01_module1_backbone_ablation](exp01_module1_backbone_ablation/REPORT.md) | A100 · LaRS v1.0.0 全量 + WaterScenes_Samples | 模块一 S2 主干控制变量消融 + 单帧 4D 雷达增益 | 锁定 **`v0_base`（3.86M, P95=17.42 ms, SmInst50=96.93%）** 为速度-精度最优均衡主干；单帧 4D 雷达提升弱目标召回 `+4.54%` |
| **实验 02** | [exp02_block_sparse_p2_and_stress](exp02_block_sparse_p2_and_stress/REPORT.md) | L4 · SeaDronesSee ODv2 (354 连续帧, 1024×768) | 验证按块稀疏 P2 数学等价性、省算力幅度、高压闭环找回与高分纯 P2 加速 | `0.60` 仅激活 `19.69%` 块（省 `69.23%` P2 算力）且 **0 漏检**；`0.92` 闭环找回 `93/100` 小目标；1080p 纯 P2 提速 **`4.00×`** |
| **实验 03** | [exp03_2x2_factorial_attribution](exp03_2x2_factorial_attribution/REPORT.md) | A100 · SeaDronesSee 354 帧 (固定 `v0_base` + S4) | 2×2 正交拆解「位置反馈」与「全图巡检」的独立贡献与块代价 | `0.92` 下**仅位置反馈**多激活 `+10.75%` 块即单独找回 **`92/100 (92.0%)`** 小目标，效率为纯巡检（`9/100`）的 **10 倍以上** |
| **实验 04** | [exp04_trajectory_audit_and_wakeup_sweep](exp04_trajectory_audit_and_wakeup_sweep/REPORT.md) | L4 · SeaDronesSee 318 条连续 GT 轨迹 + Drive 雷达摸底 | 核实巡检净增益是否源自首次入镜冷启动 + 扫描 `N=10/20/30` | 确证 `D` 比 `B` 多找回的 2 个小目标框 **100% 位于片段首帧（`age=0`）**；**`N=30`** 在保住 `94/100` 同时将 `K_p95` 从 `48` 压到 **`25`** |
| **实验 05** | [exp05_trt_e2e_p95_and_onnx_package](exp05_trt_e2e_p95_and_onnx_package/REPORT.md) | L4 · TensorRT 11.5 (TF32) + 单文件动态 `K` ONNX | 打包上机单文件动态 `K` ONNX 并逐帧实测真实整帧端到端 P95/P99 | **`0.60 + A`** 小目标召回与全图+S4 持平（**`93.03%`**），整帧 P95 从 **`22.24 ms` 降至 `20.78 ms`（-6.6%）**，纯 P2 提速 `3.18×` |
| **实验 06（Exp2b）** | [exp06_s2_distillation_mnv3](exp06_s2_distillation_mnv3/REPORT.md) | A100 · SeaDronesSee ODv2 官方全量 `train`（8,930 张）+ 独立 `calib/eval` | 轻量 S2 学生续训与预训练 `MobileNetV3-Small`（`2.213M`, `S2=1.103M`）蒸馏 | 全量组 **Ep 03（3,348 步）提前达标**：`calib` **`64.81% / 3.959 FP/f / 5.94 块`**；独立 `eval` **`73.69%`**（总命中与自身 Dense 持平为 1,697）、`AP_small=0.2485`、`AP50=0.5944`（超教师）、`4.816 FP/f`、`5.77 块`；权重已托管于 GitHub Release `exp2b-mnv3-v1.0` |
| **实验 07（Exp2c）** | [exp07_mnv3_cont_and_a100_trt](exp07_mnv3_cont_and_a100_trt/REPORT.md) | A100 · TensorRT 11.5 (TF32) + 官方全量续训 Ep 04–08 + 独立 `eval` | 无缝续训逼近/反超教师 + 同环境 4 组 TRT 测速 + 逐 GT 框一致性核对 | **Ep 05（5,580 步）全面反超教师**：独立 `eval` 稀疏小目标召回 **`77.38%`**（超教师 `+2.48 pp`）、`AP50=0.6178`、仅激活 `12.34%` 块；逐框审计 `both=1782 / dense_only=1 / sparse_only=0`（Jaccard `0.9994`）；A100 TRT 11.5 P95：Student Dense `5.96 ms`（`1.56×`）、Student Sparse `6.63 ms`（`1.40×`）vs Teacher Sparse `9.28 ms` |

> **图表生成复现**：所有汇总图均由 `src/closedloop_p2_s4/generate_experiment_artifacts.py` 直接读取 `results/` 下的原始实测 JSON/CSV 生成，零手工改数。
