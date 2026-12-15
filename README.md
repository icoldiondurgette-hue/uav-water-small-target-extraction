# UAV Water-Surface Small/Medium Target Fast Extraction

> **私有专利技术原型与实验管理仓库**（拟定发明专利：《一种利用无人设备快速提取水面中小型目标的方法与装置》）  
> ⚠️ **保密提示**：本仓库为未公开专利技术方案与实验验证代码，请始终保持为 **Private** 仓库直至专利正式递交。

---

## 1. 当前定型纯视觉原型默认配置

经过 5 轮递进控制变量消融与 TensorRT 端到端实测，纯视觉原型默认方案锁定如下：

- **主干网络**：`v0_base`（`SegFormer-B0` 全局背景辅分支 + `UNet` 1/4 高分辨前景主分支 + `FarSeg++` 柔和调制，4 层 P2 解耦检测头，总参数 `4.90M`）
- **分辨率与切块**：`1024×768`（P2 特征图 `192×256`），网格 `tile_size = 32`（共 `6×8 = 48` 块），`halo = 4`（块尺寸 `40×40`），GPU 向量化 `pad + unfold` 取块 + TensorRT 动态批维 `K ∈ [1, 48]` 推理
- **默认运行策略（`0.60 + A`）**：`act_thr = 0.60` + 保留 **S4 时序核验**，**位置反馈与周期全图巡检默认关闭**
  - SeaDronesSee 354 连续帧实测（L4, TensorRT 11.5 TF32, GPU 预载图像）：小目标召回 **`93.03%`**（与 `Dense + S4` 完全持平），仅激活 **`19.69%`** 块（P2 估算计算量削减 `69.23%`），整帧 P95 由 **`22.24 ms`** 降至 **`20.78 ms`**（`-1.46 ms / 6.6%`）
- **可选防漏机制（写入专利实施例）**：
  - **跨帧位置反馈（`PosFB`）**：高强度稀疏剪枝（`act_thr = 0.90/0.92`）下单独找回 `88.2%–92.0%` 小目标漏检（额外块 `+9.7%–+10.75%`）；
  - **低频周期全图巡检（推荐 `N = 30`）**：经 318 条轨迹核对确证用于首帧/未入轨新目标冷启动兜底，`N = 30` 避开 `N = 10/20` 将 `K_p95` 顶满 `48` 的拐点（部署时需连同 **P99** 一并监控）。

---

## 2. 仓库目录结构

```text
.
├── configs/
│   ├── locked_prototype_v0base.yaml # 已定型原型参数唯一真值表（默认档 0.60+A 与可选防漏档）
│   └── assets_sha256.json           # 云盘部署 ONNX 与权重 SHA256 校验清单（配合脚本核验）
├── docs/
│   ├── PROJECT_REPORT.md            # 全阶段项目综合报告（汇总主对话与全部支线：专利/实验/资产/待办）
│   ├── patent_framework.md          # 专利技术方案总骨架（v2.0 实验定型更新版）
│   ├── EXPERIMENT_SUMMARY.md        # 5 轮递进实验全过程总结（目的/方法/结论）
│   ├── WEIGHTS_AND_DATA_MANIFEST.md # Google Drive 权重、单文件 ONNX 与数据集精确路径清单
│   └── JETSON_ACCEPTANCE_CHECKLIST.md # 目标机载设备（Jetson Orin）正式验收规程
├── experiments/                     # 六轮实验分目录成果展示（报告 + CSV + 可视化图）
│   ├── README.md                    # 实验成果总索引
│   ├── figures/                     # 由原始实测数据生成的 4 张核心汇总图 (.png)
│   ├── exp01_module1_backbone_ablation/
│   ├── exp02_block_sparse_p2_and_stress/
│   ├── exp03_2x2_factorial_attribution/
│   ├── exp04_trajectory_audit_and_wakeup_sweep/
│   ├── exp05_trt_e2e_p95_and_onnx_package/
│   ├── exp06_s2_distillation_mnv3/  # 实验六（Exp2b）：预训练 MobileNetV3-Small 轻量学生蒸馏达标报告
│   └── exp07_mnv3_cont_and_a100_trt/# 实验七（Exp2c）：Ep 04–08 无缝续训反超教师 + A100 TRT 11.5 四组实测 + 逐框核对
├── scripts/
│   └── verify_assets_sha256.py      # 云盘 ONNX/权重 SHA256 自动化生成与上机完整性核验脚本
├── src/
│   ├── module1_ablation/            # 实验一：模块一三组主干消融（v0_base / FreqFusion / LRFormer-T）
│   ├── closedloop_p2_s4/            # 实验二~五：动态块稀疏 P2 + S4 核验 + 2×2 消融 + 轨迹核对 + TRT 压测 + 制图脚本
│   └── s2_distillation/             # 实验六（Exp2b）：轻量 S2 学生蒸馏训练、校准、全量训练与独立 eval 评估源码
├── tests/
│   └── test_closedloop_sanity.py    # 零数据轻量防回归冒烟测试（unfold 等价性 / S4 四态 / 首次检出延迟）
├── results/
│   ├── module1/                     # 实验一 LaRS + WaterScenes 原始消融汇总表 (.md / .csv)
│   ├── exp1_closedloop/             # 实验二~五全套原始实测 JSON / CSV / Markdown 报告
│   ├── results/exp2b_s2_cont_and_mnv3/ # 实验六（Exp2b）双基线复测、三阶段汇总、配置日志与独立 eval JSON
│   └── results/exp2c_mnv3_full8930_cont/ # 实验七（Exp2c）Ep04–08 续训日志、A100 TRT 11.5 4 组报告与逐框审计 JSON
├── requirements-deploy.txt          # 机载推理端精简依赖
└── requirements-train.txt           # 统一训练、消融、ONNX 导出与绘图依赖
```

> 快速浏览各轮实验分项报告与可视化图表：[experiments/README.md](experiments/README.md)

> **轻量学生蒸馏最新突破（Exp2b · `MobileNetV3-Small`，模型权重已上传至本仓库 GitHub Release [`exp2b-mnv3-v1.0`](https://github.com/icoldiondurgette-hue/uav-water-small-target-extraction/releases/tag/exp2b-mnv3-v1.0)）**：  
> - **架构与体量**：ImageNet 预训练 `MobileNetV3-Small` + 教师初始化 P2 解耦头（总参 **`2.213M`**，S2 仅 **`1.103M`**，较 `v0_base` S2 压缩 **`3.44×`**），锁定 `act_thr = 0.85`；  
> - **达标与独立 `eval` 确认**：8,930 张官方全量训练仅 **3 轮（`3,348` 步）** 提前达标（`calib` 复核 **`64.81% / 3.959 FP/帧 / 5.94 块`**）；独立 `eval`（412 帧 / 2,303 小目标）类无关小目标召回 **`73.69%`**（总命中数与自身 Dense 持平为 `1,697`，逐 GT 框一致性待同环境 TRT 脚本核对）、类感知 **`72.86%`**、**`AP_small = 0.2485`**、**`AP50 = 0.5944`**（超教师）、**`4.816 FP/帧`**、平均激活 **`5.77 / 48`（`12.02%`）** 块（详见 [experiments/exp06_s2_distillation_mnv3/REPORT.md](experiments/exp06_s2_distillation_mnv3/REPORT.md)）；  
> - **核心权重直接下载**：[`stage2_full_target_met_ep03.pth`](https://github.com/icoldiondurgette-hue/uav-water-small-target-extraction/releases/tag/exp2b-mnv3-v1.0)（`8.66 MiB`）与完整断点/对照权重清单见 [docs/WEIGHTS_AND_DATA_MANIFEST.md](docs/WEIGHTS_AND_DATA_MANIFEST.md)。  
>
> **续训与同环境 TRT 最新突破（Exp07 / Exp2c · `MobileNetV3-Small` Ep 05，权重与 3 个单文件 ONNX 已托管至私有 Release [`exp2c-mnv3-ep05-v1.0`](https://github.com/icoldiondurgette-hue/uav-water-small-target-extraction/releases/tag/exp2c-mnv3-ep05-v1.0)）**：  
> - **留出集全面反超教师**：无缝续训至 Ep 05（`step=5,580`, `act_thr=0.85`），在独立 `eval`（412 帧 / 2,303 小目标）上稀疏小目标召回达 **`77.38%` (`1,782/2,303`)**（反超教师 `v0_base` `74.90%` **`+2.48 pp`**，较 Ep 03 涨 **`+3.69 pp`**）、类感知 **`77.03%`**、**`AP50 = 0.6178`**、**`mAP50-95 = 0.2670`**、**`4.954 FP/帧`**、平均激活 **`5.92 / 48`（`12.34%`）** 块；  
> - **逐 GT 框一致性审计**：Student Dense (`1,783`) vs Student Sparse (`1,782`) → **`both = 1,782`，`dense_only = 1`（`17.7 px²` 极小浮标），`sparse_only = 0`**（Jaccard `0.999439`，零置换命中）；  
> - **同环境 A100 TensorRT 11.5 (`TRT11_TF32`) 实测**：纯 S2 由 `4.36 ms` 降至 **`1.58 ms`（`2.76×`）**，整帧 P95 **Student Dense `5.96 ms`（`1.56×`）** / **Student Sparse `6.63 ms`（`1.40×`）** vs Teacher Sparse `9.28 ms`（A100 算力过剩故 `1024×768` Dense 略快 `0.67 ms`；L4 / Jetson Orin 实测可直接复用已导出的 3 个单文件 ONNX，详见 [experiments/exp07_mnv3_cont_and_a100_trt/REPORT.md](experiments/exp07_mnv3_cont_and_a100_trt/REPORT.md)）。

> **模型权重与部署 ONNX 存放位置（Google Drive，不入 Git 仓库）**：  
> `/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/deploy_onnx/`
> - `v0base_full_dense_1024x768.onnx`（19.75 MB，单文件内置权重）
> - `v0base_s2_1024x768.onnx`（15.31 MB，单文件内置权重）
> - `v0base_p2_block_dynK_40x40.onnx`（4.44 MB，单文件内置权重，动态批维 `K ∈ [1, 48]`）

---

## 3. 目标机载设备（如 Jetson Orin）整帧验收命令

将 Google Drive `deploy_onnx/` 中的 3 个单文件 `.onnx` 连同本仓库 `src/closedloop_p2_s4/bench_trt_e2e_p95.py` 和 `s4_observability_verifier.py` 拷至目标机载设备，换用**未参与调参的独立连续视频验证集**运行：

```bash
# 1) 校验拷贝至机载端的 ONNX 文件完整性（先在 Colab 回填 configs/assets_sha256.json）
python3 scripts/verify_assets_sha256.py --verify --deploy_dir ./deploy_onnx --manifest configs/assets_sha256.json

# 2) 在独立标注验证集上运行全链路验收（含真实解码+H2D 耗时与轨迹级首次检出延迟）
python3 src/closedloop_p2_s4/bench_trt_e2e_p95.py \
    --onnx_dir ./deploy_onnx \
    --data_root /path/to/independent_val_videos \
    --config configs/locked_prototype_v0base.yaml \
    --include_io \
    --engine_dir ./trt_engines_orin \
    --out_json ./orin_trt_fp16_e2e_p95_report.json

# 或直接输入独立 .mp4 实飞视频测试真实解码 + 推理延迟：
python3 src/closedloop_p2_s4/bench_trt_e2e_p95.py \
    --onnx_dir ./deploy_onnx \
    --video_path /path/to/independent_flight.mp4 \
    --config configs/locked_prototype_v0base.yaml \
    --include_io \
    --engine_dir ./trt_engines_orin \
    --out_json ./orin_mp4_e2e_p95_report.json
```

### 快速冒烟测试（零外部数据 / CPU 3 秒跑完）
```bash
pytest -v tests/test_closedloop_sanity.py
```

> 注：脚本已自动兼容 TensorRT 8/10（开启 `BuilderFlag.FP16`）与 TensorRT 11+（`BuilderFlag.TF32`），并在同一进程内逐帧计入 `S2 → 取块 → 动态 K 跑 P2 → 合框/NMS → S4` 真实整帧耗时；加上 `--include_io` 后将同步单独统计真实视频解码 + 缩放到 `1024×768` + 归一化 + H2D 拷贝开销，且在有标注序列上自动输出轨迹级首次检出延迟（帧数与毫秒）。
