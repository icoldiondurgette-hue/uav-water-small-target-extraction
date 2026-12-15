# 权重、部署 ONNX 与数据集云盘资产清单（Google Drive）

大体积二进制权重、ONNX 模型及原始数据集均受 `.gitignore` 拦截不进入 Git 仓库，统一保存在 Google Drive `/content/drive/MyDrive/seg_benchmark/` 下。本文档记录所有关键文件的**精确路径、体量与用途映射**，方便复现与上机拷贝。

---

## 一、机载部署级单文件 ONNX 包（已验证，推荐上机使用）

- **Google Drive 目录**：`/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/deploy_onnx/`
- **特性**：全部权重已内联打包为**单文件 `.onnx`**（无需额外 `.onnx.data` 伴生文件），已通过 `onnx.checker.check_model` 与 NVIDIA L4 TensorRT 11.5 端到端实测验证。

| 文件名 | 大小 | 输入张量与形状 | 输出张量与形状 | SHA256 校验值 | 用途 |
|:---|---:|:---|:---|:---|:---|
| `v0base_full_dense_1024x768.onnx` | `18.84 MiB` (`19.75 MB`) | `image`: `[1, 3, 768, 1024]` | `act_logits`, `obj_logits`, `reg_pred`, `cls_logits` | `e55df4bc34ceac39178d4d82998c0f86767d661360418db6ce13ac5ca7cf7efe` | 全图稠密对照基准 (`Dense + S4`) |
| `v0base_s2_1024x768.onnx` | `14.60 MiB` (`15.31 MB`) | `image`: `[1, 3, 768, 1024]` | `F_fg [1,64,192,256]`, `F_bg [1,64,192,256]`, `act_prob [1,1,192,256]` | `da49dfc27527b871198e7043ad04b6d07cab26980e253f8d8d7d56834e993343` | 稀疏管线 S2 主干 + 前背景分离 + $M_{act}$ |
| `v0base_p2_block_dynK_40x40.onnx` | `4.23 MiB` (`4.44 MB`) | `fg_blocks`: `['K', 64, 40, 40]`, `bg_blocks`: `['K', 64, 40, 40]` | `obj_logits ['K',1,40,40]`, `reg_pred ['K',4,40,40]`, `cls_logits ['K',5,40,40]` | `3f7fec38d2768bf48742f3dcfa1d59e855e39e52d37262b6b4ab2dba6a266d92` | 动态批维 `K ∈ [1,48]` 按块稀疏 P2 检测头 |
| `bench_trt_e2e_p95.py` | — | 同本仓库 `src/closedloop_p2_s4/bench_trt_e2e_p95.py` | 输出整帧 P95/P99、解码+H2D 与首次检出延迟 JSON | 随 Git 版本管理 | 机载 TensorRT 整帧压测脚本 |
| `s4_observability_verifier.py` | — | 同本仓库 `src/closedloop_p2_s4/s4_observability_verifier.py` | S4 时序核验与反馈掩码模块 | 随 Git 版本管理 | 被 `bench_trt_e2e_p95.py` 引用 |

> **SHA256 自动化生成与上机校验**：
> 在已挂载 Google Drive 的 Colab 终端运行以下命令即可生成 `configs/assets_sha256.json` 并回填上表（严禁手工估算哈希）：
> ```bash
> python3 scripts/verify_assets_sha256.py --generate \
>   --deploy_dir /content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/deploy_onnx \
>   --weights_dir /content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights \
>   --out_file configs/assets_sha256.json
> ```
> 拷贝文件至目标机载设备（如 Jetson Orin）后，运行以下命令核验文件完整性，防止传输损坏或误用旧版静态 `batch=8` ONNX：
> ```bash
> python3 scripts/verify_assets_sha256.py --verify --deploy_dir ./deploy_onnx --manifest configs/assets_sha256.json
> ```

---

## 二、训练权重 Checkpoints

| 资产名称 | Google Drive 精确路径 | SHA256 校验值 | 对应实验 | 说明 |
|:---|:---|:---|:---|:---|
| `exp1_v0base_seadronessee_fixed.pth` | `/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights/exp1_v0base_seadronessee_fixed.pth` | `02f1e49fec8a70fd9a42d56940eaaadb34d81b6af9e2a8f5fef90f7a7c8ce835` | 实验 02～05 | 锁定版 `v0_base` + 4 层 P2 解耦头（`Softplus+0.5` 修复回归，4.90M，`18.83 MiB`） |
| 模块一 9 组消融权重与日志 | `/content/drive/MyDrive/seg_benchmark/models/04_ours/m1_ablation/` | — | 实验 01 | `v0_base` / `v1_freq` / `v2_lrformer` 在 LaRS 与 WaterScenes 上的权重、CSV 与可视化 |

### Exp2b 轻量学生蒸馏权重（已同步托管至本私有仓库 GitHub Release `exp2b-mnv3-v1.0`）

> 为遵守 `.gitignore` 不膨胀 Git 提交历史，以下 `.pth` 模型权重与全量划分清单均上传至本私有仓库的 **GitHub Release [`exp2b-mnv3-v1.0`](https://github.com/icoldiondurgette-hue/uav-water-small-target-extraction/releases/tag/exp2b-mnv3-v1.0)**（同时保留 Google Drive `/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2b_s2_cont_and_mnv3/` 原始备份）：

| 资产名称 | 大小 | SHA256 校验值 | 角色与实测指标 |
|:---|---:|:---|:---|
| **`stage2_full_target_met_ep03.pth`** | `8.66 MiB` | `6f46df75526ece12d501e32859626e4248da2dd3e07277ae41f5c21c80123e30` | **【最终锁定达标权重】** `MobileNetV3-Small`（`2.213M` / `S2=1.103M`），锁定 `act_thr=0.85`：`calib` `64.81% / 3.959 FP/f / 5.94 块`，独立 `eval` `73.69% / AP_small 0.2485 / AP50 0.5944 / 4.816 FP/f / 5.77 块` |
| `stage2_full_ckpt_ep03.pth` | `25.76 MiB` | `c6d2e07c10d0f804f26bbb862785a13421eea7d7e7b71740a570332befa80c5a` | 全量组 Ep 03（`step=3,348`）完整可续训断点（含模型、AdamW 优化器、LR 调度、AMP scaler 与随机状态） |
| `stage2_mnv3_init_seed42.pth` | `8.65 MiB` | `684753562d924777f26e5372084c39d85660cd6c555cc7c05d6fbea0d35f8c05` | Stage 2 对照组（1,800 张）与全量组（8,930 张）共用 `seed=42` 确定性初始权重 |
| `stage2_ep18.pth` | `8.65 MiB` | `a72ba5bf4f6fe812f6ebe2d727dbd9fade5df6ca93a1b3df27942c1032275052` | 1,800 张对照组召回峰值权重（Ep 18 `thr=0.65`：`calib 65.54% / 4.683 FP/f`） |
| `stage2_closest_sparse.pth` | `8.66 MiB` | `9ec7839252bc0322a2ae17ee34236292483457a0a96f34d7918a2143f30396a6` | 1,800 张对照组满足 `FP≤4.26` 最优权重（Ep 12 `thr=0.70`：`calib 60.87% / 3.988 FP/f`） |
| `stage1_ep02.pth` | `5.06 MiB` | `df5d1faf55391852f918b33fc73f585f6c9fabaf24c3b08d3ebd1e7ace1db78a` | Stage 1 原 `0.18M` DSConv 续训最优权重（Ep 02 `thr=0.40`：`calib 40.91% / 5.893 FP/f`） |
| `split_manifest_full8930.json` | `3.04 MiB` | `976632ea00a87abc96979c83bc4fb4e81672b54b42aae6cff804d47540c0c443` | 全量 `8,930 train / 413 calib / 412 eval` 零重叠精确划分清单 |

### Exp2c 轻量学生 Ep 05 续训胜出权重与单文件 ONNX（已同步托管至私有 GitHub Release `exp2c-mnv3-ep05-v1.0`）

> 同时保存在 Google Drive `/content/drive/MyDrive/seg_benchmark/models/04_ours/exp2c_mnv3_full8930_cont/` 与私有 GitHub Release [`exp2c-mnv3-ep05-v1.0`](https://github.com/icoldiondurgette-hue/uav-water-small-target-extraction/releases/tag/exp2c-mnv3-ep05-v1.0)：

| 资产名称 | 大小 | SHA256 校验值 | 角色与实测指标 |
|:---|---:|:---|:---|
| **`exp2c_best_fp_compliant.pth`** | `8.65 MiB` | `5c1b9e77d78d7c98579d7dc39b7c0cd5f6c3824a1554981448713a0467712140` | **【Exp2c 胜出权重 · Ep 05】** `MobileNetV3-Small`（`2.213M`），`act_thr=0.85`：`calib` `68.74% / 4.237 FP/f`；独立 `eval`（A100 TRT 11.5）**`77.38%`**（超教师 `+2.48 pp`）、`AP50=0.6178`、`4.954 FP/f`、`5.92 块`；逐框审计 `both=1782 / dense_only=1 / sparse_only=0` |
| `exp2c_best_strict_fp396.pth` | `8.65 MiB` | `2dbb42849aa468d4029286c1f8c1dabfb78374dc28dc059aec7bc9c950a2d69a` | Ep 06 低误检备选权重（`calib` `63.33% / 3.724 FP/f`） |
| `mnv3_full_dense_1024x768.onnx` | `8.47 MiB` | `11d5b21b8955338a84de1c0a238a73965e1e01ddf553c258c4698890e2d824d0` | Ep 05 学生全图稠密单文件 ONNX（A100 TRT 11.5 P95=`5.96 ms`, `1.56×` vs 教师稀疏） |
| `mnv3_s2_1024x768.onnx` | `4.23 MiB` | `10c55578a8a4cb0e4b9dec81dbff5f3408d8d5f7698e9fdac4f35fff9a611d88` | Ep 05 学生稀疏管线 S2 单文件 ONNX（A100 TRT 均值 `1.58 ms`） |
| `mnv3_p2_block_dynK_40x40.onnx` | `4.23 MiB` | `f60566e4049abc24429c2656cc8d56341e8a10fb8dc7a6bbbdfd35e0a27c675f` | Ep 05 学生动态批维 `K ∈ [1,48]` P2 按块检测头单文件 ONNX（A100 TRT 整帧 P95=`6.63 ms`, `1.40×`） |

> 注：`/content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights/` 中早期实验 03 导出的 `exp1_*_8x40x40.onnx` 为静态 batch=8 且带 `.onnx.data` 外部权重，**已被 `deploy_onnx/` 下的单文件动态 `K` 版本取代，上机请一律使用 `deploy_onnx/`**。

---

## 三、原始数据集目录映射

| 数据集 | Google Drive 路径 | 主要文件与用途 |
|:---|:---|:---|
| **LaRS v1.0.0** | `datasets_raw/03_self_vision_only/lars/` | `lars_v1.0.0_images.zip` (1.01 GB) + `lars_v1.0.0_annotations.zip` (23.4 MB) → 实验 01 Stage A 全量训练/验证（跳过了 14.59 GB 序列包） |
| **WaterScenes** | `datasets_raw/02_self_multimodal/waterscenes/` | `WaterScenes_Samples.zip` (31.4 MB) → 实验 01 Stage B RGB vs RGB+Radar5；完整版位于 `images/image.zip` (11.40 GB) 与 `others/`（含 `radar.zip`, `radar_3_frames.zip`, `radar_5_frames.zip`, `detection.zip`, `gps.zip`, `imu.zip`, `information_list.csv`） |
| **SeaDronesSee ODv2** | `datasets_raw/03_self_vision_only/seadronessee/` | `SeaDronesSee_ODv2_YOLO.tar.zst` (7.33 GB) → 实验 02～05 真实连续低空航拍视频（验证集前 3 段最长连续片段共 354 帧 / 2,486 GT / 1,751 小目标） |
| **其他备选数据集** | `datasets_raw/01_teacher_provided/` & `03_self_vision_only/` | `aerial_vessels_zenodo7076145`、`hyperai_ships_aerial`、`mastr1325`、`mods`（可用于后续独立泛化验证） |
