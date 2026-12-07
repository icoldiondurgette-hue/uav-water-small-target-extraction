# 目标机载设备（Jetson Orin）正式验收规程

本规程用于完成纯视觉原型的最终上机验收。在此之前，仓库中已落盘的 TensorRT 数据为 **NVIDIA L4 + TensorRT 11.5 (TF32) + GPU 预载图像** 口径，不能直接外推为机载实测结果。

---

## 一、上机前环境与锁定状态核对

- [ ] **记录硬件与软件版本**：记录设备型号（如 Jetson Orin NX / AGX Orin）、JetPack / CUDA / TensorRT 版本（JetPack 6 下 TRT 8.6/10.3 将自动开启 `BuilderFlag.FP16`）。
- [ ] **固定功耗档位与锁频**（防止动态降频导致 P95/P99 漂移）：
  ```bash
  sudo nvpmodel -m 0          # 按目标机载实际允许功耗档位设定并记录
  sudo jetson_clocks          # 锁定稳定频率后再测
  ```
- [ ] **拷贝单文件部署包并核验 SHA256**：从 Google Drive `exp1_closedloop/deploy_onnx/` 拷贝 3 个单文件 `.onnx`（无需 `.onnx.data`），运行 `python3 scripts/verify_assets_sha256.py --verify --deploy_dir ./deploy_onnx --manifest configs/assets_sha256.json` 确认文件完整无损。
- [ ] **安装极简部署依赖**：`pip install -r requirements-deploy.txt`（TensorRT 直接使用 JetPack 系统预装版本）。
- [ ] **运行含解码+H2D与首次检出延迟的一键验收命令**：
  ```bash
  python3 src/closedloop_p2_s4/bench_trt_e2e_p95.py \
      --onnx_dir ./deploy_onnx \
      --data_root /path/to/independent_val_videos \
      --config configs/locked_prototype_v0base.yaml \
      --include_io \
      --engine_dir ./trt_engines_orin \
      --out_json ./results/edge_acceptance/orin_trt_fp16_e2e_p95_report.json
  ```
  *(如测试无标注 `.mp4` 实飞视频，将 `--data_root` 替换为 `--video_path /path/to/flight.mp4` 即可。)*

---

## 二、必须遵守的严格测试口径

1. **独立视频集（未参与调参）**：
   - 严禁仅用调过参的 SeaDronesSee 354 帧作为最终验收结论；必须换用**未参与阈值/参数选择的独立连续航拍视频片段**（建议至少 3～5 段、总计 ≥ 500 帧，涵盖远距小目标、强反光与波浪干扰场景）。
2. **核心必测对照组**：
   - 必测：**`全图 + S4 (Dense + S4)`** vs **`0.60 + A (默认按块稀疏)`**；
   - 可选压力加测：**`0.92 + B (高压位置反馈)`** 与 **`0.92 + D (N=30 巡检)`**。
3. **禁止分模块 P95 相加**：
   - 必须在同一进程内对同一批连续视频逐帧计时，完整计入 `S2 → GPU 向量化取块 → 动态 K 跑 P2 → 合框/NMS → S4`。
   - **补计真实端到端输入开销**：在报告纯推理（GPU 预载）指标的同时，单独记录**含真实视频解码 + 缩放到 `1024×768` + 归一化 + H2D 拷贝**的完整管线耗时。

---

## 三、验收必报指标与达标记录表

| 指标项 | 统计要求 | `Dense + S4` 实测 | `0.60 + A` 实测 | 差值 / 结论 |
|:---|:---|---:|---:|:---|
| **整帧纯推理 P50 / P95 / P99 (ms)** | GPU 预载，含 S2+取块+P2+NMS+S4 | — | — | 需同时报告 P95 与 P99 |
| **含解码与 H2D 的全链路 P95 / P99 (ms)** | 真实视频流输入 | — | — | 验证实时帧率余量 |
| **小目标召回率 (`<32×32 px`)** | IoU ≥ 0.5 | — | — | 相对 `Dense + S4` 损失应接近 0 |
| **总体 Recall / Precision / F1** | IoU ≥ 0.5 | — | — | 核对 FP16 量化精度无退化 |
| **首次检出延迟（帧数 / ms）** | 按轨迹统计新入镜目标从首次出现到首次检出的帧差 | — | — | 验证常规与防漏模式响应速度 |
| **平均/P95 激活块数 `K` (`/48`)** | 逐帧统计真实动态 `K` | 48 / 48 | — | 核实稀疏度稳定性 |
| **机载板级功耗（W）与温度（℃）** | `tegrastats` 连续采样 | — | — | 评估无人机 SWaP 续航影响 |

---

## 四、验收后归档动作
1. 将实测 JSON 与 `tegrastats` 汇总存入 `results/edge_acceptance/`；
2. 若 `0.60 + A` 的整帧 P95、小目标召回与首次检出延迟均达标，正式更新 `configs/locked_prototype_v0base.yaml` 状态为 `edge_accepted` 并将实测数据补入 `docs/patent_framework.md` 第六章；
3. 提交并 `git push origin main`。
