# GRA：信号—图像联合 EEG 多模态大模型

> 本文档说明 `gra` 仓库的研究目标、当前实现、数据与训练流程、Mac/服务器使用方法、已知限制和后续技术改进计划。
>
> 当前状态日期：2026-11-26。该项目属于研究原型，不用于临床诊断或医疗决策。

## 1. 项目目标

本项目希望构建一个能够同时理解以下两种 EEG 表示的多模态大模型：

1. **原始 EEG 信号表示**：经过统一预处理的 19 通道、10 秒 EEG 数值窗口；
2. **EEG 波形图像表示**：由同一个 10 秒窗口生成的标准 CerebraGloss 风格波形图。

模型以 **Qwen2.5-VL-7B-Instruct** 作为共享视觉语言模型，在同一个样本中联合接收：

```text
10 秒 EEG 数值窗口
    → EEG encoder
    → EEG projector
    → EEG tokens

同一窗口的波形 PNG
    → Qwen2.5-VL vision encoder
    → image tokens

EEG tokens + image tokens + instruction
    → Qwen2.5-VL language model
    → QA answer / EEG description
```

第一版聚焦 TUSZ，目标包括：

- 回答 EEG 信号属性相关的规则 QA；
- 回答 10 秒窗口是否存在癫痫活动的 Yes/No QA；
- 生成包含波形、背景节律和伪迹信息的规则化 EEG 描述；
- 在 TUSZ 官方测试划分上评估癫痫相关任务；
- 验证信号模态和图像模态的联合建模是否优于单一模态或仅使用外部规则工具。

第一版**不使用教师 LLM 扩写文本**，监督文本仅来自：

- EEG-Captioner 数值特征生成的规则 QA；
- TUSZ 标注生成的癫痫 Yes/No QA；
- CerebraGloss 波形、背景节律和伪迹规则生成的 caption。

## 2. 仓库结构

```text
gra/
├── README.md                         # 本说明
├── EEG-Captioner/                    # 信号预处理、特征、QA、encoder 和训练适配
│   ├── configs/                      # 特征提取与各训练阶段 YAML
│   ├── docs/data.md                  # 数据格式和训练 manifest 详细说明
│   ├── src/eeg_captioner/
│   │   ├── preprocessing/            # TUSZ EDF 预处理
│   │   ├── features/                 # 数值信号特征和 summaries
│   │   ├── data/                     # QA、阈值、manifest、Dataset
│   │   ├── models/                   # EEG encoder、projector、Qwen-VL 接口
│   │   └── training/                 # Stage 1/2/3 训练逻辑
│   └── tests/                        # 单元和集成测试
├── CerebraGloss/
│   └── DataEngine/                   # YOLO、背景、伪迹、绘图和规则 caption
│       ├── cerebragloss_pipeline.py  # 共享 H5 窗口适配入口
│       └── checkpoints/model.pkl     # CerebraGloss-YOLO 权重
└── scripts/
    └── run_tusz_data_pipeline.sh     # 当前 train 全流程脚本
```

## 3. 统一的数据定义

### 3.1 EEG 预处理

TUSZ EDF 经过以下处理：

- 选择标准 10–20 系统的固定 19 通道；

- 通道顺序：

  ```text
  FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ
  ```

- 带通滤波：`1.6–70 Hz`；

- TUSZ 陷波：`60 Hz`；

- 降采样到 `200 Hz`；

- 对固定 19 通道采用平均参考；

- 划分为非重叠的 10 秒窗口；

- 每个窗口保存为 `[19, 2000]`，单位为微伏；

- 不足 10 秒的尾部不补零，直接丢弃并记录；

- 每个 EDF 必须有对应 `.csv_bi` 标注，否则报错；

- 癫痫标签规则：

  ```text
  seizure_fraction >= 0.15  → 1
  seizure_fraction <  0.15  → 0
  ```

不存在 `-1` 标签；缺少标注文件属于数据错误。

### 3.2 共享窗口和一一对应

EEG-Captioner 和 CerebraGloss 必须读取同一个 H5 行，不能分别重新切窗。每个窗口使用稳定 ID：

```text
<record_id>__segNNNN
```

连接规则为：

```text
rule_qa.raw_segment_id == cerebragloss.segment_id
```

Stage manifest 构建器会检查：

- H5 文件和行号存在；
- `segment_ids[trial_index]` 与 `raw_segment_id` 一致；
- H5 形状是 `[19,2000]`；
- 采样率是 200 Hz；
- QA 与 CerebraGloss 的癫痫标签和比例一致；
- CerebraGloss JSON、PNG 和 caption 都存在；
- 每个窗口恰好有一条癫痫 QA。

### 3.3 EEG encoder 边界的 OZ

原始 EEG-Captioner encoder 固定接收 20 通道，其中包含 OZ。共享 H5 只保存标准 19 通道；模型加载时仅在 encoder 边界插入一个全零 OZ 通道，因此：

- H5 与 CerebraGloss 始终使用真实的 19 通道；
- EEG encoder 输入为 `[20,10,200]`；
- 不会为 CerebraGloss 人工生成 OZ 波形。

## 4. 两条数据构建路线

### 4.1 信号路线：EEG-Captioner

```text
共享 10 秒 H5
  → 数值信号特征
  → Markdown summaries
  → 规则 QA
```

当前保留：

- 25 类信号属性规则 QA；

- 每个窗口一条癫痫 Yes/No QA：

  ```text
  Is seizure activity present in this EEG segment?
  A. Yes
  B. No
  ```

四个需要由 TUSZ train 拟合的规则阈值会保存到 JSON；dev 和 eval 只能读取 train 的冻结阈值，不能重新拟合。

### 4.2 图像路线：CerebraGloss

```text
共享 10 秒 H5
  → CerebraGloss-YOLO 波形检测
  → 背景频率/幅度特征
  → 伪迹检测
  → CerebraGloss 风格 PNG
  → 规则 caption
```

当前保留：

- spike、sharp、spike/sharp-and-wave、spindle、K-complex 等波形检测；
- 背景节律的频率与幅度描述；
- 眼动、高频噪声、平坦、极值等伪迹描述；
- CerebraGloss 原有规则语言生成逻辑；
- CerebraGlossBench 训练图片风格。

当前 YOLO 权重直接使用 CerebraGloss 官方 `model.pkl`，尚未在 TUSZ 上重新训练。

## 5. 三阶段训练设计

不同阶段必须使用不同训练数据，不应把所有文本混成一个 manifest。

### 5.1 Stage 1：EEG encoder

输入：

```text
EEG 窗口 → 25 个信号属性分类标签
```

训练：

- Dual-Domain EEG encoder；
- 25 个 task-specific classification heads。

癫痫标签在 Stage 1 中仅作为 metadata，不加入第 26 个 encoder head。

输出：

```text
encoder.pt
```

### 5.2 Stage 2：EEG projector 对齐

输入：

```text
EEG + question → answer
```

包含：

- 25 类信号属性规则 QA；
- 癫痫 Yes/No QA；
- 不包含 PNG；
- 不包含 CerebraGloss caption。

训练参数：

- 冻结 EEG encoder；
- 冻结 Qwen2.5-VL；
- 只训练 EEG projector。

### 5.3 Stage 3：多模态联合 SFT

包含两种记录：

```text
EEG + PNG + question            → rule answer
EEG + PNG + caption instruction → CerebraGloss rule caption
```

训练参数：

- 冻结 EEG encoder；
- 保持 Qwen2.5-VL 原生视觉路线；
- 训练 EEG projector；
- 训练语言模型注意力层 LoRA；
- 不训练完整 7B 权重；
- 第一版不加入教师 LLM 扩写。

默认 `caption_fraction: 0.25` 是训练采样比例，不改变原始数据文件。

## 6. 训练数据文件

### 6.1 Stage 1 manifest

```text
stage1_eeg_encoder.jsonl
```

一行对应一个 EEG 窗口，包含 25 个 labels。需在 train、dev、eval 三个划分均完成规则 QA 后统一构建。

### 6.2 Stage 2 manifest

```text
stage2_eeg_projector.train.jsonl
stage2_eeg_projector.val.jsonl
stage2_eeg_projector.test.jsonl
```

一行对应一条 EEG QA。

### 6.3 Stage 3 manifest

```text
stage3_multimodal_sft.train.jsonl
stage3_multimodal_sft.val.jsonl
stage3_multimodal_sft.test.jsonl
```

一行对应一条 EEG+PNG QA 或一个 EEG+PNG caption 样本。

路径均相对于 manifest 所在目录保存，以便整体迁移到服务器。

## 7. 当前已经实现的内容

### 7.1 数据处理

- TUSZ EDF 读取和 `.csv_bi` 标注检查；
- 固定 19 通道、`1.6–70 Hz`、60 Hz 陷波、200 Hz、平均参考；
- 10 秒非重叠窗口和稳定 segment ID；
- `seizure_fraction >= 0.15` 二分类；
- EEG-Captioner 数值特征和 summaries；
- 四个规则阈值拟合并保存为 JSON；
- 信号属性规则 QA 和癫痫 QA；
- 共享 H5 到 CerebraGloss 的适配；
- CerebraGloss YOLO、背景、伪迹、PNG 和规则 caption；
- Stage 1/2/3 manifest 构建与严格对齐检查。

### 7.2 训练适配

- Stage 1 encoder 原有训练路径；
- Stage 2/3 大型 JSONL 的字节偏移 Dataset，不整体加载到内存；
- Stage 3 QA/caption 比例采样；
- Qwen2.5-VL 原生图片 processor；
- 200 个 EEG placeholder token；
- EEG projector 输出对 placeholder embedding 的替换；
- Stage 2 projector-only 冻结策略；
- Stage 3 projector + language LoRA 冻结策略；
- 学习率调度、梯度累积、checkpoint 和 resume；
- `smoke_overfit` 小样本过拟合模式。

### 7.3 已完成的本地验证

当前 49 个真实窗口已经生成：

```text
Stage 2：925 条 QA
Stage 3：974 条 = 925 条 QA + 49 条 caption
```

Mac 上已验证：

- H5 和 PNG 路径能够读取；
- EEG tensor 形状为 `[20,10,200]`；
- Stage 2 不含图片/caption；
- Stage 3 同时包含 EEG、PNG、QA 和 caption；
- 25% caption 比例采样正确；
- 小型假 Qwen 前向和反向可运行；
- Stage 2 中冻结的 Qwen 无梯度，projector 有梯度；
- 小型过拟合测试 loss 能下降；
- manifest 相关测试通过。

## 8. 尚未完成或尚未真实验证的内容

以下内容不能视为已经跑通：

1. **真实 Qwen2.5-VL-7B 训练**：尚未在服务器 GPU 上完成 Stage 2/3 前向、反向和 checkpoint 验证；
2. **服务器 CUDA 环境**：当前曾出现 `torch.cuda.is_available() == False` 和 CUDA initialization unknown error，需要先解决 GPU 分配/驱动可见性；
3. **全量 TUSZ 数据构建**：尚未运行约 52.9 万个窗口的完整流程；
4. **自训练 Stage 1 encoder**：尚未使用完整 TUSZ train/dev/eval 训练；
5. **新版 Qwen-VL 推理 CLI**：现有 `infer` 仍属于旧 EEG-Captioner/Qwen-Omni 路径；
6. **新版正式评测**：Stage 2/3 当前只计算 validation loss，尚未完成新版生成式 QA、癫痫指标和 caption 指标评测；
7. **多 GPU 训练**：新版 Stage 2/3 当前明确限制为单 GPU；
8. **CerebraGloss TUSZ 专项校准**：YOLO、伪迹和背景规则尚未在大规模 TUSZ 上系统验证；
9. **最终 EDF 推理服务**：尚未实现“上传 EDF 后自动预处理并完成联合推理”的端到端服务。

## 9. 本地环境安装

推荐 Python 3.10。

```bash
cd /path/to/gra/EEG-Captioner
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[llm,preprocess,annotation,dev]'
python -m pip install matplotlib einops
```

检查：

```bash
eeg-captioner --help
pytest -q tests/test_stage_manifests.py tests/test_staged_training.py
```

仅运行 CerebraGloss 共享 H5 适配不需要启动 Gradio，也不需要 `torchmetrics`；后者主要用于原仓库的 YOLO benchmark。

## 10. 49 窗口冒烟数据

建议目录：

```text
test-runs/other-seizure-edfs/
├── processed/
├── features/
├── summaries/
├── annotations/
├── cerebragloss/
└── manifests/
```

检查：

```bash
wc -l \
  test-runs/other-seizure-edfs/manifests/stage2_eeg_projector.train.jsonl \
  test-runs/other-seizure-edfs/manifests/stage3_multimodal_sft.train.jsonl

find test-runs/other-seizure-edfs/cerebragloss -name '*.png' | wc -l
find test-runs/other-seizure-edfs/cerebragloss -name '*.json' | wc -l
```

预期：

```text
925  stage2_eeg_projector.train.jsonl
974  stage3_multimodal_sft.train.jsonl
49   PNG
49   JSON
```

## 11. 当前 train 数据构建命令

当前一键脚本**只处理 TUSZ train**：

```bash
cd /path/to/gra

EEGCAP_BIN=/path/to/env/bin/eeg-captioner \
CEREBRA_PYTHON=/path/to/env/bin/python \
bash scripts/run_tusz_data_pipeline.sh \
  /data/TUSZ/v2.0.6/edf \
  /data/derived/tusz_train \
  16 \
  cuda:0
```

脚本执行：

1. train EDF 预处理；
2. 信号特征；
3. summaries；
4. 使用 train 拟合四个 QA 阈值；
5. 信号规则 QA 和癫痫 QA；
6. CerebraGloss 特征、PNG 和 caption；
7. train 的 Stage 2/3 manifests。

输出目录必须是新的或空的，脚本会拒绝覆盖已有关键结果。

## 12. dev 和 eval 的构建原则

当前没有 dev/eval 一键脚本。处理时必须遵守：

- TUSZ `dev` 映射为 manifest `val`；
- TUSZ `eval` 映射为 manifest `test`；
- 只能读取 train 的 `qa_calibration.tusz_train.json`；
- 不允许在 dev/eval 上重新拟合阈值。

以 dev 为例：

```bash
eeg-captioner preprocess \
  --edf-root /data/TUSZ/v2.0.6/edf \
  --partition dev \
  --output /data/derived/tusz_dev/processed \
  --workers 16

eeg-captioner features \
  --config /path/to/gra/EEG-Captioner/configs/features.yaml \
  --input-root /data/derived/tusz_dev/processed \
  --output-root /data/derived/tusz_dev/features \
  --disable-source-network

eeg-captioner summaries \
  --input-glob '/data/derived/tusz_dev/features/*.h5' \
  --output-dir /data/derived/tusz_dev/summaries

eeg-captioner rule-qa \
  --processed /data/derived/tusz_dev/processed \
  --summaries /data/derived/tusz_dev/summaries \
  --calibration /data/derived/tusz_train/config/qa_calibration.tusz_train.json \
  --output /data/derived/tusz_dev/annotations/signal_rule_qa.jsonl
```

随后逐个 H5 运行 `CerebraGloss/DataEngine/cerebragloss_pipeline.py`，最后：

```bash
eeg-captioner stage-manifests \
  --split val \
  --rule-qa /data/derived/tusz_dev/annotations/signal_rule_qa.jsonl \
  --cerebragloss-root /data/derived/tusz_dev/cerebragloss \
  --output-dir /data/derived/tusz_dev/manifests
```

eval 使用相同步骤，将 `--partition eval` 和 `--split test` 对应起来。

## 13. 构建 Stage 1 encoder manifest

train/dev/eval 的规则 QA 全部完成后：

```bash
eeg-captioner encoder-manifest \
  --train-qa /data/derived/tusz_train/annotations/signal_rule_qa.jsonl \
  --val-qa /data/derived/tusz_dev/annotations/signal_rule_qa.jsonl \
  --test-qa /data/derived/tusz_eval/annotations/signal_rule_qa.jsonl \
  --output /data/derived/manifests/stage1_eeg_encoder.jsonl
```

## 14. 训练命令

### 14.1 Stage 1 encoder

```bash
export TUSZ_ENCODER_MANIFEST=/data/derived/manifests/stage1_eeg_encoder.jsonl
export TUSZ_ENCODER_RUN=/data/runs/tusz_encoder

cd /path/to/gra/EEG-Captioner
eeg-captioner train --config configs/train_encoder_tusz.yaml

eeg-captioner export-encoder \
  --source "$TUSZ_ENCODER_RUN/best/model.pt" \
  --output /data/checkpoints/tusz_encoder.pt
```

### 14.2 Stage 2 projector 对齐

```bash
export TUSZ_STAGE2_TRAIN_MANIFEST=/data/derived/tusz_train/manifests/stage2_eeg_projector.train.jsonl
export TUSZ_STAGE2_VAL_MANIFEST=/data/derived/tusz_dev/manifests/stage2_eeg_projector.val.jsonl
export TUSZ_STAGE2_RUN=/data/runs/stage2_eeg_projector
export TUSZ_ENCODER_CHECKPOINT=/data/checkpoints/tusz_encoder.pt
export QWEN25_VL_PATH=/data/models/Qwen2.5-VL-7B-Instruct

eeg-captioner train --config configs/train_stage2_eeg_projector.yaml
```

### 14.3 Stage 3 多模态联合 SFT

```bash
export TUSZ_STAGE3_TRAIN_MANIFEST=/data/derived/tusz_train/manifests/stage3_multimodal_sft.train.jsonl
export TUSZ_STAGE3_VAL_MANIFEST=/data/derived/tusz_dev/manifests/stage3_multimodal_sft.val.jsonl
export TUSZ_STAGE3_RUN=/data/runs/stage3_multimodal_sft
export TUSZ_STAGE2_CHECKPOINT=/data/runs/stage2_eeg_projector/final

eeg-captioner train --config configs/train_stage3_multimodal_sft.yaml
```

## 15. 服务器上的近期目标

服务器应按以下顺序推进，不要直接开始全量构建。

### 15.1 GPU 环境门禁

必须先满足：

```bash
nvidia-smi

python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device='cuda')
    print(torch.isfinite(x @ x).all().item())
PY
```

`torch.cuda.is_available()` 必须为 `True`。如果出现 CUDA initialization unknown error，应先检查 GPU 节点分配、`CUDA_VISIBLE_DEVICES`、`/dev/nvidia*` 和驱动，不要通过反复重建 Conda 环境掩盖系统问题。

### 15.2 环境安装

建议创建独立环境，不修改已有实验环境：

```bash
conda create -n eegmm python=3.10 -y
conda activate eegmm

python -m pip install --upgrade pip setuptools wheel
# 根据服务器驱动和 GPU 架构安装兼容的 CUDA PyTorch。

cd /path/to/gra/EEG-Captioner
python -m pip install -e '.[llm,preprocess,annotation,dev]'
python -m pip install matplotlib einops huggingface_hub
```

### 15.3 权重准备

用于接口冒烟测试时，可以暂时使用官方 EEG-Captioner encoder；正式实验必须替换为本项目在 TUSZ 上训练的 encoder。

```bash
hf download LyJinAoki/EEG-Captioner encoder.pt \
  --local-dir /data/checkpoints/eeg-captioner

hf download Qwen/Qwen2.5-VL-7B-Instruct \
  --local-dir /data/models/Qwen2.5-VL-7B-Instruct
```

### 15.4 49 窗口 Stage 2 冒烟测试

```bash
export SMOKE_STAGE2_MANIFEST=/data/test-runs/other-seizure-edfs/manifests/stage2_eeg_projector.train.jsonl
export SMOKE_STAGE2_RUN=/data/runs/stage2_49_smoke
export TUSZ_ENCODER_CHECKPOINT=/data/checkpoints/eeg-captioner/encoder.pt
export QWEN25_VL_PATH=/data/models/Qwen2.5-VL-7B-Instruct

eeg-captioner train --config configs/train_stage2_smoke.yaml
```

验收：

- 20 step 完成；
- loss 有限并能够下降；
- 无 CUDA OOM/NaN；
- `final/eeg_projector.pt` 存在；
- Qwen 参数保持冻结。

### 15.5 49 窗口 Stage 3 冒烟测试

```bash
export SMOKE_STAGE3_MANIFEST=/data/test-runs/other-seizure-edfs/manifests/stage3_multimodal_sft.train.jsonl
export SMOKE_STAGE3_RUN=/data/runs/stage3_49_smoke
export SMOKE_STAGE2_CHECKPOINT=/data/runs/stage2_49_smoke/final

eeg-captioner train --config configs/train_stage3_smoke.yaml
```

验收：

- 真实 PNG 被 Qwen2.5-VL processor 读取；
- 200 个 EEG tokens 成功注入；
- 20 step 完成；
- loss 有限；
- 保存 projector 和 `qwen_lora/adapter_model.safetensors`；
- checkpoint 可恢复。

### 15.6 只有冒烟测试全部通过后

再依次执行：

1. 优化全量数据构建的内存和速度问题；
2. 构建 TUSZ train；
3. 使用 train 的冻结阈值构建 dev/eval；
4. 训练 Stage 1 encoder；
5. 正式训练 Stage 2；
6. 正式训练 Stage 3；
7. 实现并运行 TUSZ test 下游评测。

## 16. 存储量估算

根据本地 49 窗口的实际产物估算：

| 数据                | 仅 train   | train+dev+eval |
| ----------------- | ---------:| --------------:|
| 预处理 H5            | 约 43 GiB  | 约 70 GiB       |
| 数值 features       | 约 3 GiB   | 约 5 GiB        |
| summaries         | 约 30 GiB  | 约 49 GiB       |
| CerebraGloss PNG  | 约 93 GiB  | 约 150 GiB      |
| CerebraGloss JSON | 约 4 GiB   | 约 7 GiB        |
| rule QA           | 约 6 GiB   | 约 9 GiB        |
| Stage 2 JSONL     | 约 8 GiB   | 约 13 GiB       |
| Stage 3 JSONL     | 约 10 GiB  | 约 16 GiB       |
| 派生数据合计            | 约 197 GiB | 约 320 GiB      |

原始 TUSZ 本地约 79 GiB。建议：

- 只处理 train 时准备至少 350 GiB 可用空间；
- 处理全部划分时准备至少 500 GiB 可用空间；
- 同时确认 inode 数量，因为 PNG、JSON 和 summaries 会产生大量小文件。

## 17. 当前最重要的技术改进

### 17.1 全量数据构建的流式化

`stage_manifests.py` 已经流式处理大 QA JSONL，但上游部分仍可能一次性积累大量对象：

- `rule_qa.py` 当前使用内存列表收集全部 QA；
- `encoder_manifest.py` 当前会读取并聚合完整 QA；
- 全量可能产生数百万条 QA，存在高内存风险。

建议在全量运行前改为临时文件、SQLite 或分片写入。

### 17.2 CerebraGloss 模型重复加载

当前 shell 脚本对每个 H5 启动一次 Python，导致每个 H5 都重新加载 YOLO 权重。全量时应改为：

- 一个常驻 Python 进程；
- YOLO detector 只加载一次；
- 遍历全部 H5 和全部窗口；
- 支持断点续跑和进度 manifest；
- 可选多进程/多 GPU 分片。

这是全量构建前优先级最高的性能优化之一。

### 17.3 dev/eval 一键脚本

新增统一脚本参数：

```text
--partition train|dev|eval
--split train|val|test
--calibration <train calibration>
--fit-calibration 仅允许 train
```

以防误在 dev/eval 上拟合阈值。

### 17.4 存储和 inode 优化

- manifest 中目前同时保存 flat fields 和重复的 `messages`；训练 loader 实际会动态构造 messages，可删除序列化重复字段；
- PNG/JSON 可按 subject 打包为 WebDataset tar，减少 inode 压力；
- summaries 可在 rule QA 完成后归档或压缩；
- 考虑 Parquet/SQLite 取代超大 JSONL，但需保持训练随机访问能力；
- 不建议简单 gzip 整个 JSONL，因为当前 Dataset 依赖字节偏移随机访问。

### 17.5 真实 Qwen2.5-VL 兼容验证

必须在服务器核实：

- Transformers 版本是否包含正确的 `Qwen2_5_VLForConditionalGeneration`；
- Qwen chat template 中 prompt/answer mask 是否正确；
- EEG special token resize 后 checkpoint 能否完整恢复；
- LoRA target regex 是否只命中语言模型 attention；
- vision encoder 是否确实保持冻结；
- bfloat16、SDPA 和 gradient checkpointing 是否兼容 PRO 6000。

### 17.6 正式评测

需要为新版多模态路径新增：

- 生成式 QA exact match；
- 各类 QA balanced accuracy；
- 癫痫 sensitivity、specificity、balanced accuracy、F1；
- caption ROUGE-L/BLEU 作为基础指标；
- 信号-only、image-only、EEG+image 消融；
- shuffle EEG、zero EEG、错配图片等一致性实验；
- 在 TUSZ test 上只做一次最终评估，禁止用 test 选 checkpoint。

### 17.7 多 GPU 和显存优化

当前新训练路径是单 GPU。后续可根据 PRO 6000 显存情况增加：

- DDP/FSDP 或 DeepSpeed；
- FlashAttention（确认硬件与版本兼容后）；
- gradient accumulation 调优；
- image resolution/pixel budget 控制；
- activation checkpointing；
- 分阶段保存和自动恢复。

### 17.8 CerebraGloss 在 TUSZ 上的有效性验证

在全量生成之前应抽样人工检查：

- 波形检测框是否合理；
- 平均参考后的极性和幅度是否符合预期；
- 伪迹是否被系统性误判；
- 背景节律是否与 EEG-Captioner QA 明显冲突；
- 官方 YOLO 对 TUSZ 是否需要阈值调整或重新训练。

## 18. 版本同步建议

### 18.1 代码使用 Git

Mac：

```bash
cd /path/to/gra
git status
git diff
git add <files>
git commit -m "describe change"
git push
```

服务器：

```bash
cd /path/to/gra
git status
git pull --ff-only
```

服务器尽量不直接修改代码。若修改了 `pyproject.toml` 或依赖，pull 后重新：

```bash
cd EEG-Captioner
python -m pip install -e '.[llm,preprocess,annotation,dev]'
```

### 18.2 数据和模型使用 rsync

```bash
rsync -av --progress \
  --exclude '.DS_Store' \
  /local/test-runs/other-seizure-edfs/ \
  user@server:/data/test-runs/other-seizure-edfs/
```

不要在未确认目标路径前使用 `--delete`。

## 19. 当前推荐执行顺序

```text
1. 修复服务器 GPU 可见性
2. 建立独立 eegmm Conda 环境
3. 安装 gra 和依赖
4. 同步 49 窗口测试数据
5. 跑 manifest/Dataset 单元测试
6. 跑 Stage 2 的 20-step 真实 Qwen-VL 测试
7. 跑 Stage 3 的 20-step 真实多模态测试
8. 验证 checkpoint 恢复
9. 完成流式 QA 和常驻 CerebraGloss runner 优化
10. 构建全量 train/dev/eval
11. 训练自己的 Stage 1 encoder
12. 正式 Stage 2/3 训练
13. 新增推理和正式下游评测
```

在第 6–8 步通过前，不建议直接生成约 200–320 GiB 的全量派生数据。
