# Topic 2: 基于 LeRobot 的 ACT 策略跨环境泛化实验

在 CALVIN 数据集上训练 ACT (Action Chunking with Transformers) 策略，对比单环境与多环境联合训练在未见环境 D 上的 Zero-shot 泛化能力。

**数据集**: [xiaoma26/calvin-lerobot](https://huggingface.co/datasets/xiaoma26/calvin-lerobot)  
**代码仓库**: [github.com/krys910/cv-final-task2](https://github.com/krys910/cv-final-task2)

| Split | 环境 | Episodes | 用途 |
|-------|------|----------|------|
| splitA | A | 6089 | 联合训练 |
| splitB | B | 6115 | 基础训练 |
| splitC | C | ~6000 | 联合训练 |
| splitABC | A+B+C | ~18000 | 联合训练集 |
| splitD | D | 5124 | Zero-shot 测试 |

---

## 环境配置

```bash
# 建议使用 Python 3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# WandB 登录 (实验报告需要)
wandb login
```

**硬件要求**: 建议使用 NVIDIA GPU (≥16GB 显存)。完整训练约需数小时。

---

## 快速开始

### 一键运行完整流程

```bash
chmod +x scripts/*.sh

# 完整实验 (~70GB 数据下载)
bash scripts/run_all.sh

# 快速冒烟测试 (每 split 20 episodes, 少量 step)
QUICK=1 bash scripts/run_all.sh
```

### 分步运行

```bash
# 1. 下载并转换数据集 (v2.1 → v3.0)
python scripts/prepare_datasets.py

# 2. 阶段 1 — 基础策略训练 (仅环境 B)
bash scripts/train_base_b.sh

# 3. 阶段 2 — 联合训练 (A+B+C, 相同超参数)
bash scripts/train_joint_abc.sh

# 4. 阶段 3 — Zero-shot 评估 (环境 D)
bash scripts/eval_d.sh
```

---

## 实验设计

### 阶段 1: 基础策略训练
- **数据**: 仅 splitB (环境 B)
- **算法**: LeRobot ACT
- **输出**: `outputs/act_base_B/`

### 阶段 2: 多环境联合训练
- **数据**: splitABC (A+B+C)
- **网络与超参数**: 与阶段 1 完全相同 (`configs/act_calvin.yaml`)
- **输出**: `outputs/act_joint_ABC/`

### 阶段 3: Zero-shot 跨环境泛化
- **数据**: splitD (训练时完全未见)
- **对比**: Base (B) vs Joint (A+B+C)
- **指标**: Action L1 Loss
- **输出**: `outputs/eval_env_d/`

---

## WandB 可视化 (实验报告必需)

训练过程自动记录到 WandB 项目 `calvin-act-cross-env`:

| 曲线 | WandB Key |
|------|-----------|
| 训练 Loss | `train/loss`, `train/l1_loss` |
| 验证 Action L1 | `val/l1_loss`, `val/loss` |
| KL Loss (VAE) | `train/kld_loss`, `val/kld_loss` |

### 导出报告用图表

```bash
# 在 WandB 网页找到 run 路径后导出
python scripts/export_wandb_plots.py <your-entity>/calvin-act-cross-env/runs/<run_id> \
  --output-dir report/figures/base_B

python scripts/export_wandb_plots.py <your-entity>/calvin-act-cross-env/runs/<run_id> \
  --output-dir report/figures/joint_ABC
```

也可直接在 WandB 网页 **Export → PNG/PDF** 下载 Loss 曲线和验证指标曲线。

---

## 共享超参数

见 `configs/act_calvin.yaml`:

| 参数 | 值 |
|------|-----|
| chunk_size | 10 |
| n_action_steps | 10 |
| batch_size | 8 |
| training steps | 50000 |
| optimizer lr | 1e-5 |
| vision backbone | ResNet-18 (ImageNet) |
| val_ratio | 10% episodes |

---

## 目录结构

```
hw3-2/
├── configs/act_calvin.yaml      # 共享超参数
├── scripts/
│   ├── prepare_datasets.py      # 数据下载/转换/合并
│   ├── train_act_calvin.py      # ACT 训练 + WandB + 验证
│   ├── eval_zero_shot.py        # 环境 D Zero-shot 评估
│   ├── export_wandb_plots.py    # WandB 图表导出
│   ├── train_base_b.sh
│   ├── train_joint_abc.sh
│   ├── eval_d.sh
│   └── run_all.sh
├── report/REPORT_TEMPLATE.md    # 实验报告模板
├── data/v30/                    # 转换后的数据集 (运行后生成)
└── outputs/                     # 模型与评估结果
```

---

## 实验报告撰写要点

1. **训练收敛对比**: 对比 Base vs Joint 的 `train/l1_loss` 和 `val/l1_loss` 曲线
2. **Zero-shot 结果**: 引用 `outputs/eval_env_d/zero_shot_results.json`
3. **Action Chunking 分析**: 讨论视觉分布偏移 (Visual Distribution Shift) 下，联合训练是否通过更多场景多样性提升泛化
4. **图表**: 必须包含 WandB 导出的 Loss 曲线和验证集指标曲线

详细模板见 [report/EXPERIMENT_REPORT.md](report/EXPERIMENT_REPORT.md)。

---

## 作业提交

完整实验报告、图表与提交步骤：

| 文件 | 说明 |
|------|------|
| [report/EXPERIMENT_REPORT.md](report/EXPERIMENT_REPORT.md) | **正式实验报告**（导出 PDF 提交） |
| [report/figures/](report/figures/) | WandB 训练/验证曲线、Zero-shot 对比图 |
| [SUBMISSION.md](SUBMISSION.md) | 提交清单（GitHub + 云盘权重） |

```bash
# 打包模型权重上传云盘
bash scripts/package_weights.sh
```

**实验结果摘要**:

| 模型 | Val L1 Loss | Zero-shot L1 (Env D) |
|------|-------------|----------------------|
| Base (B only) | 0.423 | 0.615 |
| Joint (A+B+C) | 0.433 | **0.488** (↓20.7%) |

---

## 常见问题

**Q: 数据集格式报错 (v2.1)?**  
A: 运行 `prepare_datasets.py` 会自动转换为 v3.0。

**Q: Mac 无 GPU?**  
A: 可使用 `--device mps` (Apple Silicon) 或 `--device cpu`，或 Google Colab / 学校 GPU 服务器。

**Q: 下载中断?**  
A: 重新运行 `prepare_datasets.py`，HuggingFace 会断点续传。

**Q: 禁用 WandB?**  
A: 训练时加 `--no-wandb`。
