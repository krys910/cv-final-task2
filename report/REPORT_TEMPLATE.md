# ACT 策略跨环境泛化实验报告

> 将 `[填写]` 部分替换为你的实验结果。图表从 WandB 导出后放入 `report/figures/`。

---

## 1. 实验目的

验证 ACT (Action Chunking with Transformers) 在不同 CALVIN 环境间的泛化能力：

1. 在环境 B 上训练基础策略
2. 在环境 A+B+C 上联合训练（相同网络与超参数）
3. 在未见环境 D 上进行 Zero-shot 测试

分析 **Action Chunking 机制** 在 **视觉分布偏移 (Visual Distribution Shift)** 下的鲁棒性。

---

## 2. 实验设置

### 2.1 数据集

- 来源: [xiaoma26/calvin-lerobot](https://huggingface.co/datasets/xiaoma26/calvin-lerobot)
- 观测: 第三人称 RGB (200×200) + 腕部 RGB (84×84)
- 动作: 7-DoF 末端执行器绝对位姿 + 夹爪

### 2.2 模型与超参数

| 参数 | 值 |
|------|-----|
| Policy | ACT (LeRobot) |
| chunk_size | 10 |
| Vision Backbone | ResNet-18 |
| Batch Size | 8 |
| Training Steps | 50000 |
| Optimizer | AdamW, lr=1e-5 |

### 2.3 训练配置

| 模型 | 训练数据 | 验证数据 |
|------|----------|----------|
| Base | splitB (环境 B) | B 的 10% episodes |
| Joint | splitABC (A+B+C) | ABC 的 10% episodes |

### 2.4 评估

- 测试集: splitD (环境 D, 训练时未见)
- 指标: Action L1 Loss

---

## 3. 训练过程可视化 (WandB)

> **必须包含以下 WandB 导出图表**

### 3.1 基础模型 (环境 B) — 训练 Loss 曲线

![Base Train Loss](figures/base_B/train_loss.png)

### 3.2 基础模型 — 验证集指标曲线

![Base Val Metrics](figures/base_B/val_metrics.png)

### 3.3 联合模型 (A+B+C) — 训练 Loss 曲线

![Joint Train Loss](figures/joint_ABC/train_loss.png)

### 3.4 联合模型 — 验证集指标曲线

![Joint Val Metrics](figures/joint_ABC/val_metrics.png)

### 3.5 收敛对比分析

| 模型 | 最终 train/l1_loss | 最终 val/l1_loss | 收敛速度 |
|------|-------------------|------------------|----------|
| Base (B) | [填写] | [填写] | [填写] |
| Joint (A+B+C) | [填写] | [填写] | [填写] |

**分析**:

- 联合训练的数据量约为单环境的 [填写] 倍，Loss 下降速度 [更快/更慢/相近]
- 验证集 L1 Loss: Joint [高于/低于/相近] Base，说明 [填写]

---

## 4. Zero-shot 跨环境泛化 (环境 D)

### 4.1 定量结果

| 模型 | Action L1 Loss (Env D) | 相对 Base 改善 |
|------|------------------------|----------------|
| Base (B only) | [填写] | — |
| Joint (A+B+C) | [填写] | [填写]% |

![Zero-shot Comparison](figures/zero_shot_comparison.png)

### 4.2 各维度误差 (可选)

| 维度 | Base | Joint |
|------|------|-------|
| x | [填写] | [填写] |
| y | [填写] | [填写] |
| z | [填写] | [填写] |
| rx | [填写] | [填写] |
| ry | [填写] | [填写] |
| rz | [填写] | [填写] |
| gripper | [填写] | [填写] |

---

## 5. Action Chunking 与视觉分布偏移分析

### 5.1 Action Chunking 机制

ACT 通过 Transformer 一次预测 `chunk_size=10` 步动作序列，利用时序一致性实现精细操作。在推理时按 chunk 执行，减少逐步累积误差。

### 5.2 视觉分布偏移的影响

环境 D 与训练环境在以下方面存在差异:

- **场景布局**: 物体位置、光照、背景纹理不同
- **相机视角**: 第三人称与腕部相机的视觉特征分布偏移

### 5.3 实验结论

[填写你的分析，参考以下要点:]

1. **单环境过拟合**: Base 模型在 B 上验证 Loss 较低，但在 D 上 Action L1 Loss [高/低]，说明 [填写]
2. **多环境联合训练**: Joint 模型见过 A/B/C 三种视觉分布，对 D 的泛化 [更好/更差]，Action L1 Loss [降低/升高] [填写]%
3. **Action Chunking 鲁棒性**: 在分布偏移下，chunk 预测 [是否] 比单步预测更稳定，因为 [填写]
4. **改进方向**: 可尝试数据增强、更大 chunk_size、或 Domain Randomization

---

## 6. 总结

[3-5 句话总结实验主要发现]

---

## 附录

- 代码仓库: `hw3-2/`
- WandB Project: `calvin-act-cross-env`
- 完整结果 JSON: `outputs/eval_env_d/zero_shot_results.json`
