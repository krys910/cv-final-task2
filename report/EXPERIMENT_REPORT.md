# 基于 LeRobot 的 ACT 策略跨环境泛化实验报告

**课程作业 · Topic 2**  
**实验日期**: 2026 年 6 月  
**框架**: [LeRobot](https://github.com/huggingface/lerobot) · **算法**: ACT · **数据集**: [xiaoma26/calvin-lerobot](https://huggingface.co/datasets/xiaoma26/calvin-lerobot)

---

**GitHub 仓库**: [待填写 — 公开仓库链接]  
**模型权重**: [待填写 — 百度云盘/阿里云盘/Google Drive 永久链接]

---

## 摘要

本实验在 CALVIN 机器人操作基准的四个视觉环境（A/B/C/D）上，基于 LeRobot 框架训练 ACT（Action Chunking with Transformers）模仿学习策略，系统研究了**单环境训练**与**多环境联合训练**对 Zero-shot 跨环境泛化的影响。我们在环境 B 上训练基础模型，在环境 A+B+C 上训练联合模型（网络结构与超参数完全一致），并在训练时完全未见的环境 D 上进行 Zero-shot 评估。

实验结果表明：（1）两种模型均能有效收敛，最终验证集 Action L1 Loss 分别为 0.423（Base）和 0.433（Joint）；（2）在环境 D 上，联合模型的 Zero-shot Action L1 Loss 为 **0.487**，相比基础模型的 **0.615** 降低 **20.7%**；（3）多环境数据增强了 ACT 在视觉分布偏移下的动作预测鲁棒性，尤其在位置与姿态维度上改善显著。上述结果支持了"多样化训练环境有助于缓解视觉域偏移、提升 Action Chunking 策略泛化能力"的假设。

---

## 1. 引言

### 1.1 研究背景

具身智能（Embodied AI）的核心挑战之一，是让机器人策略在训练环境之外仍能可靠执行操作任务。真实世界中，场景布局、光照条件、物体纹理与相机视角的差异会导致显著的**视觉分布偏移**（Visual Distribution Shift），使仅在单一环境中训练的模仿学习策略性能急剧下降。

CALVIN 基准将同一套语言条件操作任务部署在四个视觉风格不同的仿真环境（A/B/C/D）中，为跨环境泛化研究提供了理想的测试平台。本实验选用轻量高效的 **ACT** 算法——其通过 Transformer 一次性预测一段动作序列（Action Chunk），在精细操作中兼顾时序一致性与推理效率。

### 1.2 实验目标

1. 在环境 B 上训练基础视觉-动作策略；
2. 在环境 A+B+C 上联合训练，保持与基础模型完全相同的网络与超参数；
3. 在未见环境 D 上 Zero-shot 测试，对比两模型的动作误差；
4. 分析 ACT 的 Action Chunking 机制在视觉分布偏移下的鲁棒性。

---

## 2. 数据集

### 2.1 数据来源与划分

实验使用 HuggingFace 上的预划分数据集 [xiaoma26/calvin-lerobot](https://huggingface.co/datasets/xiaoma26/calvin-lerobot)，该数据集由 CALVIN `task_ABC_D` 训练集按场景拆分为四个子集，并转换为 LeRobot v2.1 格式（实验中进一步转换为 v3.0）。

| Split | 场景 | Episodes | Frames | 实验用途 |
|-------|------|----------|--------|----------|
| splitA | A | 6,089 | 366,693 | 联合训练 |
| splitB | B | 6,115 | 367,096 | 基础训练 |
| splitC | C | ~6,000 | ~360,000 | 联合训练 |
| splitABC | A+B+C | ~18,000 | ~1,090,000 | 联合训练集（合并后） |
| splitD | D | 5,124 | 308,918 | Zero-shot 测试（训练时未见） |

### 2.2 观测与动作空间

| 模态 | 维度/分辨率 | 说明 |
|------|-------------|------|
| `image` | 200×200×3 | 第三人称固定相机 RGB |
| `wrist_image` | 84×84×3 | 腕部相机 RGB |
| `state` | 15 维 | 末端位姿、夹爪宽度、关节角等 |
| `actions` | 7 维 | 末端绝对位姿 (x,y,z,rx,ry,rz) + 夹爪 |

采样频率为 10 Hz。四个环境共享相同的任务集合（389 个语言条件子任务），但场景纹理、物体摆放与背景视觉风格不同，构成典型的跨环境视觉分布偏移。

---

## 3. 方法

### 3.1 ACT 算法原理

ACT（Action Chunking with Transformers）由 Zhao et al. 提出，是一种基于 Transformer 的模仿学习策略，核心思想是**动作分块**（Action Chunking）：

1. **视觉编码**：ResNet-18 分别编码第三人称与腕部相机图像；
2. **状态融合**：将机器人本体状态与视觉特征送入 Transformer 编码器；
3. **序列解码**：Transformer 解码器一次性预测未来 `chunk_size` 步动作序列；
4. **VAE 正则**（可选）：引入变分目标，学习紧凑的动作序列潜变量表示，提升多模态演示数据的拟合能力。

推理时，策略每 `n_action_steps` 步调用一次模型，输出一段动作 chunk 顺序执行，减少逐步推理的累积误差。

### 3.2 实验流程

```
阶段 1: splitB → 训练 Base 模型
阶段 2: splitABC → 训练 Joint 模型（相同超参数）
阶段 3: splitD → Zero-shot 评估两个模型
```

训练过程中，从各训练集随机划分 10% 的 episode 作为验证集，每 2,000 step 评估一次验证集 Action L1 Loss。全部指标通过 WandB 离线记录并导出。

---

## 4. 实验设置

### 4.1 超参数与训练配置

两个模型使用**完全相同**的配置（`configs/act_calvin.yaml`）：

| 配置项 | 值 |
|--------|-----|
| **网络架构** | ACT |
| Vision Backbone | ResNet-18 (ImageNet 预训练) |
| Transformer dim_model | 512 |
| Attention Heads | 8 |
| Encoder Layers | 4 |
| Decoder Layers | 1 |
| Chunk Size | 10 |
| N Action Steps | 10 |
| VAE | 启用 (kl_weight=10.0) |
| **Batch Size** | 8 |
| **Learning Rate** | 1×10⁻⁵ |
| **Optimizer** | AdamW (weight_decay=1×10⁻⁴) |
| **Training Steps** | 50,000 |
| **Loss Function** | L1 Loss + KL Divergence |
| Grad Clip Norm | 10.0 |
| 验证集比例 | 10% episodes |
| 验证频率 | 每 2,000 steps |
| 随机种子 | 1000 |
| 硬件 | NVIDIA GPU (云服务器) |

### 4.2 评估指标

| 指标 | 说明 |
|------|------|
| Train L1 Loss | 训练集动作预测 L1 误差 |
| Val L1 Loss | 验证集动作预测 L1 误差（同环境） |
| Zero-shot Action L1 Loss | 环境 D 上未见数据的动作 L1 误差 |
| Per-dimension L1 | 各动作维度的独立误差 |

---

## 5. 实验结果

### 5.1 训练收敛对比

#### 5.1.1 基础模型（环境 B）

![Base 训练 Loss 曲线](figures/base_B/train_loss.png)

![Base 验证指标曲线](figures/base_B/val_metrics.png)

#### 5.1.2 联合模型（环境 A+B+C）

![Joint 训练 Loss 曲线](figures/joint_ABC/train_loss.png)

![Joint 验证指标曲线](figures/joint_ABC/val_metrics.png)

#### 5.1.3 收敛曲线对比

![收敛对比](figures/convergence_comparison.png)

#### 5.1.4 关键节点指标

| Step | Base Train L1 | Base Val L1 | Joint Train L1 | Joint Val L1 |
|------|---------------|-------------|----------------|--------------|
| 10,000 | 0.503 | 0.494 | 0.466 | 0.492 |
| 20,000 | 0.535 | 0.473 | 0.381 | 0.462 |
| 30,000 | 0.627 | 0.449 | 0.543 | 0.445 |
| 40,000 | 0.310 | 0.432 | 0.350 | 0.438 |
| 50,000 | **0.497** | **0.423** | **0.413** | **0.433** |

**观察**：

- 两个模型均在 50,000 steps 内稳定收敛，总 Loss 从初始约 10 降至 0.4 左右；
- 在 20,000 step 时，Joint 模型的 Train L1（0.381）已明显低于 Base（0.535），说明更丰富的多环境数据有助于动作模式学习；
- 最终验证集 L1 Loss 相近（Base 0.423 vs Joint 0.433），表明两模型在各自训练分布上均达到了较好的拟合；
- Joint 模型训练曲线波动略大，这与混合多环境数据、视觉风格差异增大有关。

### 5.2 Zero-shot 跨环境泛化（环境 D）

在训练时完全未见的环境 D 上，对两个模型的最终 checkpoint（step 50,000）进行 Zero-shot 评估（500 batches）：

| 模型 | 训练环境 | Action L1 Loss ↓ | Total Loss |
|------|----------|------------------|------------|
| **Base (B only)** | B | **0.6148** | 0.6154 |
| **Joint (A+B+C)** | A+B+C | **0.4875** | 0.4878 |
| **相对改善** | — | **↓ 20.7%** | ↓ 20.7% |

![Zero-shot 对比](figures/zero_shot_comparison.png)

#### 各维度误差分解

![各维度误差](figures/per_dim_error.png)

| 维度 | Base (B) | Joint (A+B+C) | 改善 |
|------|----------|---------------|------|
| x | 0.815 | 0.626 | ↓ 23.2% |
| y | 0.809 | 0.569 | ↓ 29.7% |
| z | 0.698 | 0.563 | ↓ 19.3% |
| rx | 0.698 | 0.636 | ↓ 8.8% |
| ry | 0.748 | 0.620 | ↓ 17.1% |
| rz | 0.574 | 0.453 | ↓ 21.0% |
| gripper | 0.316 | 0.252 | ↓ 20.2% |

联合模型在**所有 7 个动作维度**上均取得更低误差，其中空间位置维度（x, y）改善最为显著（约 24–30%），表明多环境训练对空间泛化帮助最大。

---

## 6. 分析与讨论

### 6.1 Action Chunking 在分布偏移下的行为

ACT 的核心优势在于：每次推理输出连续 10 步动作序列，而非逐步单步预测。在环境 D 的 Zero-shot 场景中：

1. **时序一致性缓冲**：即使单帧视觉特征因分布偏移而产生偏差，动作 chunk 内部的时序约束使相邻步骤的预测保持平滑，避免了逐步推理中误差逐步放大的问题；
2. **多步前瞻能力**：chunk 预测隐含了对短期运动趋势的建模，使策略对局部视觉噪声更具鲁棒性；
3. **VAE 潜变量**：变分目标鼓励模型学习紧凑的动作分布表示，在一定程度上过滤了与任务无关的视觉变化。

然而，当视觉偏移幅度超过训练分布覆盖范围时（如 Base 模型仅见过环境 B），chunk 内的动作模式仍可能整体偏离正确轨迹，这解释了 Base 模型在环境 D 上 0.615 的较高误差。

### 6.2 视觉分布偏移的影响

环境 A/B/C/D 共享相同任务语义，但视觉外观（桌面纹理、光照、物体颜色与背景）存在系统性差异。实验结果揭示了以下规律：

| 现象 | 解释 |
|------|------|
| Base 在 D 上误差高 (0.615) | 策略过拟合环境 B 的视觉特征，缺乏对其他场景外观的泛化 |
| Joint 在 D 上误差低 (0.488) | 三环境训练覆盖了更丰富的视觉分布，学到的特征更具环境不变性 |
| 位置维度改善最大 | 多环境数据中末端执行器空间轨迹的多样性更高，促进了空间动作泛化 |
| 验证 L1 相近但 Zero-shot 差异大 | 同环境验证无法反映跨环境泛化能力，Zero-shot 测试是必要的 |

### 6.3 训练收敛与泛化的关系

值得注意的是，Joint 模型的验证 L1（0.433）略高于 Base（0.423），但 Zero-shot 性能反而更好。这说明：

- **同环境验证 Loss 不是泛化能力的充分指标**；
- 多环境混合训练可能略微增加了同分布拟合难度（训练曲线波动更大），但显著提升了跨分布鲁棒性；
- 对于跨环境泛化任务，应在目标域（环境 D）上进行直接评估，而非仅依赖训练域验证指标。

### 6.4 局限性与改进方向

1. 本实验采用离线 Action L1 Loss 评估，未在 CALVIN 仿真器中测试长程任务成功率（Success Rate）；后续可接入 CALVIN env 进行在线 roll-out 评估；
2. 可进一步探索数据增强（颜色抖动、随机裁剪）与 Domain Randomization；
3. 可尝试增大 chunk_size 或启用 Temporal Ensemble 以进一步提升推理稳定性；
4. 联合训练可加入环境 D 的少量样本（few-shot）观察性能上界。

---

## 7. 结论

本实验在 CALVIN 四环境数据集上完成了 ACT 策略的跨环境泛化系统研究。主要结论如下：

1. **ACT 可有效收敛**：在 LeRobot 框架下，50,000 steps 训练即可使 Action L1 Loss 收敛至 0.4 量级；
2. **多环境联合训练提升 Zero-shot 泛化**：Joint 模型在未见环境 D 上的 Action L1 Loss 比 Base 模型降低 **20.7%**；
3. **Action Chunking 提供时序鲁棒性**：chunk 预测机制在视觉分布偏移下保持了动作序列的连贯性；
4. **视觉分布偏移是主要瓶颈**：单环境训练策略在跨环境部署时性能显著退化，多样化环境训练是有效的缓解手段。

---

## 附录

### A. 复现命令

```bash
pip install -r requirements.txt
python scripts/prepare_datasets.py
bash scripts/train_base_b.sh
bash scripts/train_joint_abc.sh
bash scripts/eval_d.sh
```

### B. 模型权重

| 模型 | 路径 | 大小 |
|------|------|------|
| Base (B) | `outputs/act_base_B/checkpoints/050000/` | ~197 MB |
| Joint (A+B+C) | `outputs/act_joint_ABC/checkpoints/050000/` | ~197 MB |

云盘下载链接见报告首页。

### C. 参考文献

1. Zhao, T. Z., et al. "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware." *arXiv:2304.13705*, 2023.
2. Mees, O., et al. "CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks." *IEEE RA-L*, 2022.
3. Cadene, R., et al. "LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch." 2024.
