# 作业提交清单

## 提交内容对照

| 要求 | 状态 | 文件/操作 |
|------|------|-----------|
| 4.1 实验报告 PDF | ✅ 待导出 | `report/EXPERIMENT_REPORT.pdf` 或 Overleaf 编译 |
| Overleaf 项目包 | ✅ 已生成 | **`report/report_overleaf.zip`** |
| WandB Loss 曲线 | ✅ 已完成 | `report/figures/*/train_loss.png` |
| WandB 验证指标曲线 | ✅ 已完成 | `report/figures/*/val_metrics.png` |
| 超参数与指标表格 | ✅ 已完成 | 报告第 4、5 节 |
| 4.2 GitHub 公开仓库 | ⬜ 待上传 | 见下方步骤 |
| README 环境/训练/测试说明 | ✅ 已完成 | `README.md` |
| 4.3 模型权重云盘链接 | ⬜ 待上传 | 见下方步骤 |

---

## 你需要完成的 3 步

### 步骤 1：导出 PDF 报告

**方式 A — VS Code / Typora**：打开 `report/EXPERIMENT_REPORT.md`，导出为 PDF。

**方式 B — Pandoc**（若已安装）：

```bash
cd report
pandoc EXPERIMENT_REPORT.md -o EXPERIMENT_REPORT.pdf \
  --pdf-engine=xelatex -V CJKmainfont="PingFang SC" \
  --resource-path=.:figures
```

**方式 C — 浏览器打印**：用 Markdown 预览打开报告，Ctrl+P → 存为 PDF。

导出前，在报告首页填写你的 **GitHub 链接** 和 **云盘链接**。

---

### 步骤 2：推送 GitHub 公开仓库

```bash
cd hw3-2
git init
git add .
git commit -m "ACT cross-environment generalization on CALVIN"
# 在 GitHub 创建公开仓库后:
git remote add origin https://github.com/<你的用户名>/calvin-act-cross-env.git
git push -u origin main
```

将仓库链接填入报告首页。

> 注意：`outputs/` 和 `data/` 已在 `.gitignore` 中，不会上传大文件。

---

### 步骤 3：上传模型权重

```bash
bash scripts/package_weights.sh
```

将 `submissions/model_weights/` 下的两个 `.tar.gz` 上传至云盘，设置**永久有效 + 公开下载**，将链接填入报告首页。

| 文件 | 说明 |
|------|------|
| `act_base_B_step50000.tar.gz` | 基础模型（环境 B） |
| `act_joint_ABC_step50000.tar.gz` | 联合模型（A+B+C） |

---

## 实验结果速查

| 指标 | Base (B) | Joint (A+B+C) |
|------|----------|---------------|
| 最终 Val L1 Loss | 0.423 | 0.433 |
| Zero-shot L1 (Env D) | 0.615 | **0.488** |
| 泛化改善 | — | **↓ 20.7%** |

---

## 提交文件列表

1. `EXPERIMENT_REPORT.pdf` — 实验报告
2. GitHub 仓库链接 — 代码
3. 云盘链接 — 模型权重
