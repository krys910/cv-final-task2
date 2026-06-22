#!/usr/bin/env bash
# 打包最优模型权重，用于上传云盘
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="submissions/model_weights"
mkdir -p "$OUT"

echo "打包 Base 模型 (step 50000)..."
tar -czf "$OUT/act_base_B_step50000.tar.gz" \
  -C outputs/act_base_B/checkpoints/050000/pretrained_model .

echo "打包 Joint 模型 (step 50000)..."
tar -czf "$OUT/act_joint_ABC_step50000.tar.gz" \
  -C outputs/act_joint_ABC/checkpoints/050000/pretrained_model .

echo ""
echo "打包完成:"
ls -lh "$OUT"/*.tar.gz
echo ""
echo "请将 $OUT/ 下的文件上传至百度云盘/阿里云盘，并在报告中填写下载链接。"
