# FASA 图像篡改定位

[English](README.md) | [简体中文](README_zh.md)

这是一个基于 PyTorch 的双流图像篡改定位实现，融合了：

- 冻结 CLIP 视觉编码器提取的语义特征
- DCT 频域 CNN 提取的异常伪影特征

项目面向跨库评估场景：

- 在 CASIA v2 上训练/验证
- 在 CASIA v1 上测试

## 项目特性

- 双流架构（RGB 语义 + DCT 频域）
- 冻结 CLIP 主干网络（默认 openai/clip-vit-large-patch14）
- BCEWithLogits + Dice 混合损失，适配类别不平衡
- 跨库评估指标：像素级 AUC 与 Mean F1
- 支持阈值扫描，并按最优阈值输出最终指标
- 一条命令端到端流水线（训练 -> 评估 -> 可视化）
- 支持单图 1x4 可视化，输出按原图尺寸展示

## 仓库结构

```text
.
├── dataset/
│   ├── casia_v1/
│   └── casia_v2/
├── scripts/
│   ├── dataset.py
│   ├── model.py
│   ├── loss.py
│   ├── train.py
│   ├── eval.py
│   ├── visualize.py
│   ├── visualize_single.py
│   └── pipeline.py
├── sample/
│   └── Sp_D_CNN_A_art0024_ani0032_0268_1x4.png
├── requirements.txt
├── README.md
└── README_zh.md
```

## 环境准备

### 1）创建环境（conda 示例）

```bash
conda create -n fasa-gpu python=3.11 -y
conda activate fasa-gpu
```

### 2）安装依赖

```bash
pip install -r requirements.txt
```

说明：

- 建议安装与你本机 CUDA 版本匹配的 PyTorch CUDA 构建。
- 若使用纯 CPU 环境，训练与推理速度会明显下降。

## 数据集准备

期望目录结构：

```text
dataset/
├── casia_v1/
│   ├── Au/
│   ├── Tp/
│   └── Gt/
└── casia_v2/
    ├── Au/
    ├── Tp/
    └── Gt/
```

### 方式 A：手动准备

将 CASIA 数据按上述目录结构放置即可。

注意：本项目不直接分发 CASIA 数据集，请确保你的下载和使用行为符合其许可与使用条款。

## 示例效果

![单图可视化示例](sample/Sp_D_CNN_A_art0024_ani0032_0268_1x4.png)

## 训练

```bash
python scripts/train.py \
  --v2-root dataset/casia_v2 \
  --save-dir checkpoints/formal_gpu_large \
  --epochs 20 \
  --batch-size 4 \
  --num-workers 2 \
  --grad-accum-steps 1 \
  --amp \
  --clip-model-name openai/clip-vit-large-patch14
```

## 跨库评估（CASIA v1）

```bash
python scripts/eval.py \
  --v1-root dataset/casia_v1 \
  --checkpoint <your_checkpoint_path> \
  --scan-thresholds \
  --scan-start 0.05 \
  --scan-end 0.95 \
  --scan-step 0.01 \
  --save-dir outputs/formal_gpu_large_eval \
  --clip-model-name openai/clip-vit-large-patch14
```

主要输出文件：

- outputs/formal_gpu_large_eval/eval_metrics_v1.json
- outputs/formal_gpu_large_eval/threshold_scan.json
- outputs/formal_gpu_large_eval/final_metrics_v1.json

## 一键流水线

```bash
python scripts/pipeline.py \
  --v2-root dataset/casia_v2 \
  --v1-root dataset/casia_v1 \
  --save-dir checkpoints/formal_gpu_large \
  --eval-save-dir outputs/formal_gpu_large_eval \
  --vis-save-dir outputs/formal_gpu_large_vis \
  --epochs 20 \
  --batch-size 4 \
  --num-workers 2 \
  --amp
```

流水线将依次执行：

1. 训练（或通过 --skip-train --checkpoint ... 跳过）
2. 阈值扫描评估
3. 使用最终最优阈值进行可视化

## 单图可视化（原图尺寸输出）

```bash
python scripts/visualize_single.py \
  --data-root dataset/casia_v1 \
  --checkpoint <your_checkpoint_path> \
  --image-name Sp_D_CNN_A_art0024_ani0032_0268.jpg \
  --gt-name Sp_D_CNN_A_art0024_ani0032_0268_gt.png \
  --threshold 0.3 \
  --debug \
  --save-path outputs/single_vis/Sp_D_CNN_A_art0024_ani0032_0268_1x4.png
```

--debug 会输出概率图统计信息与当前阈值下的正样本占比，便于快速定位阈值问题。

## 复现建议

- 训练、评估、推理尽量保持在同一环境中执行。
- 除非模型缓存完整，否则不建议开启 HuggingFace 离线模式。
- 可视化时优先使用 final_metrics_v1.json 中记录的阈值。

## 许可证

发布前请补充你希望采用的开源许可证（如 MIT / Apache-2.0）。

## 致谢

- CASIA 图像篡改数据集
- OpenAI CLIP 模型体系
- PyTorch 与 HuggingFace Transformers 生态
