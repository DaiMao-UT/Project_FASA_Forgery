# FASA Forgery Localization

[English](README.md) | [简体中文](README_zh.md)

A PyTorch implementation of dual-stream image forgery localization that fuses:

- semantic features from a frozen CLIP vision encoder
- frequency artifacts from DCT-domain CNN features

The project is designed for cross-dataset evaluation:

- train/val on CASIA v2
- test on CASIA v1

## Highlights

- Dual-stream architecture (`RGB semantic + DCT frequency`)
- Frozen CLIP backbone (`openai/clip-vit-large-patch14` by default)
- BCEWithLogits + Dice hybrid loss for class imbalance
- Cross-dataset evaluation with Pixel-level AUC and Mean F1
- Threshold scan and final metric reporting at best threshold
- End-to-end one-command pipeline (`train -> eval -> visualize`)
- Single-image 1x4 visualization with original-resolution output

## Repository Structure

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

## Environment Setup

### 1) Create environment (example with conda)

```bash
conda create -n fasa-gpu python=3.11 -y
conda activate fasa-gpu
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

Notes:

- Please install the CUDA-enabled PyTorch build that matches your local CUDA runtime.
- If you use CPU-only environment, inference/training will be slower.

## Dataset Preparation

Expected layout:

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

### Option A: Prepare manually

Put CASIA files into the above structure directly.

This project does not redistribute CASIA directly. Please make sure your dataset usage complies with its license and terms.

## Sample Result

![Single Image Visualization Example](sample/Sp_D_CNN_A_art0024_ani0032_0268_1x4.png)

## Training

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

## Cross-dataset Evaluation (CASIA v1)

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

Main outputs:

- `outputs/formal_gpu_large_eval/eval_metrics_v1.json`
- `outputs/formal_gpu_large_eval/threshold_scan.json`
- `outputs/formal_gpu_large_eval/final_metrics_v1.json`

## One-command Pipeline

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

The pipeline executes:

1. training (or skip with `--skip-train --checkpoint ...`)
2. threshold-scanned evaluation
3. visualization using best threshold from final metrics

## Single-image Visualization (Original Resolution)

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

`--debug` prints probability-map stats and positive ratio for easier threshold diagnosis.

## Reproducibility Tips

- Keep training/evaluation/inference in the same environment.
- Avoid toggling offline HuggingFace mode unless models are fully cached.
- Prefer threshold from `final_metrics_v1.json` for final visualization.

## License

Add your preferred open-source license (for example MIT/Apache-2.0) before publishing.

## Acknowledgements

- CASIA image tampering datasets
- OpenAI CLIP model family
- PyTorch and HuggingFace Transformers ecosystem
