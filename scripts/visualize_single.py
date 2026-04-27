import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import DualStreamForgeryNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image inference and styled 1x4 visualization")
    parser.add_argument("--data-root", type=str, default="dataset/casia_v1")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/formal_gpu_large/best.pt")
    parser.add_argument("--image-name", type=str, default="Sp_D_CNN_A_art0024_ani0032_0268.jpg")
    parser.add_argument("--gt-name", type=str, default="Sp_D_CNN_A_art0024_ani0032_0268_gt.png")
    parser.add_argument("--threshold", type=float, default=0.74)
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--save-path", type=str, default="outputs/single_vis/Sp_D_CNN_A_art0024_ani0032_0268_1x4.png")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find file under {root}: {filename}")
    if len(matches) > 1:
        # Prefer files under Tp/Gt if duplicates exist.
        for p in matches:
            if "Tp" in p.parts or "Gt" in p.parts:
                return p
    return matches[0]


def compute_dct_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dct = cv2.dct(gray)
    dct = np.log(np.abs(dct) + 1e-8)
    d_min = float(dct.min())
    d_max = float(dct.max())
    if d_max > d_min:
        dct = (dct - d_min) / (d_max - d_min)
    else:
        dct = np.zeros_like(dct, dtype=np.float32)
    return dct.astype(np.float32)


def build_overlay(rgb: np.ndarray, pred_mask: np.ndarray, alpha: float) -> np.ndarray:
    rgb_f = rgb.astype(np.float32) / 255.0
    red = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    overlay = rgb_f.copy()
    region = pred_mask.astype(bool)
    overlay[region] = (1.0 - alpha) * overlay[region] + alpha * red

    overlay = np.clip(overlay, 0.0, 1.0)
    return (overlay * 255.0).astype(np.uint8)


def main() -> None:
    args = parse_args()

    data_root = Path(args.data_root)
    image_path = find_file(data_root, args.image_name)
    gt_path = find_file(data_root, args.gt_name)

    # 1. 读取原图和原始GT，获取原始尺寸
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb_orig.shape[:2]

    gt_mask_orig = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt_mask_orig is None:
        raise RuntimeError(f"Failed to read mask: {gt_path}")
    gt_mask_orig = (gt_mask_orig > 127).astype(np.uint8)

    # 2. 将图像缩放到模型需要的尺寸进行推理
    rgb_resized = cv2.resize(rgb_orig, (args.image_size, args.image_size), interpolation=cv2.INTER_LINEAR)
    dct_map = compute_dct_map(rgb_resized)

    # 转换为 Tensor
    rgb_t = torch.from_numpy(rgb_resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    dct_t = torch.from_numpy(dct_map[None, ...]).float().unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamForgeryNet(image_size=args.image_size, clip_model_name=args.clip_model_name).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # 3. 模型推理 (输出尺寸为 args.image_size x args.image_size)
    with torch.no_grad():
        logits = model(rgb_t.to(device), dct_t.to(device))
        prob_map_resized = torch.sigmoid(logits)[0, 0].cpu().numpy()

    # 4. 将概率图放大回原图尺寸
    prob_map = cv2.resize(prob_map_resized, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # 5. 基于原尺寸的概率图生成预测掩码和叠加图
    pred_mask = (prob_map >= float(args.threshold)).astype(np.uint8)
    
    if args.debug:
        print(
            f"prob_map stats: min={prob_map.min():.6f}, max={prob_map.max():.6f}, mean={prob_map.mean():.6f}"
        )
        print(f"pred positive ratio @ {args.threshold:.4f}: {pred_mask.mean():.6f}")
        
    pred_overlay = build_overlay(rgb_orig, pred_mask, alpha=float(args.alpha))

    # 6. 使用原尺寸图像进行绘图
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), dpi=160)

    axes[0].imshow(rgb_orig)
    axes[0].set_title("Image")
    axes[0].axis("off")

    axes[1].imshow(gt_mask_orig, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT")
    axes[1].axis("off")

    im = axes[2].imshow(prob_map, cmap="magma", vmin=0.0, vmax=1.0)
    axes[2].set_title("Prob map")
    axes[2].axis("off")
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_ticks(np.linspace(0.0, 1.0, 6))

    axes[3].imshow(pred_overlay)
    axes[3].set_title("Pred mask")
    axes[3].axis("off")

    plt.tight_layout()

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Original Resolution: {orig_w}x{orig_h}")
    print(f"Image path: {image_path}")
    print(f"GT path: {gt_path}")
    print(f"Saved visualization: {save_path}")


if __name__ == "__main__":
    main()