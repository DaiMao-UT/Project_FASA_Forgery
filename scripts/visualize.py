import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Subset

from dataset import CasiaForgeryDataset, ensure_dir
from model import DualStreamForgeryNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize predictions: RGB | GT | Prob | Binary")
    parser.add_argument("--data-root", type=str, default="dataset/casia_v1")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="outputs/vis")
    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-large-patch14")
    return parser.parse_args()


def to_panel(rgb: np.ndarray, gt: np.ndarray, prob: np.ndarray, threshold: float) -> np.ndarray:
    gt_u8 = (gt * 255.0).astype(np.uint8)
    prob_u8 = (np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
    pred_u8 = ((prob >= threshold).astype(np.uint8) * 255)

    gt_rgb = cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2RGB)
    prob_heat = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
    prob_heat = cv2.cvtColor(prob_heat, cv2.COLOR_BGR2RGB)
    pred_rgb = cv2.cvtColor(pred_u8, cv2.COLOR_GRAY2RGB)

    return np.concatenate([rgb, gt_rgb, prob_heat, pred_rgb], axis=1)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CasiaForgeryDataset(
        root_dir=args.data_root,
        image_size=args.image_size,
        include_au=True,
        include_tp=True,
        use_lists=True,
    )

    n = min(args.num_samples, len(dataset))
    subset = Subset(dataset, list(range(n)))

    model = DualStreamForgeryNet(image_size=args.image_size, clip_model_name=args.clip_model_name).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    ensure_dir(args.save_dir)

    with torch.no_grad():
        for i in range(n):
            rgb_t, dct_t, mask_t = subset[i]
            rgb = rgb_t.unsqueeze(0).to(device)
            dct = dct_t.unsqueeze(0).to(device)

            logits = model(rgb, dct)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            rgb_np = (rgb_t.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            gt_np = mask_t[0].numpy()

            panel = to_panel(rgb_np, gt_np, prob, args.threshold)
            out_path = Path(args.save_dir) / f"sample_{i:04d}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    print(f"Saved {n} visualizations to {args.save_dir}")


if __name__ == "__main__":
    main()
