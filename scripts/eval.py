import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

from dataset import create_cross_dataset_loader, ensure_dir
from model import DualStreamForgeryNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset evaluation on CASIA v1")
    parser.add_argument("--v1-root", type=str, default="dataset/casia_v1")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="outputs")
    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--strict-pairing", action="store_true")
    parser.add_argument("--scan-thresholds", action="store_true")
    parser.add_argument("--scan-start", type=float, default=0.05)
    parser.add_argument("--scan-end", type=float, default=0.95)
    parser.add_argument("--scan-step", type=float, default=0.01)
    return parser.parse_args()


def compute_metrics(all_probs: np.ndarray, all_labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred_bin = (all_probs >= threshold).astype(np.uint8)
    label_bin = (all_labels >= 0.5).astype(np.uint8)

    mean_f1 = float(f1_score(label_bin, pred_bin, zero_division=0))

    if label_bin.min() == label_bin.max():
        auc = float("nan")
    else:
        auc = float(roc_auc_score(label_bin, all_probs))

    return {"pixel_auc": auc, "mean_f1": mean_f1}


def scan_thresholds(
    all_probs: np.ndarray,
    all_labels: np.ndarray,
    start: float,
    end: float,
    step: float,
) -> Dict[str, object]:
    label_bin = (all_labels >= 0.5).astype(np.uint8)

    rows: List[Dict[str, float]] = []
    best_threshold = start
    best_f1 = -1.0

    if step <= 0:
        raise ValueError("scan-step must be > 0")
    if end < start:
        raise ValueError("scan-end must be >= scan-start")

    thresholds = np.arange(start, end + 1e-12, step)
    for t in thresholds:
        pred_bin = (all_probs >= t).astype(np.uint8)
        f1 = float(f1_score(label_bin, pred_bin, zero_division=0))
        rows.append({"threshold": round(float(t), 4), "f1": f1})

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(t)

    return {
        "best_threshold": round(best_threshold, 4),
        "best_f1": best_f1,
        "scan_start": start,
        "scan_end": end,
        "scan_step": step,
        "scan": rows,
    }


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = create_cross_dataset_loader(
        root_dir=args.v1_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        strict_pairing=args.strict_pairing,
    )

    model = DualStreamForgeryNet(image_size=args.image_size, clip_model_name=args.clip_model_name).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for rgb, dct, mask in tqdm(loader, desc="eval", leave=False):
            rgb = rgb.to(device, non_blocking=True)
            dct = dct.to(device, non_blocking=True)

            logits = model(rgb, dct)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy().reshape(-1))
            all_labels.append(mask.numpy().reshape(-1))

    all_probs_np = np.concatenate(all_probs)
    all_labels_np = np.concatenate(all_labels)

    if args.scan_thresholds:
        # PRD-oriented evaluation: select best threshold first, then report final metrics at that threshold.
        scan_result = scan_thresholds(
            all_probs=all_probs_np,
            all_labels=all_labels_np,
            start=args.scan_start,
            end=args.scan_end,
            step=args.scan_step,
        )
        final_threshold = float(scan_result["best_threshold"])
        final_eval = compute_metrics(all_probs_np, all_labels_np, final_threshold)
        final_metrics = {
            "pixel_auc": final_eval["pixel_auc"],
            "best_threshold": scan_result["best_threshold"],
            "best_f1": scan_result["best_f1"],
            "final_threshold": final_threshold,
            "final_mean_f1": final_eval["mean_f1"],
        }

        print(f"Pixel-level AUC: {final_metrics['pixel_auc']:.6f}")
        print(
            f"Final Mean F1 (best threshold={final_metrics['final_threshold']:.4f}): "
            f"{final_metrics['final_mean_f1']:.6f}"
        )
        print(
            f"Threshold scan best: threshold={scan_result['best_threshold']:.4f}, "
            f"f1={scan_result['best_f1']:.6f}"
        )
    else:
        metrics = compute_metrics(all_probs_np, all_labels_np, args.threshold)
        final_metrics = dict(metrics)
        final_metrics["threshold"] = args.threshold
        final_metrics["final_threshold"] = args.threshold
        final_metrics["final_mean_f1"] = metrics["mean_f1"]

        print(f"Pixel-level AUC: {metrics['pixel_auc']:.6f}")
        print(f"Mean F1 (threshold={args.threshold}): {metrics['mean_f1']:.6f}")

    ensure_dir(args.save_dir)
    out_path = Path(args.save_dir) / "eval_metrics_v1.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    if args.scan_thresholds:
        scan_path = Path(args.save_dir) / "threshold_scan.json"
        payload = {
            "pixel_auc": final_metrics["pixel_auc"],
            "final_threshold": final_metrics["final_threshold"],
            "final_mean_f1": final_metrics["final_mean_f1"],
            **scan_result,
        }
        with scan_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        final_out = Path(args.save_dir) / "final_metrics_v1.json"
        with final_out.open("w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=2)


if __name__ == "__main__":
    main()
