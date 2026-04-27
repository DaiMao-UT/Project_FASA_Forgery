import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import amp
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

from dataset import count_trainable_params, create_train_val_loaders, ensure_dir
from loss import BCEDiceLoss
from model import DualStreamForgeryNet, count_frozen_clip_params


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class StreamingMetrics:
    def __init__(self, threshold: float = 0.5, auc_max_samples: int = 2_000_000) -> None:
        self.threshold = threshold
        self.auc_max_samples = max(0, auc_max_samples)

        self.tp = 0
        self.fp = 0
        self.fn = 0

        self._auc_probs = []
        self._auc_labels = []
        self._auc_count = 0

    def update(self, probs: torch.Tensor, masks: torch.Tensor) -> None:
        probs_np = probs.detach().cpu().numpy().reshape(-1)
        labels_np = masks.detach().cpu().numpy().reshape(-1)

        pred_bin = probs_np >= self.threshold
        labels_bin = labels_np >= 0.5

        self.tp += int(np.logical_and(pred_bin, labels_bin).sum())
        self.fp += int(np.logical_and(pred_bin, np.logical_not(labels_bin)).sum())
        self.fn += int(np.logical_and(np.logical_not(pred_bin), labels_bin).sum())

        if self.auc_max_samples <= 0 or self._auc_count >= self.auc_max_samples:
            return

        remain = self.auc_max_samples - self._auc_count
        if remain <= 0:
            return

        if probs_np.size <= remain:
            self._auc_probs.append(probs_np)
            self._auc_labels.append(labels_np)
            self._auc_count += int(probs_np.size)
        else:
            self._auc_probs.append(probs_np[:remain])
            self._auc_labels.append(labels_np[:remain])
            self._auc_count += int(remain)

    def compute(self) -> Dict[str, float]:
        denom = (2 * self.tp + self.fp + self.fn)
        f1 = 0.0 if denom == 0 else float((2 * self.tp) / denom)

        auc = float("nan")
        if self._auc_count > 0:
            probs = np.concatenate(self._auc_probs)
            labels = np.concatenate(self._auc_labels)
            labels_bin = (labels >= 0.5).astype(np.uint8)
            if labels_bin.min() != labels_bin.max():
                auc = float(roc_auc_score(labels_bin, probs))

        return {"f1": f1, "auc": auc}


def run_epoch(
    model: DualStreamForgeryNet,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: amp.GradScaler,
    grad_accum_steps: int,
    train_mode: bool,
    max_batches: int,
    auc_max_samples: int,
) -> Tuple[float, Dict[str, float]]:
    if train_mode:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    processed_steps = 0
    metrics_tracker = StreamingMetrics(threshold=0.5, auc_max_samples=auc_max_samples)

    if train_mode:
        optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc="train" if train_mode else "val", leave=False)
    for step, batch in enumerate(pbar, start=1):
        if max_batches > 0 and step > max_batches:
            break
        rgb, dct, mask = [x.to(device, non_blocking=True) for x in batch]

        with torch.set_grad_enabled(train_mode):
            with amp.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(rgb, dct)
                loss = criterion(logits, mask)

            probs = torch.sigmoid(logits)

            if train_mode:
                loss_to_backward = loss / grad_accum_steps
                scaler.scale(loss_to_backward).backward()

                if step % grad_accum_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

        running_loss += float(loss.item())
        processed_steps += 1
        metrics_tracker.update(probs, mask)

    if train_mode and len(loader) % grad_accum_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    epoch_loss = running_loss / max(1, processed_steps)
    metrics = metrics_tracker.compute()

    return epoch_loss, metrics


def save_checkpoint(path: Path, model: DualStreamForgeryNet, epoch: int, metrics: Dict[str, float]) -> None:
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "metrics": metrics,
    }
    torch.save(ckpt, path)


def save_training_state(
    path: Path,
    model: DualStreamForgeryNet,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler,
    epoch: int,
    metrics: Dict[str, float],
    best_f1: float,
    wait: int,
    history,
) -> None:
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "metrics": metrics,
        "best_f1": best_f1,
        "wait": wait,
        "history": history,
    }
    torch.save(ckpt, path)


def load_training_state(
    path: str,
    model: DualStreamForgeryNet,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler,
    device: torch.device,
):
    ckpt = torch.load(path, map_location=device)
    state_dict = ckpt.get("model_state", ckpt)
    model.load_state_dict(state_dict, strict=True)

    if "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    if "scaler_state" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state"])

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_f1 = float(ckpt.get("best_f1", -1.0))
    wait = int(ckpt.get("wait", 0))
    history = ckpt.get("history", [])

    return start_epoch, best_f1, wait, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dual-stream CASIA forgery localization model")
    parser.add_argument("--v2-root", type=str, default="dataset/casia_v2")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--strict-pairing", action="store_true")
    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--auc-max-samples", type=int, default=2_000_000)
    parser.add_argument("--resume", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.save_dir)

    train_loader, val_loader = create_train_val_loaders(
        v2_root=args.v2_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
        strict_pairing=args.strict_pairing,
    )

    model = DualStreamForgeryNet(
        clip_model_name=args.clip_model_name,
        image_size=args.image_size,
    ).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    clip_total, clip_trainable = count_frozen_clip_params(model)
    print(f"Device: {device}")
    print(f"Trainable params: {count_trainable_params(model):,}")
    print(f"CLIP params total/trainable: {clip_total:,}/{clip_trainable:,}")

    start_epoch = 1
    best_f1 = -1.0
    wait = 0
    history = []

    if args.resume:
        start_epoch, best_f1, wait, history = load_training_state(
            path=args.resume,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
        )
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}, best_f1={best_f1:.4f}, wait={wait}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_amp=args.amp,
            scaler=scaler,
            grad_accum_steps=max(1, args.grad_accum_steps),
            train_mode=True,
            max_batches=max(0, args.max_train_batches),
            auc_max_samples=max(0, args.auc_max_samples),
        )

        val_loss, val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_amp=args.amp,
            scaler=scaler,
            grad_accum_steps=max(1, args.grad_accum_steps),
            train_mode=False,
            max_batches=max(0, args.max_val_batches),
            auc_max_samples=max(0, args.auc_max_samples),
        )

        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_f1": train_metrics["f1"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_loss,
            "val_f1": val_metrics["f1"],
            "val_auc": val_metrics["auc"],
        }
        history.append(epoch_row)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} train_f1={train_metrics['f1']:.4f} "
            f"val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['auc']:.4f}"
        )

        improved = val_metrics["f1"] > best_f1
        if improved:
            best_f1 = val_metrics["f1"]
            wait = 0
            save_checkpoint(Path(args.save_dir) / "best.pt", model, epoch, epoch_row)
        else:
            wait += 1

        save_training_state(
            path=Path(args.save_dir) / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            metrics=epoch_row,
            best_f1=best_f1,
            wait=wait,
            history=history,
        )

        if not improved:
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}, best val_f1={best_f1:.4f}")
                break

    history_path = Path(args.save_dir) / "train_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training complete. Best val_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()
