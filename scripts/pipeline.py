import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, env=None):
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command pipeline: train -> eval(scan) -> visualize")
    parser.add_argument("--v2-root", type=str, default="dataset/casia_v2")
    parser.add_argument("--v1-root", type=str, default="dataset/casia_v1")
    parser.add_argument("--save-dir", type=str, default="checkpoints/formal_gpu_large")
    parser.add_argument("--eval-save-dir", type=str, default="outputs/formal_gpu_large_eval")
    parser.add_argument("--vis-save-dir", type=str, default="outputs/formal_gpu_large_vis")

    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--image-size", type=int, default=256)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--auc-max-samples", type=int, default=1_000_000)

    parser.add_argument("--scan-start", type=float, default=0.05)
    parser.add_argument("--scan-end", type=float, default=0.95)
    parser.add_argument("--scan-step", type=float, default=0.01)

    parser.add_argument("--vis-num-samples", type=int, default=40)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(__file__).resolve().parent.parent
    train_py = root / "scripts" / "train.py"
    eval_py = root / "scripts" / "eval.py"
    vis_py = root / "scripts" / "visualize.py"

    ensure_dirs = [Path(args.save_dir), Path(args.eval_save_dir), Path(args.vis_save_dir)]
    for p in ensure_dirs:
        p.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)

    py = sys.executable

    best_ckpt = str(Path(args.save_dir) / "best.pt")
    if args.skip_train:
        if args.checkpoint:
            best_ckpt = args.checkpoint
        if not Path(best_ckpt).exists():
            raise FileNotFoundError(
                f"--skip-train is set but checkpoint not found: {best_ckpt}. "
                "Provide --checkpoint or make sure save-dir contains best.pt"
            )
        print(f"[SKIP] training, using checkpoint: {best_ckpt}")
    else:
        train_cmd = [
            py,
            str(train_py),
            "--v2-root",
            args.v2_root,
            "--save-dir",
            args.save_dir,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--patience",
            str(args.patience),
            "--auc-max-samples",
            str(args.auc_max_samples),
            "--image-size",
            str(args.image_size),
            "--clip-model-name",
            args.clip_model_name,
        ]
        if args.amp:
            train_cmd.append("--amp")
        if args.resume:
            train_cmd.extend(["--resume", args.resume])

        run_cmd(train_cmd, env=env)

        best_ckpt = str(Path(args.save_dir) / "best.pt")
    eval_cmd = [
        py,
        str(eval_py),
        "--v1-root",
        args.v1_root,
        "--checkpoint",
        best_ckpt,
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--image-size",
        str(args.image_size),
        "--scan-thresholds",
        "--scan-start",
        str(args.scan_start),
        "--scan-end",
        str(args.scan_end),
        "--scan-step",
        str(args.scan_step),
        "--save-dir",
        args.eval_save_dir,
        "--clip-model-name",
        args.clip_model_name,
    ]
    run_cmd(eval_cmd, env=env)

    final_metrics_path = Path(args.eval_save_dir) / "final_metrics_v1.json"
    eval_metrics_path = Path(args.eval_save_dir) / "eval_metrics_v1.json"
    if final_metrics_path.exists():
        metrics = json.loads(final_metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = json.loads(eval_metrics_path.read_text(encoding="utf-8"))

    final_threshold = float(metrics.get("final_threshold", metrics.get("threshold", 0.5)))

    vis_cmd = [
        py,
        str(vis_py),
        "--data-root",
        args.v1_root,
        "--checkpoint",
        best_ckpt,
        "--image-size",
        str(args.image_size),
        "--num-samples",
        str(args.vis_num_samples),
        "--threshold",
        str(final_threshold),
        "--save-dir",
        args.vis_save_dir,
        "--clip-model-name",
        args.clip_model_name,
    ]
    run_cmd(vis_cmd, env=env)

    summary = {
        "checkpoint": best_ckpt,
        "eval_metrics": str(eval_metrics_path),
        "final_metrics": str(final_metrics_path if final_metrics_path.exists() else eval_metrics_path),
        "visualizations": args.vis_save_dir,
        "final_threshold": final_threshold,
        "final_mean_f1": metrics.get("final_mean_f1", metrics.get("mean_f1")),
        "pixel_auc": metrics.get("pixel_auc"),
    }

    summary_path = Path(args.eval_save_dir) / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Pipeline complete")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
