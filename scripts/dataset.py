import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(2)


ID_PATTERN = re.compile(r"_(\d+)(?:_gt)?$")
VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class SampleItem:
    rgb_path: Path
    gt_path: Optional[Path]


class CasiaForgeryDataset(Dataset):
    """CASIA dataset that yields (RGB, DCT, mask) tensors."""

    def __init__(
        self,
        root_dir: str,
        image_size: int = 256,
        include_au: bool = True,
        include_tp: bool = True,
        use_lists: bool = True,
        selected_indices: Optional[Sequence[int]] = None,
        strict_pairing: bool = False,
    ) -> None:
        self.root = Path(root_dir)
        self.image_size = image_size
        self.include_au = include_au
        self.include_tp = include_tp
        self.use_lists = use_lists
        self.strict_pairing = strict_pairing

        self.au_dir = self.root / "Au"
        self.tp_dir = self.root / "Tp"
        self.gt_dir = self.root / "Gt"

        self.gt_by_stem, self.gt_by_id = self._build_gt_indices()
        all_samples = self._collect_samples()

        if selected_indices is None:
            self.samples = all_samples
        else:
            self.samples = [all_samples[i] for i in selected_indices]

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {root_dir}")

    def _build_gt_indices(self) -> Tuple[dict, dict]:
        gt_by_stem = {}
        gt_by_id = {}
        if not self.gt_dir.exists():
            return gt_by_stem, gt_by_id

        for gt_path in self.gt_dir.iterdir():
            if not gt_path.is_file() or gt_path.suffix.lower() not in VALID_SUFFIXES:
                continue
            stem = gt_path.stem
            gt_by_stem[stem] = gt_path
            match = ID_PATTERN.search(stem)
            if match:
                gt_by_id[match.group(1)] = gt_path
        return gt_by_stem, gt_by_id

    def _read_name_list(self, list_path: Path) -> List[str]:
        if not list_path.exists():
            return []
        with list_path.open("r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _scan_dir_names(self, target_dir: Path) -> List[str]:
        if not target_dir.exists():
            return []
        names = []
        for p in target_dir.iterdir():
            if p.is_file() and p.suffix.lower() in VALID_SUFFIXES:
                names.append(p.name)
        names.sort()
        return names

    def _resolve_gt_for_tp(self, tp_name: str) -> Optional[Path]:
        tp_stem = Path(tp_name).stem

        direct = self.gt_by_stem.get(f"{tp_stem}_gt")
        if direct is not None:
            return direct

        match = ID_PATTERN.search(tp_stem)
        if match:
            by_id = self.gt_by_id.get(match.group(1))
            if by_id is not None:
                return by_id

        return None

    def _collect_samples(self) -> List[SampleItem]:
        samples: List[SampleItem] = []

        if self.include_au:
            if self.use_lists:
                au_names = self._read_name_list(self.root / "au_list.txt")
                if not au_names:
                    au_names = self._scan_dir_names(self.au_dir)
            else:
                au_names = self._scan_dir_names(self.au_dir)

            for name in au_names:
                rgb_path = self.au_dir / name
                if rgb_path.exists():
                    samples.append(SampleItem(rgb_path=rgb_path, gt_path=None))

        if self.include_tp:
            if self.use_lists:
                tp_names = self._read_name_list(self.root / "tp_list.txt")
                if not tp_names:
                    tp_names = self._scan_dir_names(self.tp_dir)
            else:
                tp_names = self._scan_dir_names(self.tp_dir)

            for name in tp_names:
                rgb_path = self.tp_dir / name
                if not rgb_path.exists():
                    continue

                gt_path = self._resolve_gt_for_tp(name)
                if gt_path is None:
                    if self.strict_pairing:
                        raise RuntimeError(f"Missing GT for tampered image: {name}")
                    continue

                samples.append(SampleItem(rgb_path=rgb_path, gt_path=gt_path))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, img_path: Path) -> np.ndarray:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        return rgb

    def _compute_dct_map(self, rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        dct = cv2.dct(gray)
        dct = np.log(np.abs(dct) + 1e-8)
        dmin = float(dct.min())
        dmax = float(dct.max())
        if dmax > dmin:
            dct = (dct - dmin) / (dmax - dmin)
        else:
            dct = np.zeros_like(dct, dtype=np.float32)
        return dct.astype(np.float32)

    def _load_mask(self, gt_path: Optional[Path]) -> np.ndarray:
        if gt_path is None:
            return np.zeros((self.image_size, self.image_size), dtype=np.float32)

        mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {gt_path}")
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        return mask

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[index]

        rgb = self._load_rgb(item.rgb_path)
        dct = self._compute_dct_map(rgb)
        mask = self._load_mask(item.gt_path)

        rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        dct_tensor = torch.from_numpy(dct[None, ...]).float()
        mask_tensor = torch.from_numpy(mask[None, ...]).float()

        return rgb_tensor, dct_tensor, mask_tensor


def create_train_val_loaders(
    v2_root: str,
    image_size: int = 256,
    batch_size: int = 4,
    num_workers: int = 2,
    val_ratio: float = 0.2,
    seed: int = 42,
    strict_pairing: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    base_dataset = CasiaForgeryDataset(
        root_dir=v2_root,
        image_size=image_size,
        include_au=True,
        include_tp=True,
        use_lists=True,
        selected_indices=None,
        strict_pairing=strict_pairing,
    )

    total = len(base_dataset)
    indices = np.arange(total)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_count = max(1, int(total * val_ratio))
    train_count = total - val_count
    if train_count <= 0:
        raise RuntimeError("Not enough samples for train/val split")

    train_indices = indices[:train_count]
    val_indices = indices[train_count:]

    train_dataset = CasiaForgeryDataset(
        root_dir=v2_root,
        image_size=image_size,
        include_au=True,
        include_tp=True,
        use_lists=True,
        selected_indices=train_indices.tolist(),
        strict_pairing=strict_pairing,
    )
    val_dataset = CasiaForgeryDataset(
        root_dir=v2_root,
        image_size=image_size,
        include_au=True,
        include_tp=True,
        use_lists=True,
        selected_indices=val_indices.tolist(),
        strict_pairing=strict_pairing,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def create_cross_dataset_loader(
    root_dir: str,
    image_size: int = 256,
    batch_size: int = 4,
    num_workers: int = 2,
    strict_pairing: bool = False,
) -> DataLoader:
    dataset = CasiaForgeryDataset(
        root_dir=root_dir,
        image_size=image_size,
        include_au=True,
        include_tp=True,
        use_lists=True,
        selected_indices=None,
        strict_pairing=strict_pairing,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def count_trainable_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
