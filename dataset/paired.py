from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from .augment import augment_pair


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NPY_EXTENSIONS = {".npy"}
INPUT_EXTENSIONS = IMAGE_EXTENSIONS | NPY_EXTENSIONS
IMAGE_EXTENSION_ORDER = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class PairedRestoreDataset(Dataset):
    # 用法：初始化单任务图像恢复数据集；默认读取 data/train 或 data/val 下的 input/target 同名图片。
    def __init__(
        self,
        root="data",
        split="train",
        image_size=128,
        augment=False,
        repeat_gray_to_rgb=False,
        normalize_input=False,
        strict_size=True,
        input_subdir=None,
        input_rate=None,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.repeat_gray_to_rgb = repeat_gray_to_rgb
        self.normalize_input = normalize_input
        self.strict_size = strict_size
        self.input_subdir = self._resolve_input_subdir(input_subdir, input_rate)
        self.input_dir = self.root / split / self.input_subdir
        self.target_dir = self.root / split / "target"
        self.pairs = self._collect_pairs()

    # 用法：根据采样率选择 input 子目录；例如 input_rate=3 对应 input_3%。
    @staticmethod
    def _resolve_input_subdir(input_subdir=None, input_rate=None):
        if input_subdir:
            return str(input_subdir)
        if input_rate is None or str(input_rate).strip() == "":
            return "input"

        rate = str(input_rate).strip()
        if rate.startswith("input"):
            return rate
        if rate.endswith("%"):
            rate = rate[:-1]

        try:
            rate_value = float(rate)
            if rate_value.is_integer():
                rate = str(int(rate_value))
            else:
                rate = str(rate_value).rstrip("0").rstrip(".")
        except ValueError:
            pass

        return f"input_{rate}%"

    # 用法：扫描 input/target 目录并按 stem 建立配对，input 支持图片或 npy，target 保持图片。
    def _collect_pairs(self):
        if not self.input_dir.is_dir():
            available = []
            split_dir = self.root / self.split
            if split_dir.is_dir():
                available = sorted(
                    path.name for path in split_dir.iterdir()
                    if path.is_dir() and path.name.startswith("input")
                )
            hint = f" Available input directories: {', '.join(available)}" if available else ""
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}.{hint}")
        if not self.target_dir.is_dir():
            raise FileNotFoundError(f"Target directory not found: {self.target_dir}")

        input_paths = [
            path for path in sorted(self.input_dir.iterdir())
            if path.is_file() and path.suffix.lower() in INPUT_EXTENSIONS
        ]
        if not input_paths:
            raise FileNotFoundError(f"No input files found in: {self.input_dir}")

        pairs = []
        missing_targets = []
        for input_path in input_paths:
            target_path = self.target_dir / input_path.name
            if target_path.is_file() and target_path.suffix.lower() in IMAGE_EXTENSIONS:
                pairs.append((input_path, target_path))
                continue

            matched_target = None
            for suffix in IMAGE_EXTENSION_ORDER:
                candidate = self.target_dir / f"{input_path.stem}{suffix}"
                if candidate.is_file():
                    matched_target = candidate
                    break

            if matched_target is not None:
                pairs.append((input_path, matched_target))
            else:
                missing_targets.append(input_path.name)

        if missing_targets:
            preview = ", ".join(missing_targets[:10])
            raise FileNotFoundError(
                f"{len(missing_targets)} input files have no matching image target in {self.target_dir}: {preview}"
            )

        return pairs

    # 用法：读取单通道图片并检查尺寸；默认要求所有图片都是 128x128。
    def _load_gray_image(self, path: Path) -> Image.Image:
        image = Image.open(path).convert("L")
        if self.strict_size and image.size != (self.image_size, self.image_size):
            raise ValueError(
                f"{path} has size {image.size}, expected {(self.image_size, self.image_size)}"
            )
        return image

    # 用法：把 PIL 灰度图转为 Tensor；默认保持单通道，需要兼容三通道模型时才复制成 3 通道。
    def _to_model_tensor(self, image: Image.Image) -> torch.Tensor:
        tensor = to_tensor(image)
        if self.repeat_gray_to_rgb:
            tensor = tensor.repeat(3, 1, 1)
        return tensor

    # 用法：读取 npy 输入为 float32 Tensor；不做归一化、裁剪或 255 缩放。
    def _load_npy_tensor(self, path: Path) -> torch.Tensor:
        arr = np.load(path).astype(np.float32)

        if arr.ndim == 2:
            tensor = torch.from_numpy(arr).unsqueeze(0)
        elif arr.ndim == 3:
            if arr.shape[0] in (1, 3):
                tensor = torch.from_numpy(arr)
            elif arr.shape[-1] in (1, 3):
                tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            else:
                raise ValueError(
                    f"{path} has unsupported 3D npy shape {arr.shape}; expected CxHxW or HxWxC with 1 or 3 channels"
                )
        else:
            raise ValueError(f"{path} has unsupported npy shape {arr.shape}; expected HxW, HxWxC, or CxHxW")

        if self.strict_size and tuple(tensor.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"{path} has size {tuple(tensor.shape[-2:])}, expected {(self.image_size, self.image_size)}"
            )

        if self.repeat_gray_to_rgb and tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)

        return tensor.float()

    # 用法：按 input 后缀选择 npy 或灰度图片读取逻辑。
    def _load_input_tensor(self, path: Path) -> torch.Tensor:
        if path.suffix.lower() == ".npy":
            return self._load_npy_tensor(path)
        return self._to_model_tensor(self._load_gray_image(path))

    # 用法：返回当前 split 中可用的 input/target 图像对数量。
    def __len__(self):
        return len(self.pairs)

    # 用法：按索引读取一对恢复样本，返回(input_tensor, target_tensor, image_name)。
    def __getitem__(self, index):
        input_path, target_path = self.pairs[index]

        input_image = self._load_input_tensor(input_path)
        target_image = self._to_model_tensor(self._load_gray_image(target_path))

        if self.augment:
            input_image, target_image = augment_pair(input_image, target_image)

        if self.normalize_input:
            input_image = input_image.mul(2.0).sub(1.0)

        return input_image, target_image, target_path.name
