import random

import torch


# 用法：对单张 Tensor 图像执行指定空间增强；image 形状为 (C,H,W)，mode 取 0 到 7。
def apply_augment(image: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return image
    if mode == 1:
        return image.flip(1)
    if mode == 2:
        return image.flip(2)
    if mode == 3:
        return torch.rot90(image, k=1, dims=(1, 2))
    if mode == 4:
        return torch.rot90(image, k=2, dims=(1, 2))
    if mode == 5:
        return torch.rot90(image, k=3, dims=(1, 2))
    if mode == 6:
        return torch.rot90(image.flip(1), k=1, dims=(1, 2))
    if mode == 7:
        return torch.rot90(image.flip(2), k=1, dims=(1, 2))
    raise ValueError(f"Unknown augment mode: {mode}")


# 用法：对 input/target 图像对使用同一个随机增强，保证监督配对仍然对齐。
def augment_pair(input_image: torch.Tensor, target_image: torch.Tensor):
    mode = random.randint(0, 7)
    return apply_augment(input_image, mode), apply_augment(target_image, mode)
