from torch.utils.data import DataLoader

from .paired import PairedRestoreDataset


# 用法：创建新的单任务恢复数据集；split 支持 train 和 val，图片仍然放在 data/split/input|target。
def create_restore_dataset(
    root="data",
    split="train",
    image_size=128,
    augment=None,
    repeat_gray_to_rgb=False,
    normalize_input=False,
    strict_size=True,
    input_subdir=None,
    input_rate=None,
):
    if augment is None:
        augment = split == "train"

    return PairedRestoreDataset(
        root=root,
        split=split,
        image_size=image_size,
        augment=augment,
        repeat_gray_to_rgb=repeat_gray_to_rgb,
        normalize_input=normalize_input,
        strict_size=strict_size,
        input_subdir=input_subdir,
        input_rate=input_rate,
    )


# 用法：把恢复数据集包装为 DataLoader；训练默认 shuffle，验证默认不 shuffle。
def create_loader(
    dataset,
    batch_size,
    shuffle=None,
    num_workers=0,
    pin_memory=True,
):
    if shuffle is None:
        shuffle = getattr(dataset, "split", "train") == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
