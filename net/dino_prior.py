import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2PriorExtractor(nn.Module):
    # 用法：冻结的 DINOv2 语义先验提取器，输入恢复图像，输出 patch token 特征图。
    def __init__(
        self,
        model_name="dinov2_vits14",
        out_size=224,
        weights_path=None,
        repo_or_dir=None,
    ):
        super().__init__()
        self.model_name = model_name
        self.out_size = out_size
        self.weights_path = weights_path
        self.repo_or_dir = repo_or_dir

        self.dino = self._build_dino_model()

        for parameter in self.dino.parameters():
            parameter.requires_grad = False
        self.dino.eval()

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self

    def _build_dino_model(self):
        if self.repo_or_dir:
            model = self._load_from_torch_hub(self.repo_or_dir, source="local")
            if self.weights_path:
                self._load_local_weights(model, self.weights_path)
            return model

        if self.weights_path:
            return self._load_from_timm(self.weights_path)

        return self._load_from_torch_hub("facebookresearch/dinov2", source="github")

    def _load_from_torch_hub(self, repo_or_dir, source):
        try:
            kwargs = {"source": source}
            if self.weights_path:
                kwargs["pretrained"] = False
            return torch.hub.load(repo_or_dir, self.model_name, **kwargs)
        except Exception as exc:
            location = "local DINOv2 repo" if source == "local" else "torch hub"
            raise RuntimeError(
                f"Failed to load {self.model_name} from {location}. "
                "If you want fully offline loading, provide a valid --dino-weights-path, "
                "or provide --dino-repo-or-dir pointing to a local facebookresearch/dinov2 checkout."
            ) from exc

    def _load_from_timm(self, weights_path):
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "Local DINOv2 weights were provided, but timm is not installed. "
                "Install timm or pass --dino-repo-or-dir pointing to a local DINOv2 repository."
            ) from exc

        timm_model_name = self._to_timm_model_name(self.model_name)
        try:
            model = timm.create_model(
                timm_model_name,
                pretrained=False,
                num_classes=0,
                dynamic_img_size=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create timm model {timm_model_name} for {self.model_name}."
            ) from exc

        self._load_local_weights(model, weights_path, allowed_unexpected={"mask_token"})
        return model

    def _load_local_weights(self, model, weights_path, allowed_unexpected=None):
        weight_file = Path(weights_path).expanduser()
        if not weight_file.is_file():
            raise FileNotFoundError(f"DINOv2 weights file not found: {weight_file}")

        checkpoint = torch.load(str(weight_file), map_location="cpu")
        state_dict = self._extract_state_dict(checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        allowed_unexpected = set(allowed_unexpected or [])
        unexpected = [key for key in unexpected if key not in allowed_unexpected]
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load DINOv2 weights from {weight_file}. "
                f"Missing keys: {missing[:20]}, unexpected keys: {unexpected[:20]}"
            )

    @staticmethod
    def _extract_state_dict(checkpoint):
        if isinstance(checkpoint, dict):
            for key in ("model", "state_dict", "teacher"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break

        if not isinstance(checkpoint, dict):
            raise TypeError("DINOv2 checkpoint must be a state_dict or contain a state_dict.")

        cleaned = {}
        for key, value in checkpoint.items():
            if not torch.is_tensor(value):
                continue
            for prefix in ("module.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value
        return cleaned

    @staticmethod
    def _to_timm_model_name(model_name):
        mapping = {
            "dinov2_vits14": "vit_small_patch14_dinov2",
            "dinov2_vitb14": "vit_base_patch14_dinov2",
            "dinov2_vitl14": "vit_large_patch14_dinov2",
            "dinov2_vitg14": "vit_giant_patch14_dinov2",
            "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2",
            "dinov2_vitb14_reg": "vit_base_patch14_reg4_dinov2",
            "dinov2_vitl14_reg": "vit_large_patch14_reg4_dinov2",
            "dinov2_vitg14_reg": "vit_giant_patch14_reg4_dinov2",
        }
        return mapping.get(model_name, model_name)

    def _extract_patch_tokens(self, features):
        if isinstance(features, dict):
            if "x_norm_patchtokens" not in features:
                raise KeyError("DINOv2 forward_features output does not contain x_norm_patchtokens.")
            return features["x_norm_patchtokens"]

        if not torch.is_tensor(features) or features.ndim != 3:
            raise TypeError("DINOv2 forward_features must return a dict or a [B,N,C] tensor.")

        num_tokens = features.shape[1]
        spatial_size = int(math.sqrt(num_tokens))
        if spatial_size * spatial_size == num_tokens:
            return features

        prefix_tokens = getattr(self.dino, "num_prefix_tokens", 1)
        patch_tokens = features[:, prefix_tokens:, :]
        spatial_size = int(math.sqrt(patch_tokens.shape[1]))
        if spatial_size * spatial_size != patch_tokens.shape[1]:
            raise ValueError(f"DINOv2 patch token count is not square: {patch_tokens.shape[1]}")
        return patch_tokens

    # 用法：把 1/3 通道图像转为 DINOv2 patch token 特征图，例如 vits14 输出 (B,384,16,16)。
    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected input with shape [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"Expected 1 or 3 input channels for DINOv2, got {x.shape[1]}")

        x = x.clamp(0.0, 1.0)
        x = F.interpolate(x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        with torch.no_grad():
            features = self.dino.forward_features(x)
            patch_tokens = self._extract_patch_tokens(features)

        batch, num_tokens, channels = patch_tokens.shape
        spatial_size = int(math.sqrt(num_tokens))
        if spatial_size * spatial_size != num_tokens:
            raise ValueError(f"DINOv2 patch token count is not square: {num_tokens}")

        return patch_tokens.transpose(1, 2).reshape(batch, channels, spatial_size, spatial_size)
