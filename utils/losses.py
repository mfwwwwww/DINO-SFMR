import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim


class RestorationLoss(nn.Module):
    # 用法：组合灰度图像恢复损失，包含 Charbonnier、MS-SSIM、Sobel 边缘、FFT 幅度和 Haar 高频损失。
    def __init__(
        self,
        charbonnier_weight=1.0,
        ms_ssim_weight=0.03,
        edge_weight=0.005,
        fft_weight=0.0,
        wavelet_hf_weight=0.0,
        eps=1e-3,
    ):
        super().__init__()
        self.charbonnier_weight = charbonnier_weight
        self.ms_ssim_weight = ms_ssim_weight
        self.edge_weight = edge_weight
        self.fft_weight = fft_weight
        self.wavelet_hf_weight = wavelet_hf_weight
        self.eps = eps

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [0.0, 0.0, 0.0],
             [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    # 用法：计算 Charbonnier loss，比 L1 更平滑，适合图像恢复像素监督。
    def charbonnier_loss(self, pred, gt):
        diff = pred - gt
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()

    # 用法：计算 MS-SSIM loss；pred 会先 clamp 到 [0,1]，避免结构相似度计算越界。
    def ms_ssim_loss(self, pred, gt):
        pred = pred.clamp(0, 1)
        gt = gt.clamp(0, 1)
        return 1.0 - ms_ssim(pred, gt, data_range=1.0, size_average=True, win_size=7)

    # 用法：用 Sobel 算子提取每个通道的水平或垂直边缘。
    def _sobel(self, image, kernel):
        channels = image.shape[1]
        weight = kernel.to(dtype=image.dtype, device=image.device).repeat(channels, 1, 1, 1)
        return F.conv2d(image, weight, padding=1, groups=channels)

    # 用法：计算 Sobel x/y 边缘差异，鼓励恢复图保留灰度边缘细节。
    def edge_loss(self, pred, gt):
        pred_x = self._sobel(pred, self.sobel_x)
        gt_x = self._sobel(gt, self.sobel_x)
        pred_y = self._sobel(pred, self.sobel_y)
        gt_y = self._sobel(gt, self.sobel_y)
        return F.l1_loss(pred_x, gt_x) + F.l1_loss(pred_y, gt_y)

    # 用法：计算 FFT 幅度谱差异，约束恢复图的频域结构和细节分布。
    def fft_loss(self, pred, gt):
        pred_fft = torch.log1p(torch.abs(torch.fft.fft2(pred, dim=(-2, -1))))
        gt_fft = torch.log1p(torch.abs(torch.fft.fft2(gt, dim=(-2, -1))))
        return F.l1_loss(pred_fft, gt_fft)

    # 用法：固定 Haar 二维小波分解，返回 LL/LH/HL/HH 四个子带。
    def haar_dwt2d(self, x):
        h, w = x.shape[-2:]

        if h % 2 == 1:
            x = x[:, :, :-1, :]
        if w % 2 == 1:
            x = x[:, :, :, :-1]

        a = x[:, :, 0::2, 0::2]
        b = x[:, :, 0::2, 1::2]
        c = x[:, :, 1::2, 0::2]
        d = x[:, :, 1::2, 1::2]

        ll = (a + b + c + d) * 0.5
        lh = (a - b + c - d) * 0.5
        hl = (a + b - c - d) * 0.5
        hh = (a - b - c + d) * 0.5

        return ll, lh, hl, hh

    # 用法：监督 pred 和 gt 的 Haar 高频子带一致，增强恢复图的局部纹理和边缘细节。
    def wavelet_hf_loss(self, pred, gt):
        _, pred_lh, pred_hl, pred_hh = self.haar_dwt2d(pred)
        _, gt_lh, gt_hl, gt_hh = self.haar_dwt2d(gt)

        return (
            F.l1_loss(pred_lh, gt_lh)
            + F.l1_loss(pred_hl, gt_hl)
            + F.l1_loss(pred_hh, gt_hh)
        )

    # 用法：返回总损失和各子损失字典，便于训练脚本分别记录日志。
    def forward(self, pred, gt):
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction and target shapes must match, got {pred.shape} and {gt.shape}")

        charbonnier = self.charbonnier_loss(pred, gt)
        ms_ssim_value = self.ms_ssim_loss(pred, gt)
        edge = self.edge_loss(pred, gt)
        fft = self.fft_loss(pred, gt)
        wavelet_hf = self.wavelet_hf_loss(pred, gt)

        total = (
            self.charbonnier_weight * charbonnier
            + self.ms_ssim_weight * ms_ssim_value
            + self.edge_weight * edge
            + self.fft_weight * fft
            + self.wavelet_hf_weight * wavelet_hf
        )
        loss_items = {
            "loss_charbonnier": charbonnier,
            "loss_ms_ssim": ms_ssim_value,
            "loss_edge": edge,
            "loss_fft": fft,
            "loss_wavelet_hf": wavelet_hf,
        }
        return total, loss_items
