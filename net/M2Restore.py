import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange

from mamba_ssm import Mamba

from torch.cuda.amp import autocast

try:
    from .wave_learn import AdaptiveWaveletBlock
except ImportError:
    from wave_learn import AdaptiveWaveletBlock

try:
    from .dino_prior import DINOv2PriorExtractor
except ImportError:
    from dino_prior import DINOv2PriorExtractor

##########################################################################
## MB Block
class MB(nn.Module):
    # 用法：初始化一个不依赖外部 prompt 的 Mamba 残差块，dim 为通道数，LayerNorm_type 控制归一化类型。
    def __init__(self, dim, ffn_expansion_factor, bias, LayerNorm_type):
        super(MB, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.ssm = MambaLayer(dim)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    # 用法：输入图像特征 (B,C,H,W)，经过 Mamba 和前馈网络后返回同形状特征。
    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = residual + self.ssm(x)

        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)
        return x

##########################################################################
## Mamba
class MambaLayer(nn.Module):
    # 用法：构建结合自门控、Mamba 序列建模和卷积分支的特征提取层。
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.conv_path = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.GELU()
        )

        self.gate_net = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, 1, 1),
            nn.Sigmoid()
        )

    # 用法：输入图像特征 x(B,C,H,W)，输出与 x 同形状的 Mamba/卷积分支融合特征。
    @autocast(enabled=False)
    def forward(self, x):
        if x.dtype == torch.float16:
            x = x.type(torch.float32)
        B, C, H, W = x.shape

        reversed_x1 = x.clone()

        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        gate = self.gate_net(x)  # (B, 1, H, W)

        x1_flat = reversed_x1.reshape(B, C, n_tokens).transpose(-1, -2)
        x1_norm = self.norm(x1_flat)
        x1_mamba = self.mamba(x1_norm)
        x1_mamba = self.norm2(x1_mamba)
        out1 = x1_mamba.transpose(-1, -2).reshape(B, C, *img_dims)

        out2 = self.conv_path(reversed_x1)
        out = gate * out1 + (1-gate) * out2

        return out

##########################################################################
## Layer Norm
# 用法：把四维图像特征从 (B,C,H,W) 展平成 (B,H*W,C)，便于按通道做 LayerNorm。
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

# 用法：把展平后的特征 (B,H*W,C) 还原成 (B,C,H,W)，需要传入原始高 h 和宽 w。
def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    # 用法：初始化无偏置 LayerNorm，只学习缩放参数 weight。
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    # 用法：对最后一维做方差归一化，输入通常为 (B,H*W,C)。
    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    # 用法：初始化带偏置 LayerNorm，同时学习 weight 和 bias。
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    # 用法：对最后一维做均值方差归一化，输入通常为 (B,H*W,C)。
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    # 用法：封装图像特征专用 LayerNorm，dim 为通道数，LayerNorm_type 选择有无 bias。
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    # 用法：输入 (B,C,H,W)，内部展平后归一化，再还原成原始图像特征形状。
    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    # 用法：初始化门控深度卷积前馈网络，常用于 TransformerBlock 的 FFN 部分。
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    # 用法：输入 (B,C,H,W) 特征，经过 1x1 升维、深度卷积门控和 1x1 降维后输出同通道特征。
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    # 用法：初始化多头通道自注意力模块，dim 为通道数，num_heads 为注意力头数。
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        
    # 用法：输入 (B,C,H,W) 特征，在通道维计算自注意力并返回同形状特征。
    def forward(self, x):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

##########################################################################
## Resizing modules
class Downsample(nn.Module):
    # 用法：初始化下采样模块，将空间尺寸减半并把通道数提升到约 2 倍。
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    # 用法：输入 (B,C,H,W)，输出 (B,2C,H/2,W/2) 的特征。
    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    # 用法：初始化上采样模块，将空间尺寸放大 2 倍并降低通道数。
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    # 用法：输入 (B,C,H,W)，输出空间尺寸为 2 倍的特征。
    def forward(self, x):
        return self.body(x)

##########################################################################
## Transformer Block
class TransformerBlock(nn.Module):
    # 用法：初始化一个由 LayerNorm、MDTA 注意力和 GDFN 前馈网络组成的残差块。
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    # 用法：输入 (B,C,H,W) 特征，依次执行注意力残差和前馈残差后输出。
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x

##########################################################################
## Channel-Wise Cross Attention (CA)
class Chanel_Cross_Attention(nn.Module):
    # 用法：初始化通道交叉注意力，x 产生 query，y 产生 key/value。
    def __init__(self, dim, num_head, bias):
        super(Chanel_Cross_Attention, self).__init__()
        self.num_head = num_head
        self.temperature = nn.Parameter(torch.ones(num_head, 1, 1), requires_grad=True)

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)


        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    # 用法：输入两个同形状特征 x 和 y，用 y 引导 x 的通道注意力融合并返回同形状输出。
    def forward(self, x, y):
        # x -> q, y -> kv
        assert x.shape == y.shape, 'The shape of feature maps from image and features are not equal!'

        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_head)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = q @ k.transpose(-2, -1) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_head, h=h, w=w)

        out = self.project_out(out)
        return out

##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    # 用法：初始化重叠 patch embedding，用 3x3 卷积把输入图像映射到 embed_dim 通道。
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    # 用法：输入图像张量 (B,in_c,H,W)，输出浅层特征 (B,embed_dim,H,W)。
    def forward(self, x):
        x = self.proj(x)
        return x

##########################################################################
## H-L Unit
class SpatialGate(nn.Module):
    # 用法：初始化空间门控模块，通过最大池化/均值池化后的 7x7 卷积生成空间权重。
    def __init__(self):
        super(SpatialGate, self).__init__()

        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    # 用法：输入 (B,C,H,W) 特征，输出 (B,1,H,W) 的空间注意力权重。
    def forward(self, x):
        max = torch.max(x,1,keepdim=True)[0]
        mean = torch.mean(x,1,keepdim=True)
        scale = torch.cat((max, mean), dim=1)
        scale =self.spatial(scale)
        scale = F.sigmoid(scale)
        return scale

##########################################################################
## L-H Unit
class ChannelGate(nn.Module):
    # 用法：初始化通道门控模块，通过全局池化和小型 MLP 生成通道权重。
    def __init__(self, dim):
        super(ChannelGate, self).__init__()
        self.avg = nn.AdaptiveAvgPool2d((1,1))
        self.max = nn.AdaptiveMaxPool2d((1,1))

        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim//16, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(dim//16, dim, 1, bias=False)
        )

    # 用法：输入 (B,C,H,W) 特征，输出 (B,C,1,1) 的通道注意力权重。
    def forward(self, x):
        avg = self.mlp(self.avg(x))
        max = self.mlp(self.max(x))

        scale = avg + max
        scale = F.sigmoid(scale)
        return scale

##########################################################################
## Frequency Modulation Module (FMoM)
class FreRefine(nn.Module):
    # 用法：初始化频率细化模块，用空间门控和通道门控融合低频与高频特征。
    def __init__(self, dim):
        super(FreRefine, self).__init__()

        self.SpatialGate = SpatialGate()
        self.ChannelGate = ChannelGate(dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    # 用法：输入同通道的低频 low 和高频 high 特征，互相加权后输出细化特征。
    def forward(self, low, high):
        spatial_weight = self.SpatialGate(high)
        channel_weight = self.ChannelGate(low)
        high = high * channel_weight
        low = low * spatial_weight

        out = low + high
        out = self.proj(out)
        return out
    
##########################################################################
## Adaptive Frequency Learning Block (AFLB)
class FreModule(nn.Module):
    # 用法：初始化自适应频率学习模块，将输入图像频率信息注入解码特征 y。
    def __init__(self, dim, num_heads, bias, in_dim=1, prior_mode="none"):
        super(FreModule, self).__init__()
        self.prior_mode = prior_mode

        self.conv = nn.Conv2d(in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv1 = nn.Conv2d(in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False)

        self.score_gen = nn.Conv2d(2, 2, 7, padding=3)

        self.para1 = nn.Parameter(torch.zeros(dim, 1, 1))
        self.para2 = nn.Parameter(torch.ones(dim, 1, 1))

        self.channel_cross_l = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_h = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_agg = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)

        self.frequency_refine = FreRefine(dim)

        self.rate_conv = nn.Sequential(
            nn.Conv2d(dim, dim//8, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim//8, 2, 1, bias=False),
        )

        self.dino_global_proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
        )

        self.dino_boundary_proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
        )

        self.dino_boundary_gate = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
            nn.Sigmoid(),
        )

        self.dino_detail_proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
        )

        self.dino_detail_gate = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
            nn.Sigmoid(),
        )

        self.dino_global_scale = nn.Parameter(torch.zeros(1))
        self.dino_boundary_scale = nn.Parameter(torch.zeros(1))
        self.dino_detail_scale = nn.Parameter(torch.zeros(1))

    # 用法：输入原图 x 和当前层特征 y，显式提取 FFT 高/低频并分别调制后融合；DINO 先验作为可选高频增强。
    def forward(self, x, y, dino_prior=None):
        _, _, H, W = y.size()
        x = F.interpolate(x, (H,W), mode='bilinear')

        high_feature, low_feature = self.fft(x)
        high_feature = self.channel_cross_l(high_feature, y)
        low_feature = self.channel_cross_h(low_feature, y)

        if dino_prior is not None and self.prior_mode != "none":
            dino_prior = F.interpolate(
                dino_prior,
                size=y.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            if self.prior_mode == "global":
                high_feature = high_feature + self.dino_global_scale * self.dino_global_proj(
                    torch.cat([y, dino_prior], dim=1)
                )
            elif self.prior_mode == "boundary":
                candidate = self.dino_boundary_proj(
                    torch.cat([y, dino_prior], dim=1)
                )
                gate = self.dino_boundary_gate(
                    torch.cat([y, low_feature, dino_prior], dim=1)
                )
                high_feature = high_feature + self.dino_boundary_scale * gate * candidate
            elif self.prior_mode == "detail":
                candidate = self.dino_detail_proj(
                    torch.cat([y, dino_prior], dim=1)
                )
                gate = self.dino_detail_gate(
                    torch.cat([y, low_feature, dino_prior], dim=1)
                )
                high_feature = high_feature + self.dino_detail_scale * gate * candidate
            else:
                raise ValueError(f"Unknown prior_mode: {self.prior_mode}")

        agg = self.frequency_refine(low_feature, high_feature)
        out = self.channel_cross_agg(y, agg)

        return out * self.para1 + y * self.para2

    # 用法：把 FFT 特征的低频区域移动到频谱中心，便于构造频域 mask。
    def shift(self, x):
        '''shift FFT feature map to center'''
        b, c, h, w = x.shape
        return torch.roll(x, shifts=(int(h/2), int(w/2)), dims=(2,3))

    # 用法：执行 shift 的反操作，把中心化频谱移回原始 FFT 排列。
    def unshift(self, x):
        """converse to shift operation"""
        b, c, h ,w = x.shape
        return torch.roll(x, shifts=(-int(h/2), -int(w/2)), dims=(2,3))

    # 用法：对输入图像特征做 FFT，并按当前特征尺寸构造非空中心低频窗口。
    def fft(self, x, low_ratio=0.125):
        """
        Obtain high/low-frequency features from input.

        The previous implementation used h//128 and w//128 to compute
        the low-frequency radius, which caused empty masks at 16x16,
        32x32, 64x64, and even 128x128 due to integer truncation.

        This version uses a fixed center low-frequency window whose
        radius is proportional to the current feature size.
        """
        x = self.conv1(x)
        mask = torch.zeros_like(x)

        h, w = x.shape[-2:]

        radius_h = max(1, int(round(h * low_ratio)))
        radius_w = max(1, int(round(w * low_ratio)))

        h_start = max(0, h // 2 - radius_h)
        h_end = min(h, h // 2 + radius_h)
        w_start = max(0, w // 2 - radius_w)
        w_end = min(w, w // 2 + radius_w)

        mask[:, :, h_start:h_end, w_start:w_end] = 1

        # Safety check: the low-frequency mask must not be empty.
        if mask.sum().item() == 0:
            raise RuntimeError(
                f"FreModule FFT low-frequency mask is empty: "
                f"h={h}, w={w}, low_ratio={low_ratio}, "
                f"radius_h={radius_h}, radius_w={radius_w}"
            )

        fft = torch.fft.fft2(x, norm='forward', dim=(-2, -1))
        fft = self.shift(fft)
        
        fft_high = fft * (1 - mask)

        high = self.unshift(fft_high)
        high = torch.fft.ifft2(high, norm='forward', dim=(-2, -1))
        high = torch.abs(high)

        fft_low = fft * mask

        low = self.unshift(fft_low)
        low = torch.fft.ifft2(low, norm='forward', dim=(-2, -1))
        low = torch.abs(low)

        return high, low

##########################################################################
##------------------------------ M2Restore -------------------------------

class ResidualOutputGate(nn.Module):
    """
    Gated residual output module.

    It predicts a pixel-wise restoration gate and controls how much
    residual should be added back to the input image.

        out = inp + residual_scale * gate * residual

    Args:
        inp:      [B, C, H, W]
        residual: [B, C, H, W]

    Returns:
        out:      [B, C, H, W]
    """

    def __init__(
        self,
        channels=1,
        hidden_channels=16,
        gate_bias_init=-2.0,
        residual_scale_init=1.0,
    ):
        super().__init__()

        self.gate_net = nn.Sequential(
            nn.Conv2d(
                channels * 3,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )

        self.residual_scale = nn.Parameter(
            torch.tensor(float(residual_scale_init))
        )

        # Conservative initialization.
        # The last conv is initialized to produce a small gate at the beginning.
        # sigmoid(-2.0) is about 0.119.
        last_conv = self.gate_net[-2]
        nn.init.zeros_(last_conv.weight)
        nn.init.constant_(last_conv.bias, float(gate_bias_init))

    def forward(self, inp, residual):
        gate_input = torch.cat(
            [
                inp,
                residual,
                residual.abs(),
            ],
            dim=1,
        )

        gate = self.gate_net(gate_input)
        out = inp + self.residual_scale * gate * residual

        return out


class M2Restore(nn.Module):
    # 用法：初始化 M2Restore 主网络，可通过 decoder 控制是否启用频率调制解码分支。
    def __init__(self, 
        inp_channels=1, 
        out_channels=1, 
        dim = 48,
        num_blocks = [4,6,6,8], 
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias', 
        decoder = True,
        use_adaptive_wavelet=False,
        wavelet_location="dec1",
        wavelet_type="haar",
        wavelet_alpha=0.1,
        wavelet_reg_weight=0.01,
        use_output_gate=False,
        residual_gate_hidden=16,
        residual_gate_bias_init=-2.0,
        residual_scale_init=1.0,
        use_dino_prior=False,
        use_dino_fre1=True,
        use_dino_fre2=True,
        use_dino_fre3=True,
        dino_model_name="dinov2_vits14",
        dino_input_size=224,
        dino_dim=384,
        dino_weights_path=None,
        dino_repo_or_dir=None,
    ):

        super(M2Restore, self).__init__()
        self.inp_channels = inp_channels
        self.out_channels = out_channels
        self.use_adaptive_wavelet = use_adaptive_wavelet
        self.wavelet_location = wavelet_location
        self.wavelet_reg_weight = wavelet_reg_weight
        self.use_output_gate = use_output_gate
        self.use_dino_prior = use_dino_prior
        self.use_dino_fre1 = use_dino_fre1
        self.use_dino_fre2 = use_dino_fre2
        self.use_dino_fre3 = use_dino_fre3

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)        
        self.decoder = decoder

        if self.use_dino_prior:
            self.dino_extractor = DINOv2PriorExtractor(
                model_name=dino_model_name,
                out_size=dino_input_size,
                weights_path=dino_weights_path,
                repo_or_dir=dino_repo_or_dir,
            )
            self.dino_adapt1 = nn.Conv2d(dino_dim, int(dim * 2 ** 3), kernel_size=1)
            self.dino_adapt2 = nn.Conv2d(dino_dim, int(dim * 2 ** 2), kernel_size=1)
            self.dino_adapt3 = nn.Conv2d(dino_dim, int(dim * 2 ** 1), kernel_size=1)
        else:
            self.dino_extractor = None
            self.dino_adapt1 = None
            self.dino_adapt2 = None
            self.dino_adapt3 = None

        if use_adaptive_wavelet and wavelet_location in ["shallow", "both"]:
            self.wavelet_shallow = AdaptiveWaveletBlock(
                dim=dim,
                wavelet=wavelet_type,
                alpha=wavelet_alpha,
                learnable_alpha=True,
                use_low_update=False,
            )
        else:
            self.wavelet_shallow = nn.Identity()
        
        if self.decoder:
            self.fre1 = FreModule(dim*2**3, num_heads=heads[2], bias=bias, in_dim=inp_channels, prior_mode="global")
            self.fre2 = FreModule(dim*2**2, num_heads=heads[2], bias=bias, in_dim=inp_channels, prior_mode="boundary")
            self.fre3 = FreModule(dim*2**1, num_heads=heads[2], bias=bias, in_dim=inp_channels, prior_mode="detail")

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2

        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3

        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[MB(dim=int(dim*2**3), ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)

        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim * 2 ** 2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim * 2 ** 1))

        if use_adaptive_wavelet and wavelet_location in ["dec1", "both"]:
            self.wavelet_dec1 = AdaptiveWaveletBlock(
                dim=int(dim * 2 ** 1),
                wavelet=wavelet_type,
                alpha=wavelet_alpha,
                learnable_alpha=True,
                use_low_update=False,
            )
        else:
            self.wavelet_dec1 = nn.Identity()

        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        if self.use_output_gate:
            if inp_channels != out_channels:
                raise ValueError(
                    "use_output_gate=True requires inp_channels == out_channels, "
                    f"but got inp_channels={inp_channels}, out_channels={out_channels}."
                )

            self.residual_output_gate = ResidualOutputGate(
                channels=out_channels,
                hidden_channels=residual_gate_hidden,
                gate_bias_init=residual_gate_bias_init,
                residual_scale_init=residual_scale_init,
            )
        else:
            self.residual_output_gate = None

    # 用法：输入退化图像 inp_img(B,1,H,W)，返回单任务恢复结果。
    def forward(self, inp_img,noise_emb = None):
        if self.use_dino_prior:
            with torch.no_grad():
                dino_prior = self.dino_extractor(inp_img)
        else:
            dino_prior = None

        inp_enc_level1 = self.patch_embed(inp_img)
        inp_enc_level1 = self.wavelet_shallow(inp_enc_level1)

        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        
        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)

        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)        
        latent = self.latent(inp_enc_level4)
        if self.decoder:
            if dino_prior is not None and self.use_dino_fre1:
                p1 = self.dino_adapt1(dino_prior)
            else:
                p1 = None
            latent = self.fre1(inp_img, latent, dino_prior=p1)
      
        inp_dec_level3 = self.up4_3(latent)

        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        out_dec_level3 = self.decoder_level3(inp_dec_level3) 

        if self.decoder:
            if dino_prior is not None and self.use_dino_fre2:
                p2 = self.dino_adapt2(dino_prior)
            else:
                p2 = None
            out_dec_level3 = self.fre2(inp_img, out_dec_level3, dino_prior=p2)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        if self.decoder:
            if dino_prior is not None and self.use_dino_fre3:
                p3 = self.dino_adapt3(dino_prior)
            else:
                p3 = None
            out_dec_level2 = self.fre3(inp_img, out_dec_level2, dino_prior=p3)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        inp_dec_level1 = self.wavelet_dec1(inp_dec_level1)
        
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)

        residual = self.output(out_dec_level1)

        if self.use_output_gate:
            out = self.residual_output_gate(inp_img, residual)
        else:
            out = residual + inp_img

        return out

    # 用法：汇总所有 AdaptiveWaveletBlock 的正则项；未启用小波时返回 0。
    def get_wavelet_loss(self):
        losses = []
        for module in self.modules():
            if isinstance(module, AdaptiveWaveletBlock):
                losses.append(module.get_wavelet_loss())
        if len(losses) == 0:
            return next(self.parameters()).new_tensor(0.0)
        return torch.stack(losses).mean()
