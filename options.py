import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if v.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


parser = argparse.ArgumentParser(description="Train single-channel paired image restoration model.")

# epochs：训练总轮数，控制完整遍历训练集的次数；大了训练更充分但更耗时且可能过拟合，小了更快但可能欠拟合。
parser.add_argument("--epochs", type=int, default=50, help="maximum number of training epochs")
# batch_size：每张 GPU 一次前向/反向使用的样本数；大了梯度更稳但显存占用更高，小了更省显存但梯度更噪。
parser.add_argument("--batch_size", type=int, default=4, help="batch size per GPU")
# lr：学习率，控制参数每次更新步长；大了收敛可能更快但容易震荡/发散，小了更稳但收敛更慢。
parser.add_argument("--lr", type=float, default=2e-4, help="learning rate")
# seed：随机种子，用于尽量复现实验；大小本身无好坏，只影响随机初始化、打乱顺序和增强随机性。
parser.add_argument("--seed", type=int, default=42, help="random seed")

# data_root：配对恢复数据集根目录，程序会从其中读取 train/val 的 input 和 target；路径没有大小含义，填错会读不到数据。
parser.add_argument("--data_root", type=str, default="data", help="root directory of paired restore dataset")
# input_rate：选择当前训练/验证使用的输入采样率目录；例如 3 或 3% 会读取 input_3%。
parser.add_argument("--input-rate", type=str, default=None, help="input sampling rate suffix; e.g. 3 or 3% selects input_3%")
# input_subdir：直接指定 input 子目录名；优先级高于 input_rate，例如 input_3%。
parser.add_argument("--input-subdir", type=str, default=None, help="explicit input subdirectory under each split; e.g. input_3%")
# image_size：输入/目标图像尺寸，影响训练裁剪或尺寸检查；大了保留更多上下文但显存和计算增加，小了更快但细节/上下文更少。
parser.add_argument("--image_size", type=int, default=128, help="expected restore image size")
# augment：是否启用配对翻转/旋转增强；开启等价于数据变化更多、泛化更好但训练随机性更强，关闭更稳定但更易过拟合。
parser.add_argument("--augment", action="store_true", help="enable paired flip/rotation augmentation for training")
# num_workers：DataLoader 读取数据的子进程数；大了数据加载更快但占用更多 CPU/内存，小了资源省但可能拖慢 GPU。
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
# num_gpus：参与训练的 GPU 数量；大了可提升吞吐但需要更多设备和分布式开销，小了更简单但训练更慢。
parser.add_argument("--num_gpus", type=int, default=1, help="number of GPUs to use for training")
# ckpt_dir：checkpoint 保存目录，用于存放模型权重；路径没有大小含义，磁盘空间不足会保存失败。
parser.add_argument("--ckpt_dir", type=str, default="checkpoints", help="directory where checkpoints are saved")
# checkpoint_interval：每多少个 epoch 额外保存一份完整 checkpoint；大了文件更少但间隔更粗，小了保存更频繁但占用更多磁盘。
parser.add_argument("--checkpoint_interval", type=int, default=10, help="save one full checkpoint every N epochs; <=0 disables it")
# save_all_after_epoch：完成第 N 个 epoch 之后，每个 epoch 额外保存一份完整 checkpoint；<=0 表示关闭。
parser.add_argument("--save-all-after-epoch", type=int, default=40, help="save every epoch checkpoint after this epoch; <=0 disables it")
# auto_eval_after_train：训练结束后是否自动用按 checkpoint_interval 保存的 checkpoint 跑验证集，保存恢复图和逐图 PSNR/SSIM。
parser.add_argument("--auto-eval-after-train", action=argparse.BooleanOptionalAction, default=True, help="run full validation export for saved interval checkpoints after training")
# auto_measure_baseline_after_train：训练结束后是否自动计算 input 和 target 的基线 PSNR/SSIM。
parser.add_argument("--auto-measure-baseline-after-train", action=argparse.BooleanOptionalAction, default=True, help="measure input-target baseline after training")
# eval_result_dir：自动验证结果目录；不填时默认保存到 ckpt_dir/result。
parser.add_argument("--eval-result-dir", type=str, default=None, help="directory for automatic post-training validation outputs")
# wblogger：WandB 项目名，非空时启用 WandB+CSV，空值时用 TensorBoard+CSV；字符串没有大小含义，只影响日志后端。
parser.add_argument("--wblogger", type=str, default=None, help="WandB project name; omit to use TensorBoard")

# charbonnier_weight：平滑 L1 类像素恢复损失权重；当前 PSNR baseline 中作为主保真项。
parser.add_argument("--charbonnier-weight", type=float, default=1.0, help="weight for Charbonnier restoration loss")
# ms_ssim_weight：结构相似度损失权重；当前 baseline 中保留少量结构约束。
parser.add_argument("--ms-ssim-weight", type=float, default=0.03, help="weight for MS-SSIM restoration loss")
# edge_weight：Sobel 边缘损失权重；当前 baseline 中只保留很轻的边缘约束。
parser.add_argument("--edge-weight", type=float, default=0.005, help="weight for Sobel edge restoration loss")
# fft_weight：FFT 幅度谱损失权重；主方法中作为轻量频域辅助监督。
parser.add_argument("--fft-weight", type=float, default=0.001, help="weight for FFT magnitude restoration loss")
# wavelet_hf_weight：pred 和 gt 的 Haar 高频监督损失权重；大了更强调细节/边缘，小了高频监督更弱。0.02
parser.add_argument("--wavelet-hf-weight", type=float, default=0.01, help="weight for Haar wavelet high-frequency restoration loss")
# use_adaptive_wavelet：是否启用 AdaptiveWaveletBlock；开启会引入小波增强和正则约束但增加计算，关闭则不使用小波模块。
parser.add_argument("--use-adaptive-wavelet", action=argparse.BooleanOptionalAction, default=True, help="enable AdaptiveWaveletBlock in M2Restore")
# wavelet_location：AdaptiveWaveletBlock 插入位置，none 不插入、shallow 插浅层、dec1 插解码末端、both 两处都插；位置越多影响越强但计算越多。
parser.add_argument("--wavelet-location", type=str, default="dec1", choices=["none", "shallow", "dec1", "both"], help="where to insert AdaptiveWaveletBlock")
# wavelet_type：小波基类型，决定频率分解方式；不是大小参数，短滤波器更局部/更快，长滤波器更平滑但计算略多。
parser.add_argument("--wavelet-type", type=str, default="haar", help="wavelet type used by AdaptiveWaveletBlock")
# wavelet_alpha：小波残差分支的初始缩放系数；大了小波分支初始影响更强但可能扰动主干，小了更保守但小波作用变弱。
parser.add_argument("--wavelet-alpha", type=float, default=0.05, help="initial residual scale for AdaptiveWaveletBlock")
# wavelet_reg_weight：小波正则损失在 total loss 中的权重；大了更强调小波可重构/抗混叠约束但可能压制恢复损失，小了约束更弱。0.01
parser.add_argument("--wavelet-reg-weight", type=float, default=0.0001, help="weight for AdaptiveWaveletBlock regularization loss")
# use_output_gate：是否启用门控残差输出；关闭时保持普通残差输出 inp + residual。
parser.add_argument("--use-output-gate", type=str2bool, default=True, help="Whether to use gated residual output. If False, use normal residual output.")
# residual_gate_hidden：门控残差输出模块的隐藏通道数；大了表达更强但计算略增。
parser.add_argument("--residual-gate-hidden", type=int, default=16, help="Hidden channels of the residual output gate.")
# residual_gate_bias_init：门控最后一层 bias 初始值；-2 对应初始 gate 约 0.119，训练初期更保守。
parser.add_argument("--residual-gate-bias-init", type=float, default=-2.0, help="Initial bias of the final gate conv. -2 gives initial gate around 0.119.")
# residual_scale_init：门控残差输出中可学习 residual_scale 的初始值。
parser.add_argument("--residual-scale-init", type=float, default=1.0, help="Initial value of learnable residual scale in gated residual output.")
# use_dino_prior：是否启用冻结的 DINOv2 语义先验；当前默认开启，关闭时不加载 DINOv2。
parser.add_argument("--use-dino-prior", action=argparse.BooleanOptionalAction, default=True, help="enable frozen DINOv2 prior injection")
# use_dino_fre1/fre2/fre3：分别控制 DINO prior 是否注入 fre1/fre2/fre3，方便消融。
parser.add_argument("--use-dino-fre1", action=argparse.BooleanOptionalAction, default=True, help="inject DINOv2 prior into fre1 when DINO prior is enabled")
parser.add_argument("--use-dino-fre2", action=argparse.BooleanOptionalAction, default=True, help="inject DINOv2 prior into fre2 when DINO prior is enabled")
parser.add_argument("--use-dino-fre3", action=argparse.BooleanOptionalAction, default=True, help="inject DINOv2 prior into fre3 when DINO prior is enabled")
# dino_model_name/dino_input_size/dino_dim：DINOv2 torch hub 模型名、输入尺寸和 patch token 通道数。
parser.add_argument("--dino-model-name", type=str, default="dinov2_vits14", help="DINOv2 torch hub model name")
parser.add_argument("--dino-input-size", type=int, default=224, help="input size used by DINOv2 prior extractor")
parser.add_argument("--dino-dim", type=int, default=384, help="DINOv2 patch token channel dimension")
# dino_weights_path：本地 DINOv2 权重文件；当前项目默认使用根目录下已下载的 dinov2_vits14_pretrain.pth，避免训练时联网。
parser.add_argument("--dino-weights-path", type=str, default="dinov2_vits14_pretrain.pth", help="local DINOv2 .pth weights path; empty string falls back to torch hub")
# dino_repo_or_dir：可选的本地 facebookresearch/dinov2 仓库路径；通常只给本地 .pth 即可，除非不用 timm。
parser.add_argument("--dino-repo-or-dir", type=str, default=None, help="optional local DINOv2 repository directory used by torch hub source=local")

options = parser.parse_args()
