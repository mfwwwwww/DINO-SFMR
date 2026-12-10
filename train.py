import torch.distributed as dist
import torch
import torch.optim as optim
from pathlib import Path
from dataset import create_loader, create_restore_dataset
from net.M2Restore import M2Restore
from utils.losses import RestorationLoss
from utils.schedulers import LinearWarmupCosineAnnealingLR
from utils.val_utils import calc_psnr, calc_ssim
import numpy as np
import torchvision.utils as vutils
# import wandb
from options import options as opt
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger, WandbLogger, TensorBoardLogger

from evaluate_val_results import (
    build_model as build_eval_model,
    evaluate as evaluate_checkpoint,
    extract_model_state_dict,
    infer_use_dino,
    infer_use_output_gate,
    infer_wavelet_config,
    load_raw_state_dict,
    load_weights,
    resolve_device,
    write_csv as write_eval_csv,
)
from measure_input_target_metrics import collect_pairs, evaluate_pairs


class SaveOnEqualModelCheckpoint(ModelCheckpoint):
    # 用法：在保存最优模型时允许相等分数也替换旧 checkpoint。
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode == "max":
            self.monitor_op = torch.ge
        elif self.mode == "min":
            self.monitor_op = torch.le


class CleanProgressBar(TQDMProgressBar):
    # 用法：隐藏 Lightning 默认进度条里的 logger version，如 v_num=2。
    def get_metrics(self, trainer, pl_module):
        metrics = super().get_metrics(trainer, pl_module)
        metrics.pop("v_num", None)
        return metrics


class SaveAllAfterEpoch(pl.Callback):
    # 用法：完成指定 epoch 之后，每个验证 epoch 额外保存一份完整 checkpoint。
    def __init__(self, dirpath, start_epoch=40):
        super().__init__()
        self.start_epoch = int(start_epoch)
        self.dirpath = Path(dirpath) / f"all_after_{self.start_epoch:03d}"

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.start_epoch <= 0 or trainer.sanity_checking or not trainer.is_global_zero:
            return

        epoch_number = trainer.current_epoch + 1
        if epoch_number <= self.start_epoch:
            return

        self.dirpath.mkdir(parents=True, exist_ok=True)
        metrics = trainer.callback_metrics
        val_psnr = metrics.get("val_psnr")
        val_ssim = metrics.get("val_ssim")
        val_psnr_value = float(val_psnr.detach().cpu()) if torch.is_tensor(val_psnr) else float("nan")
        val_ssim_value = float(val_ssim.detach().cpu()) if torch.is_tensor(val_ssim) else float("nan")
        checkpoint_path = self.dirpath / (
            f"epoch_{epoch_number:03d}-val_psnr_{val_psnr_value:.2f}-val_ssim_{val_ssim_value:.4f}.ckpt"
        )
        trainer.save_checkpoint(str(checkpoint_path))
        pl_module.print(f"Saved full checkpoint: {checkpoint_path}")


class SaveEveryNEpochs(pl.Callback):
    # 用法：每 N 个 epoch 保存一份完整 Lightning checkpoint，包含模型、优化器、scheduler 等训练状态。
    def __init__(self, dirpath, interval=5):
        super().__init__()
        self.interval = int(interval)
        self.dirpath = Path(dirpath) / f"every_{self.interval:03d}_epochs"
        self.saved_paths = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.interval <= 0 or trainer.sanity_checking or not trainer.is_global_zero:
            return

        epoch_number = trainer.current_epoch + 1
        if epoch_number % self.interval != 0:
            return

        self.dirpath.mkdir(parents=True, exist_ok=True)
        metrics = trainer.callback_metrics
        val_psnr = metrics.get("val_psnr")
        val_ssim = metrics.get("val_ssim")
        val_psnr_value = float(val_psnr.detach().cpu()) if torch.is_tensor(val_psnr) else float("nan")
        val_ssim_value = float(val_ssim.detach().cpu()) if torch.is_tensor(val_ssim) else float("nan")
        checkpoint_path = self.dirpath / (
            f"epoch_{epoch_number:03d}-val_psnr_{val_psnr_value:.2f}-val_ssim_{val_ssim_value:.4f}.ckpt"
        )
        trainer.save_checkpoint(str(checkpoint_path))
        self.saved_paths.append(checkpoint_path)
        pl_module.print(f"Saved interval checkpoint: {checkpoint_path}")


class IRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = M2Restore(
            inp_channels=1,
            out_channels=1,
            decoder=True,
            use_adaptive_wavelet=opt.use_adaptive_wavelet,
            wavelet_location=opt.wavelet_location,
            wavelet_type=opt.wavelet_type,
            wavelet_alpha=opt.wavelet_alpha,
            wavelet_reg_weight=opt.wavelet_reg_weight,
            use_output_gate=opt.use_output_gate,
            residual_gate_hidden=opt.residual_gate_hidden,
            residual_gate_bias_init=opt.residual_gate_bias_init,
            residual_scale_init=opt.residual_scale_init,
            use_dino_prior=opt.use_dino_prior,
            use_dino_fre1=opt.use_dino_fre1,
            use_dino_fre2=opt.use_dino_fre2,
            use_dino_fre3=opt.use_dino_fre3,
            dino_model_name=opt.dino_model_name,
            dino_input_size=opt.dino_input_size,
            dino_dim=opt.dino_dim,
            dino_weights_path=opt.dino_weights_path or None,
            dino_repo_or_dir=opt.dino_repo_or_dir,
        )
        if opt.use_adaptive_wavelet:
            assert opt.wavelet_location in ["shallow", "dec1", "both"]
        if opt.use_dino_prior and opt.use_dino_fre2:
            assert hasattr(self.net.fre2, "dino_boundary_scale")
        if opt.use_output_gate:
            assert self.net.residual_output_gate is not None

        self.wavelet_reg_weight = opt.wavelet_reg_weight
        self.loss_fn = RestorationLoss(
            charbonnier_weight=opt.charbonnier_weight,
            ms_ssim_weight=opt.ms_ssim_weight,
            edge_weight=opt.edge_weight,
            fft_weight=opt.fft_weight,
            wavelet_hf_weight=opt.wavelet_hf_weight,
        )
        self.always_log_metrics = {
            "loss_total",
            "loss_restoration",
            "loss_charbonnier",
            "loss_ms_ssim",
            "loss_edge",
            "loss_fft",
            "val_psnr",
            "val_ssim",
        }
        self.loss_log_weights = {
            "loss_charbonnier": self.loss_fn.charbonnier_weight,
            "loss_ms_ssim": self.loss_fn.ms_ssim_weight,
            "loss_edge": self.loss_fn.edge_weight,
            "loss_fft": self.loss_fn.fft_weight,
            "loss_wavelet_hf": self.loss_fn.wavelet_hf_weight,
            "loss_wavelet_reg": self.wavelet_reg_weight,
            "loss_wavelet_reg_weighted": self.wavelet_reg_weight,
        }
        self.epoch_print_order = [
            "loss_total",
            "loss_restoration",
            "loss_charbonnier",
            "loss_ms_ssim",
            "loss_edge",
            "loss_fft",
            "loss_wavelet_hf",
            "loss_wavelet_reg",
            "loss_wavelet_reg_weighted",
            "val_psnr",
            "val_ssim",
        ]
        self.best_val_sample = None
        self.best_val_image_dir = Path(opt.ckpt_dir) / "best_val_images"
    
    def forward(self,x):
        return self.net(x)

    # 用法：向外暴露主网络的小波正则项，方便训练逻辑统一调用。
    def get_wavelet_loss(self):
        return self.net.get_wavelet_loss()

    def should_log_metric(self, metric_name):
        return metric_name in self.always_log_metrics or metric_name not in self.loss_log_weights or self.loss_log_weights[metric_name] != 0

    def format_epoch_metric(self, metric_name, metric_value):
        value = metric_value.detach() if isinstance(metric_value, torch.Tensor) else torch.as_tensor(metric_value)
        if value.numel() != 1:
            value = value.mean()
        precision = 2 if metric_name == "val_psnr" else 4
        return f"{metric_name}={value.item():.{precision}f}"

    def format_image_name(self, image_names, index):
        if isinstance(image_names, (list, tuple)):
            name = image_names[index]
        elif torch.is_tensor(image_names):
            name = f"{int(image_names[index].item()):04d}.png"
        else:
            name = str(image_names)

        name = Path(str(name)).name
        if not Path(name).suffix:
            name = f"{name}.png"
        return name

    def update_best_val_sample(self, restored, image_names, psnr_values, ssim_values):
        if self.trainer.sanity_checking:
            return

        for index, (psnr_value, ssim_value) in enumerate(zip(psnr_values, ssim_values)):
            if self.best_val_sample is not None and psnr_value <= self.best_val_sample["psnr"]:
                continue

            self.best_val_sample = {
                "name": self.format_image_name(image_names, index),
                "psnr": float(psnr_value),
                "ssim": float(ssim_value),
                "image": restored[index].detach().cpu().clamp(0.0, 1.0),
            }

    def save_best_val_sample(self):
        if self.best_val_sample is None:
            return None

        self.best_val_image_dir.mkdir(parents=True, exist_ok=True)
        save_path = self.best_val_image_dir / f"epoch_{self.current_epoch:03d}_{self.best_val_sample['name']}"
        vutils.save_image(self.best_val_sample["image"], str(save_path))
        return save_path
    
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        inputs, targets, _image_names = batch
        restored = self.net(inputs)

        restoration_loss, loss_items = self.loss_fn(restored, targets)
        wavelet_reg = self.get_wavelet_loss() if hasattr(self, "get_wavelet_loss") else restored.new_tensor(0.0)
        wavelet_reg_weighted = self.wavelet_reg_weight * wavelet_reg
        total_loss = restoration_loss + wavelet_reg_weighted
        progress_losses = {
            "loss_total": total_loss,
            "loss_restoration": restoration_loss,
        }
        if self.wavelet_reg_weight != 0:
            progress_losses["loss_wavelet_reg"] = wavelet_reg
            progress_losses["loss_wavelet_reg_weighted"] = wavelet_reg_weighted
        progress_losses.update(loss_items)
        for loss_name, loss_value in progress_losses.items():
            if not self.should_log_metric(loss_name):
                continue
            self.log(
                loss_name,
                loss_value.detach(),
                prog_bar=True,
                logger=True,
                on_step=False,
                on_epoch=True,
                batch_size=inputs.size(0),
            )

        return total_loss

    # 用法：每个验证 batch 计算 PSNR/SSIM，epoch 结束后 Lightning 会聚合成 val_psnr/val_ssim。
    def validation_step(self, batch, batch_idx):
        inputs, targets, _image_names = batch
        restored = self.net(inputs)

        psnr_values = calc_psnr(restored, targets)
        ssim_values = calc_ssim(restored, targets)
        self.update_best_val_sample(restored, _image_names, psnr_values, ssim_values)

        psnr = torch.tensor(psnr_values, device=self.device).mean()
        ssim = torch.tensor(ssim_values, device=self.device).mean()

        self.log("val_psnr", psnr, prog_bar=False, logger=True, on_step=False, on_epoch=True, batch_size=inputs.size(0))
        self.log("val_ssim", ssim, prog_bar=False, logger=True, on_step=False, on_epoch=True, batch_size=inputs.size(0))
        return {"val_psnr": psnr, "val_ssim": ssim}

    def on_validation_epoch_start(self):
        if not self.trainer.sanity_checking:
            self.best_val_sample = None

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        metric_parts = []
        for metric_name in self.epoch_print_order:
            if not self.should_log_metric(metric_name):
                continue
            metric_value = self.trainer.callback_metrics.get(metric_name)
            if metric_value is None:
                continue
            metric_parts.append(self.format_epoch_metric(metric_name, metric_value))

        best_val_path = self.save_best_val_sample()
        if self.best_val_sample is not None:
            metric_parts.append(
                "best_val_image={name}, best_val_psnr={psnr:.2f}, best_val_ssim={ssim:.4f}".format(
                    name=self.best_val_sample["name"],
                    psnr=self.best_val_sample["psnr"],
                    ssim=self.best_val_sample["ssim"],
                )
            )
            if best_val_path is not None:
                metric_parts.append(f"best_val_saved={best_val_path}")

        if metric_parts:
            self.print(f"Epoch {self.current_epoch} finished: " + ", ".join(metric_parts))
    
    def lr_scheduler_step(self,scheduler,metric):
        scheduler.step(self.current_epoch)
        lr = scheduler.get_lr()
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=opt.lr)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=15,max_epochs=opt.epochs)

        return [optimizer],[scheduler]


def get_saved_interval_checkpoints(saved_paths=None):
    if saved_paths:
        return [Path(path) for path in saved_paths if Path(path).is_file()]

    if opt.checkpoint_interval <= 0:
        return []

    interval_dir = Path(opt.ckpt_dir) / f"every_{int(opt.checkpoint_interval):03d}_epochs"
    if not interval_dir.is_dir():
        return []
    return sorted(interval_dir.glob("*.ckpt"))


def export_checkpoint_results(ckpt_path, valset, output_dir):
    print(f"Running automatic validation export with saved checkpoint: {ckpt_path}")
    raw_state_dict = load_raw_state_dict(ckpt_path)
    model_state_dict = extract_model_state_dict(raw_state_dict)
    use_dino_prior = infer_use_dino(model_state_dict)
    use_adaptive_wavelet, wavelet_location = infer_wavelet_config(model_state_dict)
    use_output_gate = infer_use_output_gate(model_state_dict)

    eval_loader = create_loader(dataset=valset, batch_size=1, shuffle=False, num_workers=0)
    device = resolve_device("auto")
    eval_model = build_eval_model(
        opt,
        use_dino_prior,
        use_adaptive_wavelet,
        wavelet_location,
        use_output_gate,
    )
    load_weights(eval_model, model_state_dict)
    eval_model = eval_model.to(device)
    rows, avg_psnr, avg_ssim = evaluate_checkpoint(eval_model, eval_loader, device, output_dir)
    csv_path = output_dir / "val_metrics.csv"
    write_eval_csv(rows, avg_psnr, avg_ssim, csv_path)
    print(f"Automatic validation PSNR: {avg_psnr:.6f}, SSIM: {avg_ssim:.6f}")
    print(f"Automatic validation restored images: {output_dir / 'restored'}")
    print(f"Automatic validation CSV: {csv_path}")

    del eval_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_post_training_outputs(valset, saved_interval_paths=None):
    result_dir = Path(opt.eval_result_dir) if opt.eval_result_dir else Path(opt.ckpt_dir) / "result"

    if opt.auto_eval_after_train:
        interval_checkpoints = get_saved_interval_checkpoints(saved_interval_paths)
        if not interval_checkpoints:
            print("Skipping automatic validation export: no interval checkpoints were saved.")
        else:
            saved_result_dir = result_dir / f"every_{int(opt.checkpoint_interval):03d}_epochs"
            for ckpt_path in interval_checkpoints:
                output_dir = saved_result_dir / ckpt_path.stem
                export_checkpoint_results(ckpt_path, valset, output_dir)

    if opt.auto_measure_baseline_after_train:
        print("Measuring input-target baseline metrics.")
        baseline_csv_path = result_dir / "input_target_metrics.csv"
        pairs = collect_pairs(valset.input_dir, valset.target_dir)
        _rows, avg_psnr, avg_ssim = evaluate_pairs(pairs, baseline_csv_path)
        print(f"Input-target baseline PSNR: {avg_psnr:.6f}, SSIM: {avg_ssim:.6f}")
        print(f"Input-target baseline CSV: {baseline_csv_path}")


def main():
    print("Options")
    print(opt)
    seed = opt.seed
    # random seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if opt.wblogger is not None:
        logger = [
            WandbLogger(project=opt.wblogger, name="M2Restore-Train"),
            CSVLogger(save_dir="logs", name="csv_logs"),
        ]
    else:
        logger = [
            TensorBoardLogger(save_dir="logs/"),
            CSVLogger(save_dir="logs", name="csv_logs"),
        ]

    checkpoint_callback = SaveOnEqualModelCheckpoint(
        dirpath=opt.ckpt_dir,
        filename="best-val-psnr-{epoch:03d}-{val_psnr:.2f}",
        monitor="val_psnr",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )

    trainset = create_restore_dataset(root=opt.data_root,
                                      split='train',
                                      image_size=opt.image_size,
                                      augment=opt.augment,
                                      input_subdir=opt.input_subdir,
                                      input_rate=opt.input_rate)
    valset = create_restore_dataset(root=opt.data_root,
                                    split='val',
                                    image_size=opt.image_size,
                                    augment=False,
                                    input_subdir=opt.input_subdir,
                                    input_rate=opt.input_rate)

    trainloader = create_loader(dataset=trainset,
                                batch_size=opt.batch_size,
                                shuffle=True,
                                num_workers=opt.num_workers)
    valloader = create_loader(dataset=valset,
                              batch_size=1,
                              shuffle=False,
                              num_workers=opt.num_workers)
    
    model = IRModel()
    
    interval_checkpoint_callback = SaveEveryNEpochs(opt.ckpt_dir, interval=opt.checkpoint_interval)
    callbacks = [checkpoint_callback, interval_checkpoint_callback, CleanProgressBar()]
    if opt.save_all_after_epoch > 0:
        callbacks.append(SaveAllAfterEpoch(opt.ckpt_dir, start_epoch=opt.save_all_after_epoch))

    trainer = pl.Trainer( max_epochs=opt.epochs,
                          accelerator="gpu",
                          devices=opt.num_gpus,
                          logger=logger,
                          callbacks=callbacks,
                          accumulate_grad_batches = 4,
                          )
    trainer.fit(model=model,
                train_dataloaders=trainloader,
                val_dataloaders=valloader)
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if trainer.is_global_zero:
        run_post_training_outputs(valset, interval_checkpoint_callback.saved_paths)

if __name__ == '__main__':
    main()
