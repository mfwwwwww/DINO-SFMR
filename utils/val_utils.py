import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.utils as utils
from tqdm import tqdm


# 用法：把输入张量统一整理成灰度 batch，具体指标函数再决定是否 clamp 到 [0,1]。
def _to_gray_batch(image):
    image = image.detach()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.shape[1] == 1:
        return image
    if image.shape[1] >= 3:
        return image[:, :3].mean(dim=1, keepdim=True)
    raise ValueError(f"Expected image with 1 or 3 channels, got {image.shape[1]}")


# 用法：按 batch 计算灰度 PSNR，输入为 torch 图像张量，范围为 [0,1]。
def calc_psnr(im1, im2):
    pred_eval = _to_gray_batch(im1).clamp(0.0, 1.0)
    gt_eval = _to_gray_batch(im2).clamp(0.0, 1.0)
    mse = (pred_eval - gt_eval).pow(2).flatten(1).mean(dim=1)
    psnr = -10.0 * torch.log10(mse + 1e-8)
    return psnr.detach().cpu().tolist()


# 用法：按 batch 计算灰度 SSIM，使用纯 torch 实现，避免依赖 skimage/cv2。
def calc_ssim(im1, im2):
    im1 = _to_gray_batch(im1).clamp(0.0, 1.0)
    im2 = _to_gray_batch(im2).clamp(0.0, 1.0)
    window_size = 11
    padding = window_size // 2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = F.avg_pool2d(im1, window_size, stride=1, padding=padding, count_include_pad=False)
    mu2 = F.avg_pool2d(im2, window_size, stride=1, padding=padding, count_include_pad=False)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu12 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(im1 * im1, window_size, stride=1, padding=padding, count_include_pad=False) - mu1_sq
    sigma2_sq = F.avg_pool2d(im2 * im2, window_size, stride=1, padding=padding, count_include_pad=False) - mu2_sq
    sigma12 = F.avg_pool2d(im1 * im2, window_size, stride=1, padding=padding, count_include_pad=False) - mu12

    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.flatten(1).mean(dim=1).detach().cpu().tolist()

# 用法：按 batch 计算预测图和 GT 的 PSNR 列表，输入范围默认 [0,1]。
def to_psnr(pred_image, gt):
    return calc_psnr(pred_image, gt)


# 用法：按 batch 计算预测图与 GT 的 SSIM 列表。
def to_ssim_skimage(pred_image, gt):
    return calc_ssim(pred_image, gt)


def _unpack_restore_batch(batch):
    if len(batch) == 3:
        input_im, gt, imgid = batch
    else:
        raise ValueError(f"Expected restore batch with 3 items, got {len(batch)}")
    return input_im, gt, imgid


# 用法：遍历验证 DataLoader，计算平均 PSNR/SSIM，并可选择保存恢复图像。
def validation(net, val_data_loader, device, exp_name, save_tag=False, output_dir="M2Restore_results"):

    psnr_list = []
    ssim_list = []

    with torch.no_grad():
        for batch in tqdm(val_data_loader):
            input_im, gt, imgid = _unpack_restore_batch(batch)
            input_im, gt = input_im.to(device), gt.to(device)
            pred_image = net(input_im)
            # --- Calculate the average PSNR --- #
            psnr_list.extend(calc_psnr(pred_image, gt))

            # --- Calculate the average SSIM --- #
            ssim_list.extend(calc_ssim(pred_image, gt))

            # --- Save image --- #
            if save_tag:
                save_image(pred_image, imgid, exp_name, 'REAL', output_dir=output_dir)

    avr_psnr = sum(psnr_list) / len(psnr_list)
    avr_ssim = sum(ssim_list) / len(ssim_list)
    # avr_psnr = 0
    # avr_ssim = 0
    return avr_psnr, avr_ssim


# 用法：按指定 category 运行验证并可保存结果，返回平均 PSNR 和 SSIM。
def validation_val(net, val_data_loader, device, exp_name, category, save_tag=False):

    psnr_list = []
    ssim_list = []

    for batch_id, val_data in enumerate(val_data_loader):

        with torch.no_grad():
            input_im, gt, imgid = _unpack_restore_batch(val_data)
            input_im = input_im.to(device)
            gt = gt.to(device)
            pred_image = net(input_im)

# --- Calculate the average PSNR --- #
        psnr_list.extend(calc_psnr(pred_image, gt))

        # --- Calculate the average SSIM --- #
        ssim_list.extend(calc_ssim(pred_image, gt))

        # --- Save image --- #
        if save_tag:
            # print()
            save_image(pred_image, imgid, exp_name, category)

    avr_psnr = sum(psnr_list) / len(psnr_list)
    avr_ssim = sum(ssim_list) / len(ssim_list)
    return avr_psnr, avr_ssim

# 用法：从 DataLoader collate 后的 image_name 中取出当前样本名，缺少后缀时默认补 .png。
def _format_image_name(image_name, index):
    if isinstance(image_name, (list, tuple)):
        name = image_name[index]
    elif torch.is_tensor(image_name):
        name = f"{int(image_name[index].item()):04d}.png"
    else:
        name = str(image_name)

    name = Path(str(name)).name
    if not Path(name).suffix:
        name = f"{name}.png"
    return name


# 用法：把 batch 中的预测图保存到 output_dir/category/exp_name 目录。
def save_image(pred_image, image_name, exp_name, category, output_dir="M2Restore_results"):
    pred_image_images = torch.split(pred_image, 1, dim=0)
    batch_num = len(pred_image_images)
    save_dir = Path(output_dir) / category / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    for ind in range(batch_num):
        image_name_1 = _format_image_name(image_name, ind)
        utils.save_image(pred_image_images[ind].clamp(0, 1), str(save_dir / image_name_1))


# 用法：打印训练/验证指标，并把日志追加写入 training_log/exp_name_log.txt。
def print_log(epoch, num_epochs, one_epoch_time, train_psnr, val_psnr, val_ssim, exp_name):
    print('({0:.0f}s) Epoch [{1}/{2}], Train_PSNR:{3:.2f}, Val_PSNR:{4:.2f}, Val_SSIM:{5:.4f}'
          .format(one_epoch_time, epoch, num_epochs, train_psnr, val_psnr, val_ssim))

    # --- Write the training log --- #
    with open('./training_log/{}_log.txt'.format( exp_name), 'a') as f:
        print('Date: {0}s, Time_Cost: {1:.0f}s, Epoch: [{2}/{3}], Train_PSNR: {4:.2f}, Val_PSNR: {5:.2f}, Val_SSIM: {6:.4f}'
              .format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                      one_epoch_time, epoch, num_epochs, train_psnr, val_psnr, val_ssim), file=f)



# 用法：按固定 step 衰减 optimizer 的学习率，并打印当前学习率。
def adjust_learning_rate(optimizer, epoch,  lr_decay=0.5):

    # --- Decay learning rate --- #
    step = 100

    torch.Exponential(optimizer, gamma=0.95)

    if not epoch % step and epoch > 0:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= lr_decay
            print('Learning rate sets to {}.'.format(param_group['lr']))
    else:
        for param_group in optimizer.param_groups:
            print('Learning rate sets to {}.'.format(param_group['lr']))
	
