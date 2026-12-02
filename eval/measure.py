import os
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
import torch
import glob
import cv2
import lpips
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import platform
from datetime import datetime
import imquality.brisque as brisque
from eval.cal_niqe import *
import matplotlib.pyplot as plt

mea_parser = argparse.ArgumentParser(description='Measure')
mea_parser.add_argument('--use_GT_mean', action='store_true', help='Use the mean of GT to rectify the output of the model')
mea_parser.add_argument('--lol', action='store_true', help='measure lolv1 dataset')
mea_parser.add_argument('--lol_v2_real', action='store_true', help='measure lol_v2_real dataset')
mea_parser.add_argument('--lol_v2_syn', action='store_true', help='measure lol_v2_syn dataset')
mea = mea_parser.parse_args()

def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5] 
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    '''
    calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / (np.mean(np.square(diff)) + 1e-8))
    return psnr

def metrics_paired(im_dir, label_dir, use_GT_mean):
    avg_psnr = 0
    avg_ssim = 0
    avg_lpips = 0
    n = 0
    loss_fn = lpips.LPIPS(net='alex')
    loss_fn.cuda()
    
    for item in tqdm(sorted(glob.glob(im_dir))):
        n += 1
        
        im1 = Image.open(item).convert('RGB') 

        os_name = platform.system()
        if os_name.lower() == 'windows':
            name = item.split('\\')[-1]
        elif os_name.lower() == 'linux':
            name = item.split('/')[-1]
        else:
            name = item.split('/')[-1]
            
        im2 = Image.open(os.path.join(label_dir, name)).convert('RGB')
        (h, w) = im2.size
        im1 = im1.resize(im2.size)  
        im1 = np.array(im1) 
        im2 = np.array(im2)
        
        if use_GT_mean:
            mean_restored = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY).mean()
            mean_target = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY).mean()
            im1 = np.clip(im1 * (mean_target/mean_restored), 0, 255)
        
        score_psnr = calculate_psnr(im1, im2)
        score_ssim = calculate_ssim(im1, im2)

        ex_p0 = lpips.im2tensor(im1).cuda()
        ex_ref = lpips.im2tensor(im2).cuda()
        score_lpips = loss_fn.forward(ex_ref, ex_p0)
    
        avg_psnr += score_psnr
        avg_ssim += score_ssim
        avg_lpips += score_lpips.item()
        torch.cuda.empty_cache()
    

    avg_psnr = avg_psnr / n
    avg_ssim = avg_ssim / n
    avg_lpips = avg_lpips / n
    return avg_psnr, avg_ssim, avg_lpips

def metrics_unpaired(img_dir):
    n = 0
    avg_niqe = 0
    avg_brisque = 0
        
    for item in tqdm(sorted(glob.glob(img_dir))):
        n += 1
        
        im1 = Image.open(item).convert('RGB')
        score_brisque = brisque.score(im1) 
        im1 = np.array(im1)
        score_niqe = calculate_niqe(im1)
        
        
        avg_brisque += score_brisque
        avg_niqe += score_niqe

        torch.cuda.empty_cache()
    
    avg_brisque = avg_brisque / n
    avg_niqe = avg_niqe / n

    return avg_brisque, avg_niqe

def save_metrics_table(results_dir, learning_rate, batch_size, per_checkpoint, psnr_list, ssim_list, lpips_list):
    now = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    
    file_path = os.path.join(results_dir, f"metrics_{now}.md")
    with open(file_path, "w") as f:
        f.write(f"Learning Rate: {learning_rate} | Batch Size: {batch_size}\n\n")
        f.write("## Loss Functions\n")
        f.write("| Epochs | PSNR | SSIM | LPIPS |\n")
        f.write("|---|---|---|---|\n")
        
        epochs_list = []
        for i, (p, s, l) in enumerate(zip(psnr_list, ssim_list, lpips_list)):
            curr_epoch = (i + 1) * per_checkpoint
            epochs_list.append(curr_epoch)
            f.write(f"| {curr_epoch} | {p:.4f} | {s:.4f} | {l:.4f} |\n")
           
    return epochs_list

def save_plot(results_dir, epochs_list, psnr_list, ssim_list, lpips_list):
    plot_path = os.path.join(results_dir, f"plot.png")
    if len(epochs_list) > 0:  
        plt.figure(figsize=(18, 5))  
        
        plt.subplot(1, 3, 1)
        plt.plot(epochs_list, psnr_list, marker='o', color='b', linestyle='-', linewidth=2)
        plt.title('PSNR')
        plt.xlabel('Epoch')
        plt.ylabel('PSNR (dB)')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.subplot(1, 3, 2)
        plt.plot(epochs_list, ssim_list, marker='s', color='g', linestyle='-', linewidth=2)
        plt.title('SSIM')
        plt.xlabel('Epoch')
        plt.ylabel('SSIM')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.subplot(1, 3, 3)
        plt.plot(epochs_list, lpips_list, marker='^', color='r', linestyle='-', linewidth=2)
        plt.title('LPIPS')
        plt.xlabel('Epoch')
        plt.ylabel('LPIPS')
        plt.grid(True, linestyle='--', alpha=0.6)
                
        plt.tight_layout()

        if not os.path.exists(os.path.dirname(plot_path)):
            os.makedirs(os.path.dirname(plot_path))
        plt.savefig(plot_path, dpi=300) 
        print(f"===> Metrics plot saved to {plot_path}")
                    
        plt.close() 