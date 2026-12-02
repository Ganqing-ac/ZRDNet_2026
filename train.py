import os
import torch
import random
import numpy as np
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime
from data.get_data import *
from model.net import Net as net
from loss.losses import *
from option import option
from eval.measure import *
from eval.eval import test

opt = option().parse_args()

def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def train_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    seed_torch(opt.seed)
    cudnn.benchmark = True
    if opt.gpu_mode and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")

def load_datasets():
    print("===> Loading datasets")
    if opt.dataset_name == 'LOLv1':
        train_set = get_lolv1_training_set(opt.data_train_lolv1, randomcrop_size=opt.crop_size)
        test_set = get_lolv1_test_set(opt.data_test_lolv1)
    elif opt.dataset_name == 'LOLv2_real':
        train_set = get_lolv2real_training_set(opt.data_train_lolv2_real, randomcrop_size=opt.crop_size)
        test_set = get_lolv2real_test_set(opt.data_test_lolv2_real)
    elif opt.dataset_name == 'LOLv2_syn':
        train_set = get_lolv2syn_training_set(opt.data_train_lolv2_syn, randomcrop_size=opt.crop_size)
        test_set = get_lolv2syn_test_set(opt.data_test_lolv2_syn)
    elif opt.dataset_name == 'paired':
        train_set = get_training_set(opt.data_train, randomcrop_size=opt.crop_size)
        test_set = get_test_set(opt.data_test)
    else:
        raise Exception("Should choose a dataset (lolv1, lolv2_real, or lolv2_syn)")
    
    training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchsize, shuffle=True)
    testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)
    return training_data_loader, testing_data_loader

def build_model():
    print("===> Building model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = net().to(device) 
    name = model.name() if hasattr(model, 'name') else model.__class__.__name__
    return model, name

def make_schedule(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.learningrate)
    milestones = [i for i in range(1, opt.num_epochs + 1) if i % opt.decay == 0]
    scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)
    return optimizer, scheduler

def init_loss():
    reconstructionloss = ReconstructionLoss().cuda()
    l_loss = L_control(patch_size=8, gamma=1, mean_val=0.6).cuda()  
    perceptual_loss = PerceptualLoss().cuda()

    return reconstructionloss, l_loss, perceptual_loss

def train(epoch, training_data_loader, model, optimizer, loss_fn):
    model.train()

    reconstructionloss, l_loss, perceptual_loss = loss_fn
    epoch_loss = 0
    tbar = tqdm(training_data_loader)
    
    for batch in tbar:
        img_low = batch[0].cuda()

        R, L, L_enhance, output = model(img_low)

    
        reconstruction_loss = 1.0 * reconstructionloss(img_low, R, L)
        l_ctrl = 20.0 * torch.mean(l_loss(output, img_low))
        l_perceptual = 20.0 * perceptual_loss(R, img_low)

        total_loss = reconstruction_loss + l_ctrl + l_perceptual
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        epoch_loss += total_loss.item()
    
    avg_loss = epoch_loss / len(training_data_loader)
    print(f"===> Epoch[{epoch}] Complete: Avg. Loss: {avg_loss:.4f}")
    return avg_loss

def model_weights_save(epoch, model, model_name, dataset_name):
    '''save model weights'''
    save_dir = './weights/train/' + dataset_name + '/' + model_name
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    model_path = os.path.join(save_dir, f"epoch_{epoch}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"model weights saved to {model_path}")
    return model_path

if __name__ == '__main__':
    train_init()                    
    training_data_loader, testing_data_loader = load_datasets()
    model, model_name = build_model()
    optimizer, scheduler = make_schedule(model)
    loss_fn = init_loss()

    if opt.dataset_name == 'LOLv1':
        label_dir = './dataset/LOLdataset/eval15/high'
    elif opt.dataset_name == 'LOLv2_real':
        label_dir = './dataset/LOLv2/Real_captured/Test/Normal'
    elif opt.dataset_name == 'LOLv2_syn':
        label_dir = './dataset/LOLv2/Synthetic/Test/Normal'
    elif opt.dataset_name == 'paired':
        label_dir = './dataset/LOL-test/reference'

    output_file = os.path.join('./results/', opt.dataset_name, model_name)
    os.makedirs(output_file, exist_ok=True)

    psnr_list = []
    ssim_list = []
    lpips_list = []

    for epoch in range(1, opt.num_epochs + 1):
        train(epoch, training_data_loader, model, optimizer, loss_fn)
        scheduler.step()

        if epoch % opt.per_checkpoint == 0:
            
            model_path = model_weights_save(epoch, model, model_name, opt.dataset_name)
            test(model, testing_data_loader, model_path, output_file)


            img_list = os.path.join(output_file, '*.png')        
            avg_psnr, avg_ssim, avg_lpips = metrics_paired(img_list, label_dir, use_GT_mean=False)  
            print(f"===> Metrics: PSNR: {avg_psnr:.4f}, SSIM: {avg_ssim:.4f}, LPIPS: {avg_lpips:.4f}")
            psnr_list.append(avg_psnr)
            ssim_list.append(avg_ssim)
            lpips_list.append(avg_lpips)
            print(psnr_list)
            print(ssim_list)
            print(lpips_list)
            
        torch.cuda.empty_cache()

    now = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    results_dir = os.path.join(output_file, f'training_{now}')
    os.makedirs(results_dir, exist_ok=True)
    epochs_list = save_metrics_table(results_dir, opt.learningrate, opt.batchsize, opt.per_checkpoint, 
                                     psnr_list, ssim_list, lpips_list)