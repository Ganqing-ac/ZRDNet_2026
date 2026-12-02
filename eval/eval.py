import os
import torch
import torch.nn.functional as F
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse
from tqdm import tqdm
from torchvision import transforms

eval_parser = argparse.ArgumentParser(description='Eval')
eval_parser.add_argument('--perc', action='store_true', help='trained with perceptual loss')
eval_parser.add_argument('--lol', action='store_true', help='output lolv1 dataset')
eval_parser.add_argument('--lol_v2_real', action='store_true', help='output lol_v2_real dataset')
eval_parser.add_argument('--lol_v2_syn', action='store_true', help='output lol_v2_syn dataset')
eval_parser.add_argument('--SICE_grad', action='store_true', help='output SICE_grad dataset')
eval_parser.add_argument('--SICE_mix', action='store_true', help='output SICE_mix dataset')

eval_parser.add_argument('--best_GT_mean', action='store_true', help='output lol_v2_real dataset best_GT_mean')
eval_parser.add_argument('--best_PSNR', action='store_true', help='output lol_v2_real dataset best_PSNR')
eval_parser.add_argument('--best_SSIM', action='store_true', help='output lol_v2_real dataset best_SSIM')

eval_parser.add_argument('--custome', action='store_true', help='output custome dataset')
eval_parser.add_argument('--custome_path', type=str, default='./YOLO')
eval_parser.add_argument('--unpaired', action='store_true', help='output unpaired dataset')
eval_parser.add_argument('--alpha', type=float, default=1.0)
eval_parser.add_argument('--gamma', type=float, default=1.0)
eval_parser.add_argument('--unpaired_weights', type=str, default='./weights/LOLv2_syn/w_perc.pth')

ep = eval_parser.parse_args()

def test(model, testing_data_loader, model_path, output_file):
    torch.set_grad_enabled(False)
    model.load_state_dict(torch.load(model_path, map_location=lambda storage, loc: storage))
    print('Pre-trained model is loaded.')
    model.eval()
    print('===> Evaluation:')
       
    os.makedirs(output_file, exist_ok=True)
    os.makedirs(os.path.join(output_file, 'R'), exist_ok=True)
    os.makedirs(os.path.join(output_file, 'L'), exist_ok=True)
    os.makedirs(os.path.join(output_file, 'L_enhance'), exist_ok=True)

    for batch in tqdm(testing_data_loader):
        with torch.no_grad():
            input, name = batch[0], batch[1]
            
            input = input.cuda()
            h, w = input.shape[2], input.shape[3]
            pad_h = (16 - h % 16) % 16
            pad_w = (16 - w % 16) % 16

            if pad_h > 0 or pad_w > 0:
                input = F.pad(input, [0, pad_w, 0, pad_h], mode='reflect')


            R, L, L_enhance, output = model(input)

            if pad_h > 0 or pad_w > 0:
                output = output[:, :, :h, :w]
                R = R[:, :, :h, :w]
                L = L[:, :, :h, :w]
                L_enhance = L_enhance[:, :, :h, :w]

        output = torch.clamp(output.cuda(),0,1).cuda()
        output_img = transforms.ToPILImage()(output.squeeze(0))
        R = torch.clamp(R.cuda(),0,1).cuda()
        R_img = transforms.ToPILImage()(R.squeeze(0))
        L = torch.clamp(L.cuda(),0,1).cuda()
        L_img = transforms.ToPILImage()(L.squeeze(0))
        L_enhance = torch.clamp(L_enhance.cuda(),0,1).cuda()
        L_enhance_img = transforms.ToPILImage()(L_enhance.squeeze(0))

        output_img.save(os.path.join(output_file, name[0]))
        R_img.save(os.path.join(output_file, 'R' , name[0]))
        L_img.save(os.path.join(output_file, 'L' , name[0]))
        L_enhance_img.save(os.path.join(output_file, 'L_enhance' , name[0]))
        torch.cuda.empty_cache()

    print('===> End evaluation')
    torch.set_grad_enabled(True)
    
def test_unpaired(model, testing_data_loader, model_path, output_file):
    torch.set_grad_enabled(False)
    model.load_state_dict(torch.load(model_path, map_location=lambda storage, loc: storage))
    print('Pre-trained model is loaded.')
    model.eval()
    print('======> Evaluation:')
  
    os.makedirs(output_file, exist_ok=True)
    os.makedirs(os.path.join(output_file, 'R'), exist_ok=True)
    os.makedirs(os.path.join(output_file, 'L'), exist_ok=True)
    os.makedirs(os.path.join(output_file, 'L_enhance'), exist_ok=True)

    for batch in tqdm(testing_data_loader):
        with torch.no_grad():
            input, name = batch[0], batch[1]
            
            input = input.cuda()
            h, w = input.shape[2], input.shape[3]
            
            pad_h = (16 - h % 16) % 16
            pad_w = (16 - w % 16) % 16

            if pad_h > 0 or pad_w > 0:
                input = F.pad(input, [0, pad_w, 0, pad_h], mode='reflect')

            R, L, L_enhance, output = model(input)
            
            if pad_h > 0 or pad_w > 0:
                output = output[:, :, :h, :w]
                R = R[:, :, :h, :w]
                L_enhance = L_enhance[:, :, :h, :w]
        
        R = torch.clamp(R.cuda(),0,1).cuda()
        R_img = transforms.ToPILImage()(R.squeeze(0))
        L = torch.clamp(L.cuda(),0,1).cuda()
        L_img = transforms.ToPILImage()(L.squeeze(0))
        L_enhance = torch.clamp(L_enhance.cuda(),0,1).cuda()
        L_enhance_img = transforms.ToPILImage()(L_enhance.squeeze(0))
        output = torch.clamp(output.cuda(),0,1).cuda()
        output_img = transforms.ToPILImage()(output.squeeze(0))
        
        R_img.save(os.path.join(output_file, 'R' , name[0]))
        L_img.save(os.path.join(output_file, 'L' , name[0]))
        L_enhance_img.save(os.path.join(output_file, 'L_enhance' , name[0]))
        output_img.save(os.path.join(output_file, name[0]))

        torch.cuda.empty_cache()

    print('======> End evaluation')
    torch.set_grad_enabled(True)