import os
import torch
from datetime import datetime
from eval.eval import test
from eval.measure import metrics_unpaired
from data.get_data import get_DICM_test_set, get_LIME_test_set, get_MEF_test_set, get_NPE_test_set, get_VV_test_set
from torch.utils.data import DataLoader
from model.net import Net as net
import argparse

eval_parser = argparse.ArgumentParser(description='Eval')
eval_parser.add_argument('--pretrained', type=str, default='LOLv2_real', help='choose pretrained model')
eval_parser.add_argument('--output_test_img_folder', type = str, default = './results', help = 'Location to save validation datasets')

eval_parser.add_argument('--dataset_name', type=str, default='DICM', help='choose dataset for evaluation', choices=['LOLv1','LOLv2_real','LOLv2_syn','DICM', 'LIME', 'MEF', 'NPE', 'VV'])
eval_parser.add_argument('--LOLv1_dir', type=str, default='dataset/LOL/eval15/low', help='directory for LOLv1 dataset')
eval_parser.add_argument('--LOLv2_real_dir', type=str, default='dataset/LOLv2/Real_captured/Test/Low', help='directory for LOLv2_real dataset')
eval_parser.add_argument('--LOLv2_syn_dir', type=str, default='dataset/LOLv2/Synthetic/Test/Low', help='directory for LOLv2_syn dataset')
eval_parser.add_argument('--DICM_dir', type=str, default='./dataset/DICM/DICM', help='directory for DICM dataset')
eval_parser.add_argument('--LIME_dir', type=str, default='./dataset/LIME/LIME', help='directory for LIME dataset')
eval_parser.add_argument('--MEF_dir', type=str, default='./dataset/MEF/MEF', help='directory for MEF dataset')
eval_parser.add_argument('--NPE_dir', type=str, default='./dataset/NPE/NPE', help='directory for NPE dataset')
eval_parser.add_argument('--VV_dir', type=str, default='./dataset/VV/VV', help='directory for VV dataset')

eval_parser.add_argument('--threads', type = int, default = 16, help = 'number of threads for dataloader to use')
ep = eval_parser.parse_args()

def load_datasets():
    print("===> Loading datasets")

    if ep.dataset_name == 'DICM':
        test_set = get_DICM_test_set(ep.DICM_dir)
    elif ep.dataset_name == 'LIME':
        test_set = get_LIME_test_set(ep.LIME_dir)
    elif ep.dataset_name == 'MEF':
        test_set = get_MEF_test_set(ep.MEF_dir)
    elif ep.dataset_name == 'NPE':
        test_set = get_NPE_test_set(ep.NPE_dir)
    elif ep.dataset_name == 'VV':
        test_set = get_VV_test_set(ep.VV_dir)

    testing_data_loader = DataLoader(dataset=test_set, num_workers=ep.threads, batch_size=1, shuffle=False)
    return testing_data_loader

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    now = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    
    model = net().to(device)
    output_file = os.path.join(ep.output_test_img_folder, ep.dataset_name, 'ZRDNet', f'{now}')
    model_path = f'weights/epoch_300.pth'

    if not os.path.exists(output_file):
        os.makedirs(output_file)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=lambda storage, loc: storage))

    testing_data_loader = load_datasets()

    if ep.dataset_name == 'DICM':
        img_dir = os.path.join(output_file, '*.jpg')
    elif ep.dataset_name == 'LIME':
        img_dir = os.path.join(output_file, '*.bmp')
    elif ep.dataset_name == 'MEF':
        img_dir = os.path.join(output_file, '*.png')
    elif ep.dataset_name == 'NPE':
        img_dir = os.path.join(output_file, '*.png')
    elif ep.dataset_name == 'VV':
        img_dir = os.path.join(output_file, '*.jpg')

    test(model, testing_data_loader, model_path, output_file)
        
    avg_brisque, avg_niqe = metrics_unpaired(img_dir)
    print(f'{avg_brisque:.2f}')
    print(f'{avg_niqe:.2f}')