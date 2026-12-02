import argparse

def option():
    parser = argparse.ArgumentParser(description = 'training settings')
    parser.add_argument('--seed', type = int, default = 20, help = 'random seed for reproducibility')
    parser.add_argument('--gpu_mode', type = bool, default = True)

    parser.add_argument('--learningrate', type = float, default = 1e-4, help = 'Learning Rate')
    parser.add_argument('--decay', type = int, default = 50, help = 'Learning Rate decay every N epochs')
    parser.add_argument('--gamma', type = float, default = 0.5, help = 'Learning Rate decay factor')
    parser.add_argument('--grad_detect', type = bool, default = True, help = 'use gradient detection loss or not')

    parser.add_argument('--batchsize', type = int, default = 8, help = 'training batch size')
    parser.add_argument('--num_epochs', type = int, default = 300, help = 'number of epochs to train for end')
    parser.add_argument('--per_checkpoint', type = int, default = 10, help = 'save model per N epochs')

    # choose dataset
    parser.add_argument('--dataset_name', type = str, default = 'LOLv2_real', help = 'choose dataset for training', choices=['LOLv1','LOLv2_real','LOLv2_syn','paired'])

    # training datasets path
    parser.add_argument('--data_train_lolv1', type = str, default = './dataset/LOLdataset/our485')
    parser.add_argument('--data_train_lolv2_real', type = str, default = './dataset/LOLv2/Real_captured/Train')
    parser.add_argument('--data_train_lolv2_syn', type = str, default = './dataset/LOLv2/Synthetic/Train')
    parser.add_argument('--data_train', type=str, default='dataset/PairLIE-training-dataset')
    parser.add_argument('--data_test', type=str, default='dataset/LOL-test/raw')

    # testing datasets path
    parser.add_argument('--data_test_lolv1', type = str, default = './dataset/LOLdataset/eval15/low')
    parser.add_argument('--data_test_lolv2_real', type = str, default = './dataset/LOLv2/Real_captured/Test/Low')
    parser.add_argument('--data_test_lolv2_syn', type = str, default = './dataset/LOLv2/Synthetic/Test/Low')

    # other training settings
    parser.add_argument('--crop_size', type = int, default = 256, help = 'image crop size (patch size)')
    parser.add_argument('--threads', type = int, default = 16, help = 'number of threads for dataloader to use')
    parser.add_argument('--output_test_img_folder', type = str, default = './results', help = 'Location to save validation datasets')
    parser.add_argument('--L_alpha', type = float, default = 0.14, help = 'alpha for L_hat = L^alpha')

    parser.add_argument('--model_save_path', type = str, default = './model_dict', help = 'Location to save checkpoint models')
    parser.add_argument('--model_load_path', type = str, default = './model_dict/best_model.pth', help = 'Location to load checkpoint models')

    return parser