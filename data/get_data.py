from data.read_paired import LOLv1TrainDataset, LOLv1TestDataset, LOLv2RealTrainDataset, LOLv2RealTestDataset, LOLv2SynTrainDataset, LOLv2SynTestDataset,DatasetFromFolder,DatasetFromFolderEval
from data.read_unpaired import DICMdataset, LIMEdataset, MEFdataset, NPEdataset, VVdataset
from torchvision.transforms import Compose, ToTensor, RandomCrop, RandomHorizontalFlip, RandomVerticalFlip

def transform1(size=256):
    return Compose([                    #有数据增强的预处理
        RandomCrop((size, size)),       #裁剪
        RandomHorizontalFlip(),         #水平翻转
        RandomVerticalFlip(),           #垂直翻转
        ToTensor(),                     #转为tensor格式并归一化
    ])

def transform2():                       #无数据增强的预处理
    return Compose([ToTensor()])

def get_lolv1_training_set(data_dir, randomcrop_size):       #获取lolv1训练数据集
    return LOLv1TrainDataset(data_dir, transform=transform1(randomcrop_size))

def get_lolv1_test_set(data_dir):        #获取lolv1训练数据集
    return LOLv1TestDataset(data_dir, transform=transform2())

def get_lolv2real_training_set(data_dir,randomcrop_size):        #获取lolv2训练数据集
    return LOLv2RealTrainDataset(data_dir, transform=transform1(randomcrop_size))

def get_lolv2real_test_set(data_dir):        #获取lolv2训练数据集
    return LOLv2RealTestDataset(data_dir, transform=transform2())

def get_lolv2syn_training_set(data_dir,randomcrop_size):        #获取lolv2训练数据集
    return LOLv2SynTrainDataset(data_dir, transform=transform1(randomcrop_size))

def get_lolv2syn_test_set(data_dir):        #获取lolv2训练数据集
    return LOLv2SynTestDataset(data_dir, transform=transform2())

def get_DICM_test_set(data_dir):
    return DICMdataset(data_dir, transform=transform2())

def get_LIME_test_set(data_dir):
    return LIMEdataset(data_dir, transform=transform2())

def get_MEF_test_set(data_dir):
    return MEFdataset(data_dir, transform=transform2())

def get_NPE_test_set(data_dir):
    return NPEdataset(data_dir, transform=transform2())

def get_VV_test_set(data_dir):
    return VVdataset(data_dir, transform=transform2())

def get_training_set(data_dir, randomcrop_size):       #获取lolv1训练数据集
    return DatasetFromFolder(data_dir, transform=transform1(randomcrop_size))

def get_test_set(data_dir):        #获取lolv1训练数据集
    return DatasetFromFolderEval(data_dir, transform=transform2())