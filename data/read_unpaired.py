import os
import torch.utils.data as data
from PIL import Image

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".png", ".jpg", ".bmp", ".JPG", ".jpeg"])

def load_img(filepath):
    img = Image.open(filepath).convert('RGB')
    return img

class DICMdataset(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(DICMdataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.data_filenames = [os.path.join(self.data_dir, x) for x in os.listdir(self.data_dir) if is_image_file(x)]
        self.data_filenames.sort()

    def __getitem__(self, index):
        input = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
        return input, file

    def __len__(self):
        return len(self.data_filenames)

class LIMEdataset(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(LIMEdataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.data_filenames = [os.path.join(self.data_dir, x) for x in os.listdir(self.data_dir) if is_image_file(x)]
        self.data_filenames.sort()

    def __getitem__(self, index):
        input = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
        return input, file

    def __len__(self):
        return len(self.data_filenames)

class MEFdataset(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(MEFdataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.data_filenames = [os.path.join(self.data_dir, x) for x in os.listdir(self.data_dir) if is_image_file(x)]
        self.data_filenames.sort()

    def __getitem__(self, index):
        input = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
        return input, file

    def __len__(self):
        return len(self.data_filenames)

class NPEdataset(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(NPEdataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.data_filenames = [os.path.join(self.data_dir, x) for x in os.listdir(self.data_dir) if is_image_file(x)]
        self.data_filenames.sort()

    def __getitem__(self, index):
        input = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
        return input, file

    def __len__(self):
        return len(self.data_filenames)

class VVdataset(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(VVdataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.data_filenames = [os.path.join(self.data_dir, x) for x in os.listdir(self.data_dir) if is_image_file(x)]
        self.data_filenames.sort()

    def __getitem__(self, index):
        input = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            input = self.transform(input)
        return input, file

    def __len__(self):
        return len(self.data_filenames)