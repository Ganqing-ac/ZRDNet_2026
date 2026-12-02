import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)

class EnhancedUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4):
        super(EnhancedUNet, self).__init__()      
        # Encoder
        self.down1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(64, 128)      
        
        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = DoubleConv(128 + 64, 64)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = DoubleConv(64 + 32, 32)        
        
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        conv1 = self.down1(x)
        x_pool1 = self.pool1(conv1)
        conv2 = self.down2(x_pool1)
        x_pool2 = self.pool2(conv2)
        conv3 = self.down3(x_pool2)        
        
        x = self.up1(conv3)
        x = torch.cat([x, conv2], dim=1)
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.conv_up2(x)
        
        out = self.out_conv(x)
        return out



class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.unet = EnhancedUNet(in_channels=3, out_channels=4)

    def forward(self, x):
        features = self.unet(x)
        R = torch.sigmoid(features[:, :3, :, :])
        alpha_map = torch.sigmoid(features[:, 3:4, :, :]) * 2.9 + 0.1
        L_init, _ = torch.max(x, dim=1, keepdim=True)
        L_enhance = torch.pow(L_init + 1e-3, alpha_map)
        output = torch.clamp(R * L_enhance, 0.0, 1.0)

        return R, L_init, L_enhance, output

    def name(self):
        return "ZRDNet"