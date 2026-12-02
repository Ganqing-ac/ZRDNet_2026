import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
  
class ReconstructionLoss(nn.Module):
    """
    重建损失 (Reconstruction Loss)
    """
    def __init__(self):
        super(ReconstructionLoss, self).__init__()

    def forward(self, I_low, R, L):
        """
        I: 原始低光照图像 [B, 3, H, W]
        R: 提取出的结构图/反射图 [B, 3, H, W]
        L_expanded: 扩展为三通道的光照图 [B, 3, H, W]
        """
        I_reconstructed = R * L
        loss_recon = F.l1_loss(I_reconstructed, I_low)
        return loss_recon

class L_control(nn.Module):
    '''
    改进后的光照控制损失 (Improved Illumination Control Loss)
    '''
    def __init__(self, patch_size, gamma, mean_val=0.6):
        super(L_control, self).__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.gamma = gamma
        self.mean_val = mean_val

    def forward(self, L, I_low):
        I_low_gray = torch.mean(I_low, dim=1, keepdim=True)

        mean_I_patch = self.pool(I_low_gray)

        mean_I_global = torch.mean(I_low_gray, dim=[1, 2, 3], keepdim=True)

        diff_map = mean_I_patch - mean_I_global

        ideal_map = diff_map * self.gamma + self.mean_val

        L_gray = torch.mean(L, dim=1, keepdim=True)
        mean_L_patch = self.pool(L_gray)

        loss = torch.mean(torch.pow(mean_L_patch - ideal_map, 2))
        
        return loss

class PerceptualLoss(nn.Module):
    def __init__(self, 
                 layers_weights: dict = None,
                 device: torch.device = None):
        super(PerceptualLoss, self).__init__()
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        if layers_weights is None:
            layers_weights = {
                'relu1_2': 0.1,  
                'relu2_2': 0.2,  
                'relu3_3': 0.4,   
                'relu4_3': 0.8   
            }
        self.layers_weights = layers_weights
        
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        vgg.eval()

        for param in vgg.parameters():
            param.requires_grad = False
        
        self.feature_layers = self._build_feature_extractor(vgg)
        self.feature_layers = nn.ModuleDict(self.feature_layers).to(self.device)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
    def _build_feature_extractor(self, vgg_features):
        layers = {}
        target_layers = list(self.layers_weights.keys())  
        current_output = None
        tmp_modules = []
        relu_counter = 0
        current_relu_name = None
        
        for i, module in enumerate(vgg_features):
            if isinstance(module, nn.Conv2d):
                tmp_modules.append(module)
            elif isinstance(module, nn.ReLU):
                relu_counter += 1
                pass
        
        target_indices = {
            'relu1_2': 4,
            'relu2_2': 9,
            'relu3_3': 16,
            'relu4_3': 23
        }
        
        for name, idx in target_indices.items():
            if name in self.layers_weights:
                layers[name] = nn.Sequential(*list(vgg_features[:idx+1]))
        
        return layers
    
    def _normalize(self, x):
        if x.min() < 0:
            x = (x + 1) / 2.0
        x = (x - self.mean) / self.std
        return x

    def _extract_features(self, x):
        features = {}
        input = self._normalize(x)
        
        for name, layer in self.feature_layers.items():
            features[name] = layer(input)
        return features

    def forward(self, img_low, output):
        feat_low = self._extract_features(img_low)
        feat_output = self._extract_features(output)
        
        total_loss = 0.0
        for name in self.layers_weights.keys():
            if name in feat_low and name in feat_output:
                loss = F.l1_loss(feat_output[name], feat_low[name])
                total_loss += self.layers_weights[name] * loss
                
        return total_loss