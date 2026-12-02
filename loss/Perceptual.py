import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

class PerceptualLoss(nn.Module):
    """
    VGG-16内容保真损失（Perceptual Content Fidelity Loss）
    用于无监督低光增强，约束增强图保留原始图像的高层语义与纹理结构
    """
    def __init__(self, 
                 layers_weights: dict = None,
                 device: torch.device = None):
        """
        Args:
            layers_weights (dict): 指定提取的VGG层及其对应权重，例如：
                {'relu1_2': 0.1, 'relu2_2': 0.2, 'relu3_3': 0.4, 'relu4_3': 0.8}
                默认按此配置，深层权重大以强调整体结构。
            device (torch.device): 模型存放设备，若为None则自动检测。
        """
        super(PerceptualLoss, self).__init__()
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # 默认层权重
        if layers_weights is None:
            layers_weights = {
                'relu1_2': 0.1,   # 保留极细纹理边缘
                'relu2_2': 0.2,   # 保留局部形状
                'relu3_3': 0.4,   # 保留中级语义（物体部件）
                'relu4_3': 0.8    # 保留高级语义（全局布局）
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
        """遍历VGG的Sequential，截取到所需最深层的所有子模块"""
        layers = {}
        target_layers = list(self.layers_weights.keys())  # 如 ['relu1_2', 'relu2_2', ...]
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
        """将输入从[0,1]或[-1,1]归一化为ImageNet分布"""
        if x.min() < 0:
            x = (x + 1) / 2.0
        x = (x - self.mean) / self.std
        return x

    def _extract_features(self, x):
        """提取指定层的特征图"""
        features = {}
        input = self._normalize(x)
        
        for name, layer in self.feature_layers.items():
            features[name] = layer(input)
        return features

    def forward(self, img_low, output):
        # 计算感知损失
        feat_low = self._extract_features(img_low)
        feat_output = self._extract_features(output)
        
        # 计算加权L1损失
        total_loss = 0.0
        for name in self.layers_weights.keys():
            if name in feat_low and name in feat_output:
                # L1距离（比L2更锐利，保留高频）
                loss = F.l1_loss(feat_output[name], feat_low[name])
                total_loss += self.layers_weights[name] * loss
                
        return total_loss
    
if __name__ == "__main__":
    # 测试感知损失模块
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    perceptual_loss = PerceptualLoss(device=device).to(device)
    
    # 创建两个随机图像张量，模拟低光图像和增强输出
    img_low = torch.rand(1, 3, 256, 256).to(device)  # 模拟低光图像
    output = torch.rand(1, 3, 256, 256).to(device)   # 模拟增强输出
    
    loss_value = perceptual_loss(img_low, output)
    print(f"Perceptual Loss: {loss_value.item():.6f}")