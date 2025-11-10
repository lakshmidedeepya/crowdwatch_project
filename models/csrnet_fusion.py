import torch
import torch.nn as nn
import torchvision.models as models

class CSRNet_Fusion(nn.Module):
    """
    Enhanced CSRNet model supporting multi-channel input (RGB + HOG + LBP + etc.)
    """
    def __init__(self, in_channels=3, pretrained=True):
        super(CSRNet_Fusion, self).__init__()
        
        # Load pretrained VGG16 features
        vgg = models.vgg16(pretrained=pretrained)
        frontend_features = list(vgg.features.children())[:23]  # up to relu4_3
        
        # Modify the first conv layer if using >3 input channels
        if in_channels != 3:
            old_conv = frontend_features[0]
            new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
            
            # Initialize first 3 channels with pretrained weights, extra with mean of them
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight
                if in_channels > 3:
                    extra_channels = in_channels - 3
                    mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:, 3:, :, :] = mean_weight.repeat(1, extra_channels, 1, 1)
                new_conv.bias = old_conv.bias
            
            frontend_features[0] = new_conv

        self.frontend = nn.Sequential(*frontend_features)
        
        # Backend (dilated convolution layers)
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )
        
        # Output density map
        self.output_layer = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x
