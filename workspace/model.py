import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights



class CSRNet(nn.Module):
    def __init__(self, load_weights=False):
        super(CSRNet, self).__init__()

        self.frontend_feat = [64, 64, 'M', 128, 128, 'M',
                              256, 256, 256, 'M',
                              512, 512, 512]
        self.backend_feat = [512, 512, 512, 256, 128, 64]

        self.frontend = make_layers(self.frontend_feat)
        self.backend = make_layers(
            self.backend_feat, in_channels=512, dilation=True
        )
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if not load_weights:
            self._initialize_weights()

            # ✅ Load VGG16 weights safely
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
            vgg_features = list(vgg.features.children())
            frontend_layers = list(self.frontend.children())

            for l1, l2 in zip(frontend_layers, vgg_features):
                if isinstance(l1, nn.Conv2d):
                    l1.weight.data = l2.weight.data.clone()
                    l1.bias.data = l2.bias.data.clone()

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    d_rate = 2 if dilation else 1
    layers = []

    for v in cfg:
        if v == 'M':
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv2d = nn.Conv2d(
                in_channels, v, kernel_size=3,
                padding=d_rate, dilation=d_rate
            )
            if batch_norm:
                layers.extend([conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, nn.ReLU(inplace=True)])
            in_channels = v

    return nn.Sequential(*layers)
