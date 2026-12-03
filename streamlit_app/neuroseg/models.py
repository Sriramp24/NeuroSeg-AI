"""The three architectures from the NeuroSeg AI notebook.

The layer definitions must stay identical to the notebook, otherwise the
saved .pth weights will not load.
"""
import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class BasicCNN3D(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, base=16):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock3D(in_channels, base),
            ConvBlock3D(base, base * 2),
            ConvBlock3D(base * 2, base * 2),
            ConvBlock3D(base * 2, base),
        )
        self.head = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        return self.head(self.features(x))


class DoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(ConvBlock3D(in_ch, out_ch), ConvBlock3D(out_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, base=16):
        super().__init__()
        self.enc1 = DoubleConv3D(in_channels, base)
        self.enc2 = DoubleConv3D(base, base * 2)
        self.enc3 = DoubleConv3D(base * 2, base * 4)
        self.bottleneck = DoubleConv3D(base * 4, base * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv3D(base * 8, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv3D(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv3D(base * 2, base)
        self.head = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class SigmoidAttention3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv3d(channels, max(channels // 2, 1), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(max(channels // 2, 1), 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x + x * self.attn(x)


class AttentionCNN3D(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, base=16):
        super().__init__()
        self.block1 = ConvBlock3D(in_channels, base)
        self.att1 = SigmoidAttention3D(base)
        self.block2 = ConvBlock3D(base, base * 2)
        self.att2 = SigmoidAttention3D(base * 2)
        self.block3 = ConvBlock3D(base * 2, base * 2)
        self.att3 = SigmoidAttention3D(base * 2)
        self.block4 = ConvBlock3D(base * 2, base)
        self.att4 = SigmoidAttention3D(base)
        self.head = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.att1(self.block1(x))
        x = self.att2(self.block2(x))
        x = self.att3(self.block3(x))
        x = self.att4(self.block4(x))
        return self.head(x)


class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBlock3D(in_ch, out_ch)
        self.conv2 = nn.Sequential(nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False), nn.BatchNorm3d(out_ch))
        self.shortcut = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class AttentionGate3D(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv3d(gate_ch, inter_ch, kernel_size=1, bias=False), nn.BatchNorm3d(inter_ch))
        self.wx = nn.Sequential(nn.Conv3d(skip_ch, inter_ch, kernel_size=1, bias=False), nn.BatchNorm3d(inter_ch))
        self.psi = nn.Sequential(nn.Conv3d(inter_ch, 1, kernel_size=1), nn.BatchNorm3d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        return skip * self.psi(self.relu(self.wg(gate) + self.wx(skip)))


class AttResUNet3D(nn.Module):
    def __init__(self, in_channels=4, num_classes=4, base=16):
        super().__init__()
        self.enc1 = ResBlock3D(in_channels, base)
        self.enc2 = ResBlock3D(base, base * 2)
        self.enc3 = ResBlock3D(base * 2, base * 4)
        self.bottleneck = ResBlock3D(base * 4, base * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate3D(base * 4, base * 4, base * 2)
        self.dec3 = ResBlock3D(base * 8, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate3D(base * 2, base * 2, base)
        self.dec2 = ResBlock3D(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, kernel_size=2, stride=2)
        self.att1 = AttentionGate3D(base, base, base // 2)
        self.dec1 = ResBlock3D(base * 2, base)
        self.head = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, self.att3(u3, e3)], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self.att2(u2, e2)], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self.att1(u1, e1)], dim=1))
        return self.head(d1)


MODEL_REGISTRY = {
    'Attention ResU-Net 3D': {
        'cls': AttResUNet3D,
        'file': 'attresunet3d.pth',
        'blurb': 'U-Net with residual blocks and attention-gated skip connections. Our strongest design.',
    },
    '3D U-Net': {
        'cls': UNet3D,
        'file': 'unet3d.pth',
        'blurb': 'Encoder-decoder with skip connections. The standard choice for medical volumes.',
    },
    'Attention 3D CNN': {
        'cls': AttentionCNN3D,
        'file': 'attention_cnn3d.pth',
        'blurb': 'Plain 3D CNN with sigmoid attention gates that boost tumor-like regions.',
    },
    'Basic 3D CNN': {
        'cls': BasicCNN3D,
        'file': 'basic_cnn3d.pth',
        'blurb': 'Simple stack of 3D convolutions. Used as the baseline.',
    },
}
