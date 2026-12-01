# models.py - the EfficientNet U-Net (EfficientNet-B0 encoder, residual U-Net decoder, deep supervision) and the two
# baselines it is compared with, U-Net and U^2-Net. Every model returns a list of logits at the input size with the
# final output first, so that the loss can be applied to all of them while prediction uses only the first one.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

from u2net import U2NET


def cbr(in_c, out_c):
    """3x3 convolution, batch normalisation, ReLU"""
    return nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    """two Conv-BN-ReLU sequences, their output added to the input (thesis, Figure 2.2)"""
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(cbr(c, c), cbr(c, c))

    def forward(self, x):
        return x + self.body(x)


class DecoderBlock(nn.Module):
    """a decoder level (2 to 5), which concatenates the upsampled deeper features with the encoder's, then applies one
    Conv-BN-ReLU and two residual blocks"""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.body = nn.Sequential(cbr(in_c, out_c), ResBlock(out_c), ResBlock(out_c))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
        return self.body(torch.cat([x, skip], 1))


class EffUNet(nn.Module):
    """The EfficientNet U-Net (thesis, Figure 2.5). It has six levels. Level 1 is the input resolution, and levels 2 to 6
    are the EfficientNet-B0 features at 1/2, 1/4, 1/8, 1/16 and 1/32 of it. The decoder goes from level 6 back to level 1 with nearest-neighbour
    upsampling; levels 2 to 5 each give a deep-supervision output (1x1 convolution, upsampled to the input size)."""
    SKIPS = (1, 2, 3, 5, 7)          # efficientnet_b0().features blocks whose outputs are levels 2 to 6
    ENC_C = (16, 24, 40, 112, 320)   # their channels
    DEC_C = (32, 64, 128, 256)       # decoder channels of levels 2 to 5
    TOP_C = 16                       # level 1

    def __init__(self):
        super().__init__()
        self.encoder = efficientnet_b0(weights=None).features[:8]
        c2, c3, c4, c5, c6 = self.ENC_C
        d2, d3, d4, d5 = self.DEC_C
        self.dec5 = DecoderBlock(c6 + c5, d5)
        self.dec4 = DecoderBlock(d5 + c4, d4)
        self.dec3 = DecoderBlock(d4 + c3, d3)
        self.dec2 = DecoderBlock(d3 + c2, d2)
        self.top = nn.Sequential(cbr(3, self.TOP_C), cbr(self.TOP_C, self.TOP_C))
        self.dec1 = DecoderBlock(d2 + self.TOP_C, self.TOP_C)
        self.out = nn.Conv2d(self.TOP_C, 1, 1)
        self.side = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in (d2, d3, d4, d5))

    def load_encoder(self, state_dict):
        """ImageNet weights of torchvision's efficientnet_b0().features (blocks 0 to 7 are used)"""
        own = self.encoder.state_dict()
        self.encoder.load_state_dict({k: v for k, v in state_dict.items() if k in own}, strict=True)

    def forward(self, x):
        size, feats, h = x.shape[2:], [], x
        for i, block in enumerate(self.encoder):
            h = block(h)
            if i in self.SKIPS:
                feats.append(h)
        e2, e3, e4, e5, e6 = feats
        d5 = self.dec5(e6, e5)
        d4 = self.dec4(d5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, self.top(x))
        sides = [F.interpolate(s(d), size=size, mode="bilinear", align_corners=False)
                 for s, d in zip(self.side, (d2, d3, d4, d5))]
        return [self.out(d1)] + sides


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015) with batch normalisation and same-size convolutions"""
    def __init__(self, base=64):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.down = nn.ModuleList([nn.Sequential(cbr(3, c[0]), cbr(c[0], c[0]))] +
                                  [nn.Sequential(cbr(c[i - 1], c[i]), cbr(c[i], c[i])) for i in range(1, 5)])
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[i], c[i - 1], 2, stride=2) for i in range(4, 0, -1))
        self.dec = nn.ModuleList(nn.Sequential(cbr(2 * c[i - 1], c[i - 1]), cbr(c[i - 1], c[i - 1]))
                                 for i in range(4, 0, -1))
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            s = skips.pop()
            x = up(x)
            if x.shape[2:] != s.shape[2:]:
                x = F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return [self.out(x)]


class U2Net(nn.Module):
    """U^2-Net (Qin et al., 2020), returning the fused output first, then its six side outputs"""
    def __init__(self):
        super().__init__()
        self.net = U2NET(3, 1)

    def forward(self, x):
        return list(self.net(x))


MODELS = {"effunet": EffUNet, "unet": UNet, "u2net": U2Net}


def build_model(name):
    return MODELS[name]()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
