"""SPANV2 by XiaomiMM (team 22, NTIRE 2026 Efficient Super-Resolution).

Adapted from models/team22_SPANV2_ESR.py in Amazingren/NTIRE2026_ESR.
Copyright (c) 2026 BinRen. MIT, see licenses/NTIRE2026_ESR-MIT.txt.
"""

import torch
from torch import nn
from traiNNer.utils.registry import ARCH_REGISTRY


class Conv3XC(nn.Module):
    """The challenge model uses the reparameterized 3×3 weights."""

    def __init__(self, in_channels, out_channels, bias):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=bias)

    def forward(self, x):
        return self.conv(x)


class SPABV2(nn.Module):
    def __init__(self, in_channels, feature_channels, bias):
        super().__init__()
        self.c1 = Conv3XC(in_channels, feature_channels, bias)
        self.c2 = Conv3XC(feature_channels, feature_channels, bias)
        self.c3 = Conv3XC(feature_channels, feature_channels, bias)
        self.act = nn.ReLU(inplace=True)
        self.guidance_map_conv = (
            nn.Conv2d(feature_channels, feature_channels, 1) if in_channels == feature_channels else None
        )

    def forward(self, x):
        f1 = self.act(self.c1(x))
        f2 = self.act(self.c2(f1))
        f3 = self.c3(f2)
        if self.guidance_map_conv is None:
            return self.act(f3)
        return (x + f3) * self.guidance_map_conv(f3)


class SPANV2_ESR(nn.Module):
    def __init__(self, scale, num_in_ch, num_out_ch, feature_channels, bias):
        super().__init__()
        self.block_1 = SPABV2(num_in_ch, feature_channels, bias)
        self.block_2 = SPABV2(feature_channels, feature_channels, bias)
        self.block_3 = SPABV2(feature_channels, feature_channels, bias)
        self.block_4 = SPABV2(feature_channels, feature_channels, bias)
        self.block_5 = SPABV2(feature_channels, feature_channels, bias)

        near_channels = num_in_ch * scale ** 2
        self.conv_near = nn.Conv2d(num_in_ch, near_channels, 3, padding=1, groups=num_in_ch, bias=False)
        with torch.no_grad():
            self.conv_near.weight.zero_()
            self.conv_near.weight[:, 0, 1, 1] = 1.0

        cat_channels = near_channels + feature_channels
        self.depthwise_conv = nn.Conv2d(cat_channels, cat_channels, 3, padding=1, groups=cat_channels, bias=bias)
        self.pointwise_conv = nn.Conv2d(cat_channels, num_out_ch * scale ** 2, 1, bias=bias)
        self.depth_to_space = nn.PixelShuffle(scale)
        # Training from scratch (USRS): the challenge release only ships reparameterized
        # inference weights, so the tail had no identity path at init and the output
        # started as noise (PSNR stuck near 9 dB). Start as a nearest-neighbour upscale:
        # the near channels pass straight through, the feature channels start at zero.
        # Loading any checkpoint overwrites this init, so pretrained weights are unchanged.
        if num_in_ch == num_out_ch:
            with torch.no_grad():
                self.depthwise_conv.weight[:near_channels].zero_()
                self.depthwise_conv.weight[:near_channels, 0, 1, 1] = 1.0
                if self.depthwise_conv.bias is not None:
                    self.depthwise_conv.bias[:near_channels].zero_()
                self.pointwise_conv.weight.zero_()
                for c in range(num_out_ch * scale ** 2):
                    self.pointwise_conv.weight[c, c, 0, 0] = 1.0
                if self.pointwise_conv.bias is not None:
                    self.pointwise_conv.bias.zero_()

    def forward(self, x):
        near = self.conv_near(x)
        features = self.block_1(x)
        features = self.block_2(features)
        features = self.block_3(features)
        features = self.block_4(features)
        features = self.block_5(features)
        combined = self.depthwise_conv(torch.cat((near, features), dim=1))
        return self.depth_to_space(self.pointwise_conv(combined))


@ARCH_REGISTRY.register()
def spanv2(scale: int = 2, *, feature_channels: int = 32, num_in_ch: int = 3,
           num_out_ch: int = 3, bias: bool = False):
    return SPANV2_ESR(scale, num_in_ch, num_out_ch, feature_channels, bias)


@ARCH_REGISTRY.register()
def spanv2_f48(scale: int = 2, *, feature_channels: int = 48, **kwargs):
    return spanv2(scale=scale, feature_channels=feature_channels, **kwargs)
