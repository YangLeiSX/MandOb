#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in

# Trird-Party
import torch
import torch.nn as nn
# Self-Defined
from models.model_utils import init_weights, Swish

def conv3x3(in_planes, out_planes, stride=1):
    """ 3x3 Conv2d """
    return nn.Conv2d(
        in_planes, out_planes,
        kernel_size=3, stride=stride,
        padding=1, bias=False
    )

def conv1x1(in_planes, out_planes, stride=1):
    """ 1x1 Conv2d (pointwise conv) """
    return nn.Conv2d(in_planes, out_planes, kernel_size=1)

class BasicBlock(nn.Module):
    """
    BasicBlock for ResNet

    Args:
        in_channels: 输入通道
        out_channels: 输出通道
        stride=1: 下采样步长
        downsample: 下采样模块
        with_se: 使用SE合并通道
    """
    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        downsample=None,
        with_se=False
    ):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = Swish()
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride
        self.with_se = with_se

        if self.with_se:
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.conv3 = conv1x1(out_channels, out_channels // 16)
            self.conv4 = conv1x1(out_channels // 16, out_channels)

    def forward(self, inputs):
        """ forward """
        residual = inputs
        out = self.conv1(inputs)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(inputs)

        if self.with_se:
            weights = self.gap(out)
            weights = self.conv3(weights)
            weights = self.relu(weights)
            weights = self.conv4(weights).sigmoid()

            out = out * weights

        out = out + residual

        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """ ResNet """
    def __init__(self, block, layers, with_se=False):
        super().__init__()

        self.in_channels = 64
        self.with_se = with_se

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.final_bn = nn.BatchNorm1d(512)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None

        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.in_channels,
                out_channels,
                stride,
                downsample,
                with_se=self.with_se
            )
        )

        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    with_se=self.with_se
                )
            )

        return nn.Sequential(*layers)

    def forward(self, inputs):
        """ forward """
        inputs = self.layer1(inputs)
        inputs = self.layer2(inputs)
        inputs = self.layer3(inputs)
        inputs = self.layer4(inputs) # (bs*frames, 512, 2, 4)

        inputs = self.avgpool(inputs)

        inputs = inputs.view(inputs.shape[0], -1)
        inputs = self.final_bn(inputs)

        return inputs

import os
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_MODEL_DIR)
visual_frontend_path = os.path.join(_APP_DIR, 'pretrained', 'lrw_visual.pth')

class VideoCNN(nn.Module):
    """
    VideoCNN, 视频前端,包含3D+2DResNet
    """
    def __init__(self, d_model=512, with_se=False, gray_input=False):
        super().__init__()
        input_dim = 1 if gray_input else 3
        # frontend3D
        self.front_3d = nn.Sequential(
            nn.Conv3d(input_dim, 64,
                      kernel_size=(5, 7, 7),
                      stride=(1, 2, 2),
                      padding=(2, 3, 3),
                      bias=False
            ),
            nn.BatchNorm3d(64),
            Swish(),
            nn.MaxPool3d(kernel_size=(1, 3, 3),
                         stride=(1, 2, 2),
                         padding=(0, 1, 1)
            ),
        )

        # resnet
        self.resnet18 = ResNet(
            BasicBlock,
            [2, 2, 2, 2],
            with_se=with_se
        )
        self.dropout = nn.Dropout(p=0.5)

        self.adjust_channels = nn.Linear(512, d_model)
        self.d_model = d_model

        self.apply(init_weights)

        state_dict = torch.load(visual_frontend_path, map_location='cpu')
        self.load_state_dict(state_dict)
        print(f"Load pretrained visual frontend from {visual_frontend_path}")

    def visual_frontend_forward(self, inputs):
        """ visual_frontend_forward """
        bsz, frames = inputs.shape[0], inputs.shape[2]

        # b, c, t, h, w
        inputs = self.front_3d(inputs)

        # b, t, c, h, w
        inputs = inputs.transpose(1, 2).contiguous()
        n_c, n_h, n_w = inputs.shape[2:]
        # b * t, c, h, w
        inputs = inputs.view(bsz*frames, n_c, n_h, n_w)

        # b * t, c
        inputs = self.resnet18(inputs)
        inputs = self.dropout(inputs)

        return inputs

    def forward(self, inputs):
        """
        forward

        Args:
            inputs: (batch_size, channel, frames, H, W)
        """
        bsz, frames = inputs.shape[0], inputs.shape[2]

        inputs = self.visual_frontend_forward(inputs)

        # b, t, c
        inputs = inputs.view(bsz, frames, 512)
        inputs = self.adjust_channels(inputs)

        return inputs
