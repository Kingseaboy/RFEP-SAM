# -*- coding: utf-8 -*-
"""
The implementation is borrowed from: https://github.com/HiLab-git/PyMIC
"""
from __future__ import division, print_function

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.uniform import Uniform
from timm.models.layers import DropPath, Mlp
from .bilateral_couple import ConvTransBlock

class ConvBlock(nn.Module):
    """two convolution layers with batch norm and leaky relu"""

    def __init__(self, in_channels, out_channels, dropout_p):
        super(ConvBlock, self).__init__()
        self.conv_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(dropout_p),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.conv_conv(x)


class DownBlock(nn.Module):
    """Downsampling followed by ConvBlock"""

    def __init__(self, in_channels, out_channels, dropout_p):
        super(DownBlock, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels, dropout_p)

        )

    def forward(self, x):
        return self.maxpool_conv(x)


class UpBlock(nn.Module):
    """Upssampling followed by ConvBlock"""

    def __init__(self, in_channels1, in_channels2, out_channels, dropout_p,
                 bilinear=True):
        super(UpBlock, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv1x1 = nn.Conv2d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels1, in_channels2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels2 * 2, out_channels, dropout_p)

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = self.conv1x1(x1)
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

#
class Encoder(nn.Module):
    def __init__(self, params):
        super(Encoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        self.dropout = self.params['dropout']
        assert (len(self.ft_chns) == 5)
        self.in_conv = ConvBlock(
            self.in_chns, self.ft_chns[0], self.dropout[0])
        self.down1 = DownBlock(
            self.ft_chns[0], self.ft_chns[1], self.dropout[1])
        self.down2 = DownBlock(
            self.ft_chns[1], self.ft_chns[2], self.dropout[2])
        self.down3 = DownBlock(
            self.ft_chns[2], self.ft_chns[3], self.dropout[3])
        self.down4 = DownBlock(
            self.ft_chns[3], self.ft_chns[4], self.dropout[4])

    def forward(self, x):
        x0 = self.in_conv(x) # 不改大小，只改维度
        x1 = self.down1(x0)  # 大小除以2  维度改成
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        return [x0, x1, x2, x3, x4]

class Feature_Fusion(nn.Module):
    def __init__(
        self,
        dim,
        reduction=12,
        drop_path=0.3,
        ffn_type: str = "mlp",
        expand_ratio=4.0,
    ):
        super().__init__()
        # 空间注意力: BatchNorm2d + Conv2d
        self.fc_spatial = nn.Sequential(
            nn.BatchNorm2d(dim),                 # B,C,H,W
            nn.Conv2d(dim, 1, kernel_size=1, bias=False)  # B,C,H,W -> B,1,H,W
        )

        # 通道注意力: 全局池化 + MLP
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # HxW -> 1x1
        self.fc_channel = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.LayerNorm(dim // reduction),
            nn.Linear(dim // reduction, dim, bias=False),
        )

        # FFN
        if ffn_type == "mlp":
            self.ffn_norm = nn.LayerNorm(dim)
            self.ffn = Mlp(dim, int(expand_ratio * dim), dim)

        self.sigmoid = nn.Sigmoid()
        self.ffn_type = ffn_type
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x_cnn,x_tf):
        # x_tf, x_cnn: B,C,H,W
        B, C, H, W = x_cnn.shape

        # 空间注意力
        x_spatial_mask = self.fc_spatial(x_cnn)  # B,1,H,W

        # 通道注意力
        x_channel = self.avg_pool(x_tf).view(B, C)        # B,C
        x_channel_mask = self.fc_channel(x_channel).view(B, C, 1, 1)  # B,C,1,1

        # 融合
        x_mask = self.sigmoid(x_spatial_mask + x_channel_mask)  # B,C,H,W
        x_cnn = x_cnn * x_mask
        x_tf = x_tf * (1 - x_mask)  
        out = x_cnn + x_tf         # B,C,H,W
        
        # FFN
        if self.ffn_type == "mlp":
            out_norm = self.ffn_norm(out.permute(0,2,3,1))  # B,H,W,C
            out_ffn = self.ffn(out_norm).permute(0,3,1,2)   # B,C,H,W
            out = out + self.drop_path(out_ffn)

        return out, x_cnn, x_tf

class Decoder(nn.Module):
    def __init__(self, params):
        super(Decoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        assert (len(self.ft_chns) == 5)

        self.up1 = UpBlock(
            self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], dropout_p=0.0)
        self.up2 = UpBlock(
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up3 = UpBlock(
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up4 = UpBlock(
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.out_conv = nn.Conv2d(self.ft_chns[0], self.n_class,
                                  kernel_size=3, padding=1)

    def forward(self, feature):
        x0 = feature[0]
        x1 = feature[1]
        x2 = feature[2]
        x3 = feature[3]
        x4 = feature[4]

        x = self.up1(x4, x3) # x4反转置卷积然后和x3拼起来
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        output = self.out_conv(x)
        return output

class BilaU_Decoder(nn.Module):
    def __init__(self, params):
        super(BilaU_Decoder, self).__init__()
        self.params = params
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        assert (len(self.ft_chns) == 5)

        # self.trans_fuse = nn.Conv2d(256 + self.ft_chns[4], self.ft_chns[4], kernel_size=1)
        self.bila_couple_block=ConvTransBlock()
        self.trans_fuse = Feature_Fusion(dim = 256)
        
        self.up1 = UpBlock(
            self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], dropout_p=0.0)
        self.up2 = UpBlock(
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up3 = UpBlock(
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up4 = UpBlock(
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.out_conv = nn.Conv2d(self.ft_chns[0], self.n_class,
                                  kernel_size=3, padding=1)

    def forward(self, cnn_features,trans_feature):
        x0, x1, x2, x3, x4 = cnn_features
        x4, trans_feature = self.bila_couple_block(x4,trans_feature)  # 双向融合
        out, x_cnn, x_tf = self.trans_fuse(x4,trans_feature) # 注意力融合
        # x4 = self.trans_fuse(torch.cat([x4, trans_feature], dim=1)) 
        x = self.up1(x4, x3) # x4反转置卷积然后和x3拼起来
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        output = self.out_conv(x)
        return output,x_cnn, x_tf
    
class TransU_Decoder(nn.Module):
    def __init__(self, params):
        super(TransU_Decoder, self).__init__()
        self.params = params
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        assert (len(self.ft_chns) == 5)

        # self.trans_fuse = nn.Conv2d(256 + self.ft_chns[4], self.ft_chns[4], kernel_size=1)
        self.bila_couple_block=ConvTransBlock()
        self.trans_fuse = Feature_Fusion(dim = 256)
        
        self.up1 = UpBlock(
            self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], dropout_p=0.0)
        self.up2 = UpBlock(
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up3 = UpBlock(
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up4 = UpBlock(
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.out_conv = nn.Conv2d(self.ft_chns[0], self.n_class,
                                  kernel_size=3, padding=1)

    def forward(self, cnn_features,trans_feature):
        x0, x1, x2, x3, x4 = cnn_features
        x4, trans_feature = self.bila_couple_block(x4,trans_feature)  # 双向融合
        x4 = self.trans_fuse(x4,trans_feature) # 注意力融合
        # x4 = self.trans_fuse(torch.cat([x4, trans_feature], dim=1)) 
        x = self.up1(x4, x3) # x4反转置卷积然后和x3拼起来
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        output = self.out_conv(x)
        return output


def Dropout(x, p=0.5):
    x = torch.nn.functional.dropout2d(x, p)
    return x


def FeatureDropout(x):
    attention = torch.mean(x, dim=1, keepdim=True)
    max_val, _ = torch.max(attention.view(
        x.size(0), -1), dim=1, keepdim=True)
    threshold = max_val * np.random.uniform(0.7, 0.9)
    threshold = threshold.view(x.size(0), 1, 1, 1).expand_as(attention)
    drop_mask = (attention < threshold).float()
    x = x.mul(drop_mask)
    return x


class FeatureNoise(nn.Module):
    def __init__(self, uniform_range=0.3):
        super(FeatureNoise, self).__init__()
        self.uni_dist = Uniform(-uniform_range, uniform_range)

    def feature_based_noise(self, x):
        noise_vector = self.uni_dist.sample(
            x.shape[1:]).to(x.device).unsqueeze(0)
        x_noise = x.mul(noise_vector) + x
        return x_noise

    def forward(self, x):
        x = self.feature_based_noise(x)
        return x


class UNet(nn.Module):
    # 只是Unet,只是输出unet的结果
    def __init__(self, in_chns, class_num):
        super(UNet, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = Decoder(params)

    def forward(self, x):
        feature = self.encoder(x)
        output = self.decoder(feature)
        return output
    
class TransUNet(nn.Module):
    '''
    CPA-SAM-Unet 里的模块 做了 双向融合 和 SC注意力
    '''
    def __init__(self, in_chns, class_num):
        
        super(TransUNet, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = TransU_Decoder(params)

    def forward(self, x,trans_feature):
        cnn_features = self.encoder(x)
        output = self.decoder(cnn_features,trans_feature)
        return output

class UNet_SEattention(nn.Module):
    # 返回Unet结果 返回中间层SEattention的结果
    def __init__(self, in_chns, class_num):
        super(UNet_SEattention, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = BilaU_Decoder(params)


    def forward(self, x,x_tran):
        x_features = self.encoder(x)
        output, spatial_features,channel_features = self.decoder(x_features,x_tran)
        return output, spatial_features,channel_features
