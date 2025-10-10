import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List
import torch.distributed as dist
from torch import Tensor
from mmengine.model import BaseModule
from mmdet3d.registry import MODELS, TASK_UTILS
import os
from timm.models.layers import DropPath


class ConditionalPositionEncoding(nn.Module):
    """
    Implementation of conditional positional encoding. For more details refer to paper: 
    `Conditional Positional Encodings for Vision Transformers <https://arxiv.org/pdf/2102.10882.pdf>`_
    """
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.pe = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            bias=True,
            groups=in_channels
        )

    def forward(self, x):
        x = self.pe(x) + x
        return x



class DynamicMRConv4d(nn.Module):
    def __init__(self, in_channels, out_channels, K):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Conv2d(in_channels*2, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.K = K
        self.mean = 0
        self.std = 0
        
    def forward(self, x):
        B, C, H, W = x.shape
        x_j = x - x

        # get an estimate of the mean distance by computing the distance of points b/w quadrants. This is for efficiency to minimize computations.
        x_rolled = torch.cat([x[:, :, -H//2:, :], x[:, :, :-H//2, :]], dim=2)
        x_rolled = torch.cat([x_rolled[:, :, :, -W//2:], x_rolled[:, :, :, :-W//2]], dim=3)

        # Norm, Euclidean Distance
        norm = torch.norm((x - x_rolled), p=1, dim=1, keepdim=True)

        self.mean = torch.mean(norm, dim=[2,3], keepdim=True)
        self.std = torch.std(norm, dim=[2,3], keepdim=True)

        for i in range(0, H, self.K):
            x_rolled = torch.cat([x[:, :, -i:, :], x[:, :, :-i, :]], dim=2)

            dist = torch.norm((x - x_rolled), p=1, dim=1, keepdim=True)

            # Got 83.86%
            mask = torch.where(dist < self.mean - self.std, 1, 0)

            x_rolled_and_masked = (x_rolled - x) * mask
            x_j = torch.max(x_j, x_rolled_and_masked)

        for j in range(0, W, self.K):
            x_rolled = torch.cat([x[:, :, :, -j:], x[:, :, :, :-j]], dim=3)

            dist = torch.norm((x - x_rolled), p=1, dim=1, keepdim=True)

            mask = torch.where(dist < self.mean - self.std, 1, 0)

            x_rolled_and_masked = (x_rolled - x) * mask
            x_j = torch.max(x_j, x_rolled_and_masked)
                 
        x = torch.cat([x, x_j], dim=1)
        return self.nn(x)


class DynamicGatingGraphFusion(nn.Module):
    def __init__(self, feature_dim, K, text_dim=768):
        super().__init__()
        self.fc    = nn.Linear(text_dim, feature_dim)
        self.cpe = ConditionalPositionEncoding(feature_dim, kernel_size=7)
        self.beta  = nn.Parameter(torch.zeros((1, feature_dim, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, feature_dim, 1, 1)), requires_grad=True)
        self.grapher = DynamicMRConv4d(in_channels=feature_dim, out_channels=feature_dim, K=K)

    def forward(self, x, text_embedding):
        gating_factors = torch.sigmoid(self.fc(text_embedding))
        gating_factors = gating_factors.unsqueeze(-1).unsqueeze(-1)

        f = x
        f = f * gating_factors          # 2) (soft) feature routing based on text

        x = self.cpe(x)
        x = self.grapher(x)
        
        f = f + x
        return f


@MODELS.register_module()
class ThreeStageDGGF(nn.Module):
    def __init__(self, text_dim, feature_dim_list, dropout=0.001):
        super().__init__()
        self.text_dim = text_dim
        self.feature_dim_list = feature_dim_list

        self.mhca_s3 = DynamicGatingGraphFusion(feature_dim=feature_dim_list[0], K=8, text_dim=text_dim)
        self.mhca_s4 = DynamicGatingGraphFusion(feature_dim=feature_dim_list[1], K=4, text_dim=text_dim)
        self.mhca_s5 = DynamicGatingGraphFusion(feature_dim=feature_dim_list[2], K=2, text_dim=text_dim)

    def forward(self, pts_feats, text_feat):
        pts_fusion = (self.mhca_s3(pts_feats[0], text_feat), self.mhca_s4(pts_feats[1], text_feat), self.mhca_s5(pts_feats[2], text_feat))
        
        return pts_fusion