"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DINOv3 (https://github.com/facebookresearch/dinov3)

Copyright (c) Meta Platforms, Inc. and affiliates.

This software may be used and distributed in accordance with
the terms of the DINOv3 License Agreement.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import time

from functools import partial
# from .vit_tiny import VisionTransformer
from .dinov3 import DinoVisionTransformer
import config as cfg_extra


class SpatialPriorModulev2(nn.Module):
    def __init__(self, inplanes=16):
        super().__init__()

        # 1/4
        self.stem = nn.Sequential(
            *[
                nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ]
        )
        # 1/8
        self.conv2 = nn.Sequential(
            *[
                nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(2 * inplanes),
            ]
        )
        # 1/16
        self.conv3 = nn.Sequential(
            *[
                nn.GELU(),
                nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
            ]
        )
        # 1/32
        self.conv4 = nn.Sequential(
            *[
                nn.GELU(),
                nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
            ]
        )

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.conv2(c1)     # 1/8
        c3 = self.conv3(c2)     # 1/16
        c4 = self.conv4(c3)     # 1/32

        return c2, c3, c4


class DINOv3STAs(nn.Module):
    def __init__(
        self,
        name=None,
        out_channels=[256,512,1024],
        weights_path=cfg_extra.DINOv3STAs_ViT_path,
        interaction_indexes=[5, 8, 11],
        finetune=False,
        embed_dim=192,
        num_heads=3,
        patch_size=16,
        use_sta=True,
        conv_inplane=32,
        hidden_dim=224,
    ):
        super(DINOv3STAs, self).__init__()
        if 'dinov3' in name:
            self.dinov3 = DinoVisionTransformer(name=name)
            if weights_path is not None and os.path.exists(weights_path):
                print(f'Loading ckpt from {weights_path}...')

                print(f'use_ckpt_weed_trained_model: {cfg_extra.DINOv3STAs_use_weed_trained_ViT}')
                if cfg_extra.DINOv3STAs_use_weed_trained_ViT:
                    # weights_path_default = '/mnt/d/BoyangDeng/FoundationModel/DEIMv2/ckpts/dinov3/models_github/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
                    # ckpt = torch.load(weights_path_default)
                    print(f'Loading self-distilled ckpt from {weights_path}...')
                    ckpt_self_distilled = torch.load(weights_path)
                    for key in ckpt_self_distilled['teacher'].copy():
                        if 'backbone' in key:
                            new_key = key.split('backbone.')[-1]
                            ckpt_self_distilled['teacher'][new_key] = ckpt_self_distilled['teacher'][key]
                            del ckpt_self_distilled['teacher'][key]
                        if '_head' in key:
                            del ckpt_self_distilled['teacher'][key]
                    ckpt_self_distilled_model = ckpt_self_distilled['teacher']

                    # for ignore_key in ignore_keys:
                    #     del ckpt_self_distilled_model[ignore_key]

                    # for additional_key in additional_keys:
                    #     ckpt_self_distilled_model[additional_key] = ckpt[additional_key]
                    ckpt = ckpt_self_distilled_model

                    self.dinov3.load_state_dict(ckpt, strict=True)
                else:
                    self.dinov3.load_state_dict(torch.load(weights_path))
            else:
                print('Training DINOv3 from scratch...')
        else:
            assert False
            # self.dinov3 = VisionTransformer(embed_dim=embed_dim, num_heads=num_heads, return_layers=interaction_indexes)
            # if weights_path is not None and os.path.exists(weights_path):
            #     print(f'Loading ckpt from {weights_path}...')
            #     self.dinov3._model.load_state_dict(torch.load(weights_path))
            # else:
            #     print('Training ViT-Tiny from scratch...')

        embed_dim = self.dinov3.embed_dim
        self.interaction_indexes = interaction_indexes
        self.patch_size = patch_size

        if not finetune:
            self.dinov3.eval()
            self.dinov3.requires_grad_(False)

        # init the feature pyramid
        self.use_sta = use_sta
        if use_sta:
            print(f"Using Lite Spatial Prior Module with inplanes={conv_inplane}")
            self.sta = SpatialPriorModulev2(inplanes=conv_inplane)
        else:
            conv_inplane = 0

        # linear projection
        hidden_dim = hidden_dim if hidden_dim is not None else embed_dim
        self.convs = nn.ModuleList([
            nn.Conv2d(embed_dim + conv_inplane*2, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(embed_dim + conv_inplane*4, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(embed_dim + conv_inplane*4, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        self.convs_adapt = nn.ModuleList([
            nn.Conv2d(embed_dim + conv_inplane*2, out_channels[0], kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(embed_dim + conv_inplane*4, out_channels[1], kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(embed_dim + conv_inplane*4, out_channels[2], kernel_size=1, stride=1, padding=0, bias=False)
        ])

        # norm
        self.norms = nn.ModuleList([
            nn.SyncBatchNorm(hidden_dim),
            nn.SyncBatchNorm(hidden_dim),
            nn.SyncBatchNorm(hidden_dim)
        ])

        self.norms_adapt = nn.ModuleList([
            nn.SyncBatchNorm(out_channels[0]),
            nn.SyncBatchNorm(out_channels[1]),
            nn.SyncBatchNorm(out_channels[2])
        ])

    def forward(self, x):
        # Code for matching with oss
        H_c, W_c = x.shape[2] // 16, x.shape[3] // 16
        H_toks, W_toks = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        bs, C, h, w = x.shape

        # if len(self.interaction_indexes) > 0 and not isinstance(self.dinov3, VisionTransformer):
        if len(self.interaction_indexes) > 0:
            all_layers = self.dinov3.get_intermediate_layers(
                x, n=self.interaction_indexes, return_class_token=True
            )
        else:
            all_layers = self.dinov3(x)

        if len(all_layers) == 1:    # repeat the same layer for all the three scales
            all_layers = [all_layers[0], all_layers[0], all_layers[0]]
        
        sem_feats = []
        num_scales = len(all_layers) - 2
        for i, sem_feat in enumerate(all_layers):
            feat, _ = sem_feat
            sem_feat = feat.transpose(1, 2).view(bs, -1, H_c, W_c).contiguous()  # [B, D, H, W]
            resize_H, resize_W = int(H_c * 2**(num_scales-i)), int(W_c * 2**(num_scales-i))
            sem_feat = F.interpolate(sem_feat, size=[resize_H, resize_W], mode="bilinear", align_corners=False)
            sem_feats.append(sem_feat)

        # fusion
        fused_feats = []
        if self.use_sta:
            detail_feats = self.sta(x)
            for sem_feat, detail_feat in zip(sem_feats, detail_feats):
                fused_feats.append(torch.cat([sem_feat, detail_feat], dim=1))
        else:
            fused_feats = sem_feats

        c2 = self.norms_adapt[0](self.convs_adapt[0](fused_feats[0]))
        c3 = self.norms_adapt[1](self.convs_adapt[1](fused_feats[1]))
        c4 = self.norms_adapt[2](self.convs_adapt[2](fused_feats[2]))

        return c2, c3, c4
