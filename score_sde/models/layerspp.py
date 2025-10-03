# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This file has been modified from a file in the Score SDE library
# which was released under the Apache License.
#
# Source:
# https://github.com/yang-song/score_sde_pytorch/blob/main/models/layerspp.py
#
# The license for the original version of this file can be
# found in this directory (LICENSE_Apache). The modifications
# to this file are subject to the same Apache License.
# ---------------------------------------------------------------

# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#           http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from DWT_IDWT.DWT_IDWT_layer import DWT_3D, IDWT_3D

from . import dense_layer, layers


conv1x1 = layers.ddpm_conv1x1
conv3x3 = layers.ddpm_conv3x3
NIN = layers.NIN
default_init = layers.default_init
dense = dense_layer.dense

def naive_upsample_3d(x, factor=2):
    _N, C, D, H, W = x.shape
    # Reshape to add a dimension for upsampling
    x = torch.reshape(x, (-1, C, D, 1, H, 1, W, 1))
    # Repeat along the new dimensions
    x = x.repeat(1, 1, 1, factor, 1, factor, 1, factor)
    # Reshape back to the original dimensions with upsampled size
    return torch.reshape(x, (-1, C, D * factor, H * factor, W * factor))

def naive_downsample_3d(x, factor=2):
    _N, C, D, H, W = x.shape
    # Reshape to group pixels for downsampling
    x = torch.reshape(x, (-1, C, D // factor, factor, H // factor, factor, W // factor, factor))
    # Compute the mean over the grouped pixels
    return torch.mean(x, dim=(3, 5, 7))

class AdaptiveGroupNorm(nn.Module):
    def __init__(self, num_groups, in_channel, style_dim):
        super().__init__()

        self.norm = nn.GroupNorm(
            num_groups, in_channel, affine=False, eps=1e-6)
        self.style = dense(style_dim, in_channel * 2)

        self.style.bias.data[:in_channel] = 1
        self.style.bias.data[in_channel:] = 0

    def forward(self, input, style):
        style = self.style(style).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        gamma, beta = style.chunk(2, 1)

        out = self.norm(input)
        out = gamma * out + beta

        return out


class GaussianFourierProjection(nn.Module):
    """Gaussian Fourier embeddings for noise levels."""

    def __init__(self, embedding_size=256, scale=1.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embedding_size)
                              * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Combine(nn.Module):
    """Combine information from skip connections."""

    def __init__(self, dim1, dim2, method='cat'):
        super().__init__()
        self.Conv_0 = conv1x1(dim1, dim2)
        self.method = method

    def forward(self, x, y):
        h = self.Conv_0(x)
        if self.method == 'cat':
            return torch.cat([h, y], dim=1)
        elif self.method == 'sum':
            return h + y
        else:
            raise ValueError(f'Method {self.method} not recognized.')


class AttnBlockpp(nn.Module):
    """Channel-wise self-attention block for 3D data."""

    def __init__(self, channels, skip_rescale=False, init_scale=0.):
        super().__init__()
        self.GroupNorm_0 = nn.GroupNorm(num_groups=min(channels // 4, 32), num_channels=channels, eps=1e-6)
        self.NIN_0 = NIN(channels, channels, init_scale=init_scale)
        self.NIN_1 = NIN(channels, channels, init_scale=init_scale)
        self.NIN_2 = NIN(channels, channels, init_scale=init_scale)
        self.NIN_3 = NIN(channels, channels, init_scale=init_scale)
        self.skip_rescale = skip_rescale

    def forward(self, x):
        B, C, D, H, W = x.shape  # Update for 3D data
        
        h = self.GroupNorm_0(x)
        q = self.NIN_0(h)
        k = self.NIN_1(h)
        v = self.NIN_2(h)

        # Calculate attention weights
        w = torch.einsum('bcdhw,bcdij->bihwj', q, k) * (int(C) ** (-0.5))
        w = w.reshape(B, D, H, W, D * H * W)
        w = F.softmax(w, dim=-1)
        w = w.reshape(B, D, H, W, D, H, W)
        
        # Apply attention weights
        h = torch.einsum('bihwj,bcdij->bcdhw', w, v)
        h = self.NIN_3(h)
        
        if not self.skip_rescale:
            return x + h
        else:
            return (x + h) / np.sqrt(2.)


class Upsample(nn.Module):
    def __init__(self, in_ch=None, out_ch=None, with_conv=False, fir=False,
                 fir_kernel=(1, 3, 3, 3, 1)):
        super().__init__()
        out_ch = out_ch if out_ch else in_ch
        if not fir:
            if with_conv:
                self.Conv_0 = conv3x3(in_ch, out_ch)
        else:
            if with_conv:
                self.Conv2d_0 = nn.ConvTranspose3d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=True)
                
        self.fir = fir
        self.with_conv = with_conv
        self.fir_kernel = fir_kernel
        self.out_ch = out_ch

    def forward(self, x):
        B, C, D, H, W = x.shape
        if not self.fir:
            h = F.interpolate(x, (D*2, H * 2, W * 2), 'nearest')
            if self.with_conv:
                h = self.Conv_0(h)
        else:
            if not self.with_conv:
                h = F.interpolate(x, scale_factor=2, mode='nearest')
            else:
                h = self.Conv2d_0(x)

        return h


class Downsample(nn.Module):
    def __init__(self, in_ch=None, out_ch=None, with_conv=False, fir=False,
                 fir_kernel=(1, 3, 3, 3, 1)):
        super().__init__()
        out_ch = out_ch if out_ch else in_ch
        if not fir:
            if with_conv:
                self.Conv_0 = conv3x3(in_ch, out_ch, stride=2, padding=1)
        else:
            if with_conv:
                self.Conv3d_0 = nn.Conv3d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            stride=2, 
            padding=1,# Custom stride for downsampling
            bias=True)
        self.fir = fir
        self.fir_kernel = fir_kernel
        self.with_conv = with_conv
        self.out_ch = out_ch

    def forward(self, x):
        B, C, D, H, W = x.shape
        if not self.fir:
            if self.with_conv:
                x = F.pad(x, (0, 1, 0, 1, 0, 1))
                x = self.Conv_0(x)
            else:
                x = F.max_pool3d(x, kernel_size=2, stride=2)
        else:
            if not self.with_conv:
                # Adjust `downsample_2d` to `downsample_3d` for 3D data
                x = F.max_pool3d(x, kernel_size=2, stride=2)
            else:
                x = self.Conv3d_0(x)

        return x


class WaveletDownsample(nn.Module):
    def __init__(self, in_ch=None, out_ch=None):
        super().__init__()
        out_ch = out_ch if out_ch else in_ch
        self.weight = nn.Parameter(torch.zeros(out_ch, in_ch * 8, 3, 3, 3))
        self.weight.data = default_init()(self.weight.data.shape)
        self.bias = nn.Parameter(torch.zeros(out_ch))

        self.dwt = DWT_3D("haar")

    def forward(self, x):
        # Perform 3D Discrete Wavelet Transform
        xLLL, xLHL, xHLL, xHHL, xLLH, xLHH, xHLH, xHHH = self.dwt(x)
        
        # Concatenate all wavelet coefficients along the channel dimension
        # Adjust concatenation to include all 8 sub-bands
        x = torch.cat((xLLL, xLHL, xHLL, xHHL, xLLH, xLHH, xHLH, xHHH), dim=1) / 3.

        # Use 3D convolution for 3D data
        x = F.conv3d(x, self.weight, stride=1, padding=1)
        x = x + self.bias.reshape(1, -1, 1, 1, 1)

        return x


class ResnetBlockDDPMpp_Adagn(nn.Module):
    """ResBlock adapted from DDPM."""

    def __init__(self, act, in_ch, out_ch=None, temb_dim=None, zemb_dim=None, conv_shortcut=False,
                 dropout=0.1, skip_rescale=False, init_scale=0.):
        super().__init__()
        out_ch = out_ch if out_ch else in_ch
        self.GroupNorm_0 = AdaptiveGroupNorm(
            min(in_ch // 4, 32), in_ch, zemb_dim)
        self.Conv_0 = conv3x3(in_ch, out_ch)
        if temb_dim is not None:
            self.Dense_0 = nn.Linear(temb_dim, out_ch)
            self.Dense_0.weight.data = default_init()(self.Dense_0.weight.data.shape)
            nn.init.zeros_(self.Dense_0.bias)

        self.GroupNorm_1 = AdaptiveGroupNorm(
            min(out_ch // 4, 32), out_ch, zemb_dim)
        self.Dropout_0 = nn.Dropout(dropout)
        self.Conv_1 = conv3x3(out_ch, out_ch, init_scale=init_scale)
        if in_ch != out_ch:
            if conv_shortcut:
                self.Conv_2 = conv3x3(in_ch, out_ch)
            else:
                self.NIN_0 = NIN(in_ch, out_ch)

        self.skip_rescale = skip_rescale
        self.act = act
        self.out_ch = out_ch
        self.conv_shortcut = conv_shortcut

    def forward(self, x, temb=None, zemb=None):
        h = self.act(self.GroupNorm_0(x, zemb))
        h = self.Conv_0(h)
        if temb is not None:
            h += self.Dense_0(self.act(temb))[:, :, None, None]
        h = self.act(self.GroupNorm_1(h, zemb))
        h = self.Dropout_0(h)
        h = self.Conv_1(h)
        if x.shape[1] != self.out_ch:
            if self.conv_shortcut:
                x = self.Conv_2(x)
            else:
                x = self.NIN_0(x)
        if not self.skip_rescale:
            return x + h
        else:
            return (x + h) / np.sqrt(2.)


class ResnetBlockBigGANpp_Adagn(nn.Module):
    def __init__(self, act, in_ch, out_ch=None, temb_dim=None, zemb_dim=None, up=False, down=False,
                 dropout=0.1, fir=False, fir_kernel=(1, 3, 3, 3, 1),
                 skip_rescale=True, init_scale=0.):
        super().__init__()

        out_ch = out_ch if out_ch else in_ch
        self.GroupNorm_0 = AdaptiveGroupNorm(
            min(in_ch // 4, 32), in_ch, zemb_dim)

        self.up = up
        self.down = down
        self.fir = fir
        self.fir_kernel = fir_kernel

        self.Conv_0 = conv3x3(in_ch, out_ch)
        if temb_dim is not None:
            self.Dense_0 = nn.Linear(temb_dim, out_ch)
            self.Dense_0.weight.data = default_init()(self.Dense_0.weight.shape)
            nn.init.zeros_(self.Dense_0.bias)

        self.GroupNorm_1 = AdaptiveGroupNorm(
            min(out_ch // 4, 32), out_ch, zemb_dim)
        self.Dropout_0 = nn.Dropout(dropout)
        self.Conv_1 = conv3x3(out_ch, out_ch, init_scale=init_scale)
        if in_ch != out_ch or up or down:
            self.Conv_2 = conv1x1(in_ch, out_ch)
        
        
        self.skip_rescale = skip_rescale
        self.act = act
        self.in_ch = in_ch
        self.out_ch = out_ch
       
        

    def forward(self, x, temb=None, zemb=None):
        h = self.act(self.GroupNorm_0(x, zemb))

        if self.up:
            if self.fir:
                h = F.interpolate(h, scale_factor=2, mode='nearest')
                x = F.interpolate(x, scale_factor=2, mode='nearest')
            else:
                h = naive_upsample_3d(h, factor=2)
                x = naive_upsample_3d(x, factor=2)
        elif self.down:
            if self.fir:
                h = F.max_pool3d(h, kernel_size=2, stride=2)
                x = F.max_pool3d(x, kernel_size=2, stride=2)
            else:
                h = naive_downsample_3d(h, factor=2)
                x = naive_downsample_3d(x, factor=2)

        h = self.Conv_0(h)
        # Add bias to each feature map conditioned on the time embedding
        if temb is not None:
            h += self.Dense_0(self.act(temb))[:, :, None, None, None]
        h = self.act(self.GroupNorm_1(h, zemb))
        h = self.Dropout_0(h)
        h = self.Conv_1(h)

        if self.in_ch != self.out_ch or self.up or self.down:
            x = self.Conv_2(x)

        if not self.skip_rescale:
            return x + h
        else:
            return (x + h) / np.sqrt(2.)


class WaveletResnetBlockBigGANpp_Adagn(nn.Module):
    def __init__(self, act, in_ch, out_ch=None, temb_dim=None, zemb_dim=None, up=False, down=False,
                 dropout=0.1, skip_rescale=True, init_scale=0., hi_in_ch=None):
        super().__init__()

        out_ch = out_ch if out_ch else in_ch
        self.GroupNorm_0 = AdaptiveGroupNorm(
            min(in_ch // 4, 32), in_ch, zemb_dim)

        self.up = up
        self.down = down

        self.Conv_0 = conv3x3(in_ch, out_ch)
        if temb_dim is not None:
            self.Dense_0 = nn.Linear(temb_dim, out_ch)
            self.Dense_0.weight.data = default_init()(self.Dense_0.weight.shape)
            nn.init.zeros_(self.Dense_0.bias)

        self.GroupNorm_1 = AdaptiveGroupNorm(
            min(out_ch // 4, 32), out_ch, zemb_dim)
        self.Dropout_0 = nn.Dropout(dropout)
        self.Conv_1 = conv3x3(out_ch, out_ch, init_scale=init_scale)
        if in_ch != out_ch or up or down:
            self.Conv_2 = conv1x1(in_ch, out_ch)
        self.Conv_3 = conv3x3(out_ch, out_ch, stride=2,init_scale=init_scale)
        self.skip_rescale = skip_rescale
        self.act = act
        self.in_ch = in_ch
        self.out_ch = out_ch

        if self.up:
            self.convH_0 = conv3x3(hi_in_ch*7, out_ch*7, groups=7)

        self.dwt = DWT_3D("haar")
        self.iwt = IDWT_3D("haar")
        
        self.Dense_age = nn.Linear(1, 256)
        self.Dense_sex = nn.Linear(1, 256)
        self.Dense_label = nn.Linear(1, 256)
        
        
        self.conv1 = nn.Conv3d(in_channels=1, out_channels=64, kernel_size=3, stride=2, padding=1)  ##用于图像的卷积下采样可以替换为walvenet_downsample
        self.conv2 = nn.Conv3d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv3d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.flatten = nn.Flatten()
        

    def forward(self, x, temb=None, zemb=None, skipH=None):
        
        y, label,age,sex = zemb
        age_emb = self.act(self.Dense_age(age)).unsqueeze(0)
        sex_emb = self.act(self.Dense_sex(sex)).unsqueeze(0)
        label_emb = self.act(self.Dense_label(label)).unsqueeze(0) 
        
        source = self.conv1(y)  # 输出: (batch_size, 64, 48, 48, 48)
        source = self.act(source)

        source = self.conv2(source)  # 输出: (batch_size, 128, 24, 24, 24)
        source = self.act(source)

        source = self.conv3(source)  # 输出: (batch_size, 256, 12, 12, 12)
        source = self.act(source)

        # 全局池化
        source = self.global_pool(source)  # 输出: (batch_size, 256, 1, 1, 1)
        
        # 展平成 (batch_size, 256)
        source = self.flatten(source)  # 输出: (batch_size, 256)
        zemb_input = source + age_emb +label_emb + sex_emb
        
        h = self.act(self.GroupNorm_0(x, zemb_input))
        h = self.Conv_0(h)

        if self.in_ch != self.out_ch or self.up or self.down:
            x = self.Conv_2(x)

        hH = None
        if self.up:
            D = h.size(1)
            h = self.Conv_3(h)
            x = self.Conv_3(x)
            skipH = self.convH_0(torch.cat(skipH, dim=1) / 3.) * 3.
            #print('h.shape',h.shape)
            #print('x.shape',x.shape)
            #print('h.shape1',skipH.shape)
            h = self.iwt(
                3. * h,
                skipH[:, :D],            # LLL 低频部分
                skipH[:, D:2*D],         # LLH 低频与水平细节部分
                skipH[:, 2*D:3*D],       # LHL 低频与垂直细节部分
                skipH[:, 3*D:4*D],       # LHH 低频与对角细节部分
                skipH[:, 4*D:5*D],       # HLL 高频与低水平细节部分
                skipH[:, 5*D:6*D],       # HLH 高频与低垂直细节部分
                skipH[:, 6*D:],          # HHL 高频与低对角细节部分          # HHH 高频部分
            )
            x = self.iwt(
                3. * x,
                skipH[:, :D],            # LLL 低频部分
                skipH[:, D:2*D],         # LLH 低频与水平细节部分
                skipH[:, 2*D:3*D],       # LHL 低频与垂直细节部分
                skipH[:, 3*D:4*D],       # LHH 低频与对角细节部分
                skipH[:, 4*D:5*D],       # HLL 高频与低水平细节部分
                skipH[:, 5*D:6*D],       # HLH 高频与低垂直细节部分
                skipH[:, 6*D:],          # HHL 高频与低对角细节部分
            )

        elif self.down:
            hLLL, hLHL, hHLL, hHHL, hLLH, hLHH, hHLH, hHHH = self.dwt(h)
            xLLL, xLHL, xHLL, xHHL, xLLH, xLHH, xHLH, xHHH = self.dwt(x)  
            hH, _ = (hLHL, hHLL, hHHL, hLLH,hLHH, hHLH, hHHH), ( xLHL, xHLL, xHHL, xLLH, xLHH, xHLH, xHHH)

            h, x = h / 3., x / 3.  # shift range of ll

        # Add bias to each feature map conditioned on the time embedding
        if temb is not None:
            h += self.Dense_0(self.act(temb))[:, :, None, None, None]
        h = self.act(self.GroupNorm_1(h, zemb_input))
        h = self.Dropout_0(h)
        h = self.Conv_1(h)

        if not self.skip_rescale:
            out = x + h
        else:
            out = (x + h) / np.sqrt(2.)

        if not self.down:
            return out
        return out, hH


class ResnetBlockBigGANpp_Adagn_one(nn.Module):
    def __init__(self, act, in_ch, out_ch=None, temb_dim=None, zemb_dim=None, up=False, down=False,
                 dropout=0.1, fir=False, fir_kernel=(1, 3, 3, 3, 1),
                 skip_rescale=True, init_scale=0.):
        super().__init__()

        out_ch = out_ch if out_ch else in_ch
        self.GroupNorm_0 = AdaptiveGroupNorm(
            min(in_ch // 4, 32), in_ch, zemb_dim)

        self.up = up
        self.down = down
        self.fir = fir
        self.fir_kernel = fir_kernel

        self.Conv_0 = conv3x3(in_ch, out_ch)
        if temb_dim is not None:
            self.Dense_0 = nn.Linear(temb_dim, out_ch)
            self.Dense_0.weight.data = default_init()(self.Dense_0.weight.shape)
            nn.init.zeros_(self.Dense_0.bias)

        self.GroupNorm_1 = nn.GroupNorm(num_groups=min(
            out_ch // 4, 32), num_channels=out_ch, eps=1e-6)

        self.Dropout_0 = nn.Dropout(dropout)
        self.Conv_1 = conv3x3(out_ch, out_ch, init_scale=init_scale)
        if in_ch != out_ch or up or down:
            self.Conv_2 = conv1x1(in_ch, out_ch)

        self.skip_rescale = skip_rescale
        self.act = act
        self.in_ch = in_ch
        self.out_ch = out_ch

    def forward(self, x, temb=None, zemb=None):
        h = self.act(self.GroupNorm_0(x, zemb))

        if self.up:
            if self.fir:
                h = F.interpolate(h, scale_factor=2, mode='nearest')
                x = F.interpolate(x, scale_factor=2, mode='nearest')
            else:
                h = naive_upsample_3d(h, factor=2)
                x = naive_upsample_3d(x, factor=2)
        elif self.down:
            if self.fir:
                h = F.avg_pool3d(h, kernel_size=2, stride=2)
                x = F.avg_pool3d(x, kernel_size=2, stride=2)
            else:
                h = naive_downsample_3d(h, factor=2)
                x = naive_downsample_3d(x, factor=2)

        h = self.Conv_0(h)
        # Add bias to each feature map conditioned on the time embedding
        if temb is not None:
            h += self.Dense_0(self.act(temb))[:, :, None, None]
        h = self.act(self.GroupNorm_1(h))
        h = self.Dropout_0(h)
        h = self.Conv_1(h)

        if self.in_ch != self.out_ch or self.up or self.down:
            x = self.Conv_2(x)

        if not self.skip_rescale:
            return x + h
        else:
            return (x + h) / np.sqrt(2.)
