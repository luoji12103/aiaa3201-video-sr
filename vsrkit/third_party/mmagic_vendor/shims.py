"""Minimal stand-ins for the mmcv/mmengine/mmagic symbols used by the vendored architecture files.

Only inference is needed; weight-init helpers are kept so module construction matches upstream.
Deformable convolutions map to torchvision.ops.deform_conv2d, which uses the same offset layout
as mmcv (per kernel point: (dy, dx) interleaved per deformable group), as BasicSR's fallback does.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d as _tv_deform_conv2d


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg


class _Registry:
    def register_module(self, *a, **k):
        return lambda cls: cls


MODELS = _Registry()


def constant_init(module, val, bias=0):
    if getattr(module, "weight", None) is not None:
        nn.init.constant_(module.weight, val)
    if getattr(module, "bias", None) is not None:
        nn.init.constant_(module.bias, bias)


def kaiming_init(module, a=0, mode="fan_out", nonlinearity="relu", bias=0, distribution="normal"):
    if getattr(module, "weight", None) is not None:
        if distribution == "uniform":
            nn.init.kaiming_uniform_(module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
        else:
            nn.init.kaiming_normal_(module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
    if getattr(module, "bias", None) is not None:
        nn.init.constant_(module.bias, bias)


def default_init_weights(module, scale=1):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            kaiming_init(m, a=0, mode="fan_in", bias=0)
            m.weight.data *= scale


def make_layer(block, num_blocks, **kwarg):
    return nn.Sequential(*[block(**kwarg) for _ in range(num_blocks)])


class ConvModule(nn.Module):
    """conv (+ activation); norm layers are not used by the vendored models."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
                 groups=1, bias="auto", conv_cfg=None, norm_cfg=None, act_cfg=dict(type="ReLU"),
                 inplace=True, **kwargs):
        super().__init__()
        assert norm_cfg is None, "norm layers not supported in shim"
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                              bias=True if bias == "auto" else bias)
        self.activate = None
        if act_cfg is not None:
            t = act_cfg["type"]
            if t == "ReLU":
                self.activate = nn.ReLU(inplace=inplace)
            elif t == "LeakyReLU":
                self.activate = nn.LeakyReLU(act_cfg.get("negative_slope", 0.01), inplace=inplace)
            else:
                raise NotImplementedError(t)

    def forward(self, x):
        x = self.conv(x)
        return self.activate(x) if self.activate is not None else x


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor, upsample_kernel):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.scale_factor, self.upsample_kernel = scale_factor, upsample_kernel
        self.upsample_conv = nn.Conv2d(in_channels, out_channels * scale_factor * scale_factor,
                                       upsample_kernel, padding=(upsample_kernel - 1) // 2)
        default_init_weights(self, 1)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        if res_scale == 1.0:
            for m in [self.conv1, self.conv2]:
                default_init_weights(m, 0.1)

    def forward(self, x):
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale


def flow_warp(x, flow, interpolation="bilinear", padding_mode="zeros", align_corners=True):
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(f"The spatial sizes of input ({x.size()[-2:]}) and flow ({flow.size()[1:3]}) differ.")
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, device=flow.device, dtype=x.dtype),
                                    torch.arange(0, w, device=flow.device, dtype=x.dtype), indexing="ij")
    grid = torch.stack((grid_x, grid_y), 2)
    grid_flow = grid + flow
    gx = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((gx, gy), dim=3).type(x.type())
    return F.grid_sample(x, grid_flow, mode=interpolation, padding_mode=padding_mode, align_corners=align_corners)


class _DeformBase(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
                 groups=1, deform_groups=1, bias=True):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride, self.padding, self.dilation = _pair(stride), _pair(padding), _pair(dilation)
        self.groups, self.deform_groups = groups, deform_groups
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        n = in_channels * self.kernel_size[0] * self.kernel_size[1]
        stdv = 1.0 / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)


class ModulatedDeformConv2d(_DeformBase):
    pass


class DeformConv2d(_DeformBase):
    def __init__(self, *args, bias=False, **kwargs):
        super().__init__(*args, bias=bias, **kwargs)


def modulated_deform_conv2d(x, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups):
    assert groups == 1
    return _tv_deform_conv2d(x, offset, weight, bias, _pair(stride), _pair(padding), _pair(dilation), mask)


def deform_conv2d(x, offset, weight, stride, padding, dilation, groups, deform_groups, bias=False, im2col_step=32):
    assert groups == 1
    return _tv_deform_conv2d(x, offset, weight, None, _pair(stride), _pair(padding), _pair(dilation))


class DeformConv2dPack(DeformConv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_offset = nn.Conv2d(self.in_channels, self.deform_groups * 2 * self.kernel_size[0] * self.kernel_size[1],
                                     kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, bias=True)
        constant_init(self.conv_offset, 0, 0)

    def forward(self, x):
        return deform_conv2d(x, self.conv_offset(x), self.weight, self.stride, self.padding, self.dilation,
                             self.groups, self.deform_groups)


class _Logger:
    @staticmethod
    def get_current_instance():
        return None


MMLogger = _Logger


def print_log(msg, logger=None, level=None):
    print(msg)


def load_checkpoint(model, filename, strict=True, logger=None, map_location="cpu"):
    sd = torch.load(filename, map_location=map_location, weights_only=False)
    sd = sd.get("state_dict", sd)
    model.load_state_dict(sd, strict=strict)
