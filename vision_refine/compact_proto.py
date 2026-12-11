"""Low-rank depthwise/pointwise replacement for the high-resolution proto conv."""
from copy import deepcopy

import torch
from torch import nn


class CompactConv(nn.Module):
    """Depthwise 3x3 followed by a pointwise 1x1 convolution."""

    def __init__(self, depthwise, pointwise):
        super().__init__()
        self.depthwise = depthwise
        self.pointwise = pointwise

    @property
    def in_channels(self):
        return self.pointwise.in_channels

    @property
    def out_channels(self):
        return self.pointwise.out_channels

    @property
    def kernel_size(self):
        return self.depthwise.kernel_size

    @property
    def stride(self):
        return self.depthwise.stride

    @property
    def padding(self):
        return self.depthwise.padding

    @property
    def groups(self):
        return self.depthwise.groups

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def _stock_conv(cv2):
    return cv2.conv if hasattr(cv2, "conv") else cv2


def _rank1_factors(weight):
    """Best rank-one factor per input channel, oriented deterministically."""
    out_channels, in_channels, kh, kw = weight.shape
    compute_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    flat = weight.detach().reshape(out_channels, in_channels, kh * kw).to(compute_dtype)
    spatial = torch.empty(in_channels, kh, kw, dtype=compute_dtype, device=weight.device)
    channel = torch.empty(out_channels, in_channels, dtype=compute_dtype, device=weight.device)
    for index in range(in_channels):
        left, singular, right = torch.linalg.svd(flat[:, index, :], full_matrices=False)
        factor = left[:, 0] * singular[0]
        kernel = right[0]
        if singular[0] > 0:
            pivot = kernel.abs().argmax()
            if kernel[pivot] < 0:
                factor = -factor
                kernel = -kernel
        else:
            kernel = torch.zeros_like(kernel)
            kernel[0] = 1
            factor = torch.zeros_like(factor)
        spatial[index] = kernel.reshape(kh, kw)
        channel[:, index] = factor
    return spatial.to(weight.dtype), channel.to(weight.dtype)


def compact_proto(proto):
    """Return a deep copy whose high-resolution cv2 uses depthwise/pointwise factors."""
    compact = deepcopy(proto)
    cv2 = compact.cv2
    conv = _stock_conv(cv2)
    weight = conv.weight
    out_channels, in_channels, kh, kw = weight.shape
    if (kh, kw) != (3, 3):
        raise ValueError("compact_proto expects a 3x3 high-resolution convolution")

    spatial, channel = _rank1_factors(weight)
    depthwise = nn.Conv2d(
        in_channels, in_channels, (3, 3), stride=1, padding=1, groups=in_channels, bias=False
    ).to(device=weight.device, dtype=weight.dtype)
    pointwise = nn.Conv2d(
        in_channels, out_channels, 1, stride=1, padding=0, bias=conv.bias is not None
    ).to(device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        depthwise.weight.copy_(spatial.unsqueeze(1))
        pointwise.weight.copy_(channel.unsqueeze(-1).unsqueeze(-1))
        if conv.bias is not None:
            pointwise.bias.copy_(conv.bias)

    cv2.conv = CompactConv(depthwise, pointwise)
    return compact


def dense_macs(cv2, height, width):
    """Multiply-accumulates of the original dense 3x3 conv at one feature size."""
    conv = _stock_conv(cv2)
    return conv.out_channels * conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] * height * width


def compact_macs(cv2, height, width):
    """Multiply-accumulates of the depthwise/pointwise branch at one feature size."""
    conv = _stock_conv(cv2)
    if isinstance(conv, CompactConv):
        depthwise, pointwise = conv.depthwise, conv.pointwise
        return (
            depthwise.out_channels * (depthwise.in_channels // depthwise.groups)
            * depthwise.kernel_size[0] * depthwise.kernel_size[1] * height * width
            + pointwise.out_channels * pointwise.in_channels * height * width
        )
    return (
        conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] * height * width
        + conv.out_channels * conv.in_channels * height * width
    )


def mac_counts(cv2, height, width):
    """Dense and compact MAC counts for the same spatial size."""
    return {"dense": dense_macs(cv2, height, width), "compact": compact_macs(cv2, height, width)}
