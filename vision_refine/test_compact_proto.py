"""Focused checks for the low-rank proto cv2 replacement."""
import torch
from torch import nn
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.torch_utils import fuse_conv_and_bn

from vision_refine.compact_proto import CompactConv, compact_macs, compact_proto, dense_macs


def rank_one_weight(channels=64, seed=7, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.empty(channels, channels, 3, 3, dtype=dtype)
    for index in range(channels):
        kernel = torch.randn(9, generator=generator, dtype=dtype)
        factor = torch.randn(channels, generator=generator, dtype=dtype)
        weight[:, index] = torch.outer(factor, kernel).reshape(channels, 3, 3)
    return weight


def stock_proto(fused, dtype=torch.float32):
    proto = Proto(64, 64, 32).to(dtype=dtype)
    with torch.no_grad():
        proto.cv2.conv.weight.copy_(rank_one_weight(dtype=dtype))
        proto.cv2.bn.weight.uniform_(0.5, 1.5)
        proto.cv2.bn.bias.uniform_(-0.2, 0.2)
        proto.cv2.bn.running_mean.uniform_(-0.2, 0.2)
        proto.cv2.bn.running_var.uniform_(0.5, 1.5)
    proto.eval()
    if fused:
        proto.cv2.conv = fuse_conv_and_bn(proto.cv2.conv, proto.cv2.bn)
        del proto.cv2.bn
        proto.cv2.forward = proto.cv2.forward_fuse
    return proto


def test_exact_rank_one_fixture_matches_fused_and_unfused_eval():
    # Compare the factorization independently of FP32 accumulation order.
    data = torch.randn(2, 64, 8, 8, dtype=torch.float64)
    for fused in (False, True):
        proto = stock_proto(fused, dtype=data.dtype)
        expected = proto.cv2(data)
        before = {name: value.clone() for name, value in proto.state_dict().items()}
        compact = compact_proto(proto)
        for name, value in proto.state_dict().items():
            assert torch.equal(value, before[name])
        actual = compact.cv2(data)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        stock = proto.cv2.conv
        assert isinstance(stock, nn.Conv2d) and stock.kernel_size == (3, 3)


def test_yolo_proto_output_shape_and_stock_untouched():
    model = SegmentationModel("yolo26n-seg.yaml", nc=1, verbose=False).eval()
    proto = model.model[-1].proto
    before = {name: value.clone() for name, value in proto.state_dict().items()}
    compact = compact_proto(proto)
    for name, value in proto.state_dict().items():
        assert torch.equal(value, before[name])
    features = [
        torch.randn(1, 64, 40, 40),
        torch.randn(1, 128, 20, 20),
        torch.randn(1, 256, 10, 10),
    ]
    with torch.no_grad():
        output = compact(features)
    assert tuple(output.shape) == (1, 32, 80, 80)


def test_no_shared_parameters_and_original_bn_activation_retained():
    proto = stock_proto(False)
    compact = compact_proto(proto)
    original_ids = {parameter.data_ptr() for parameter in proto.parameters()}
    compact_ids = {parameter.data_ptr() for parameter in compact.parameters()}
    assert original_ids.isdisjoint(compact_ids)
    branch = compact.cv2.conv
    assert isinstance(branch, CompactConv)
    assert branch.depthwise.weight.data_ptr() != branch.pointwise.weight.data_ptr()
    assert isinstance(compact.cv2.bn, nn.BatchNorm2d)
    assert compact.cv2.bn is not proto.cv2.bn
    assert isinstance(compact.cv2.act, nn.SiLU)
    assert not isinstance(compact.cv2.act, nn.Identity)


def test_fused_bias_is_preserved():
    proto = stock_proto(True)
    compact = compact_proto(proto)
    assert compact.cv2.conv.pointwise.bias is not None
    torch.testing.assert_close(compact.cv2.conv.pointwise.bias, proto.cv2.conv.bias)
    assert not hasattr(compact.cv2, "bn")


def test_compact_branch_receives_gradient():
    proto = stock_proto(False)
    compact = compact_proto(proto)
    data = torch.randn(2, 64, 8, 8, requires_grad=True)
    compact.cv2(data).square().mean().backward()
    branch = compact.cv2.conv
    assert branch.depthwise.weight.grad is not None
    assert branch.depthwise.weight.grad.abs().sum() > 0
    assert branch.pointwise.weight.grad is not None
    assert branch.pointwise.weight.grad.abs().sum() > 0
    assert data.grad is not None and data.grad.abs().sum() > 0


def test_mac_helpers_use_same_spatial_size():
    proto = stock_proto(False)
    compact = compact_proto(proto)
    dense = dense_macs(proto.cv2, 80, 80)
    compact_count = compact_macs(proto.cv2, 80, 80)
    assert dense == 64 * 64 * 9 * 80 * 80
    assert compact_count == 64 * 9 * 80 * 80 + 64 * 64 * 80 * 80
    assert compact_macs(compact.cv2, 80, 80) == compact_count
    assert compact_count < dense
