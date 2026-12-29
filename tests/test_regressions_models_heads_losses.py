"""Regression tests for bugs fixed in models, heads, and losses."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from autotimm.heads import (
    ASPP,
    FPN,
    DeepLabV3PlusHead,
    DetectionHead,
    MaskHead,
    YOLOXHead,
)
from autotimm.heads._heads import _decode_ltrb
from autotimm.losses import (
    CenternessLoss,
    FCOSLoss,
    FocalLoss,
    FocalLossPixelwise,
    GIoULoss,
    LossRegistry,
    MaskLoss,
)
from autotimm.models.csp_darknet import build_csp_darknet
from autotimm.models.yolox_pafpn import YOLOXPAFPN, build_yolox_pafpn
from autotimm.models.yolox_scheduler import YOLOXLRScheduler, _fit_phases
from autotimm.models.yolox_utils import load_yolox_pretrained


# ---------------------------------------------------------------------------
# 1. YOLOXPAFPN bottom-up concatenation & width scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_name", "channels"),
    [
        ("yolox-nano", (64, 128, 256)),
        ("yolox-tiny", (96, 192, 384)),
        ("yolox-s", (128, 256, 512)),
        ("yolox-m", (192, 384, 768)),
        ("yolox-l", (256, 512, 1024)),
        ("yolox-x", (320, 640, 1280)),
    ],
)
def test_yolox_pafpn_bottom_up_concat_matches_official_megvii(model_name, channels):
    """C3_n3 must take 2*C3 (bu_conv2(P3_out) cat P4_reduced) and C3_n4 must take 2*C4 (bu_conv1(N3) cat P5)."""
    pafpn = build_yolox_pafpn(model_name)
    c3, c4, c5 = channels

    assert pafpn.C3_n3.conv1.conv.in_channels == 2 * c3
    assert pafpn.C3_n3.conv3.conv.out_channels == c4
    assert pafpn.C3_n4.conv1.conv.in_channels == 2 * c4
    assert pafpn.C3_n4.conv3.conv.out_channels == c5

    features = {
        "dark3": torch.randn(1, c3, 16, 16),
        "dark4": torch.randn(1, c4, 8, 8),
        "dark5": torch.randn(1, c5, 4, 4),
    }
    outputs = pafpn(features)
    assert [o.shape for o in outputs] == [
        (1, c3, 16, 16),
        (1, c3, 8, 8),
        (1, c3, 4, 4),
    ]


def test_yolox_pafpn_width_scaling_default_and_explicit_in_channels():
    """YOLOXPAFPN(depth=0.33, width=0.50) scales default channels; explicit in_channels is not double-scaled."""
    pafpn_default = YOLOXPAFPN(depth=0.33, width=0.50)
    assert pafpn_default.in_channels == (128, 256, 512)
    assert pafpn_default.out_channels == 128

    pafpn_explicit = YOLOXPAFPN(depth=0.33, width=0.50, in_channels=(128, 256, 512))
    assert pafpn_explicit.in_channels == (128, 256, 512)
    assert pafpn_explicit.out_channels == 128

    features = {
        "dark3": torch.randn(1, 128, 16, 16),
        "dark4": torch.randn(1, 256, 8, 8),
        "dark5": torch.randn(1, 512, 4, 4),
    }
    for net in (pafpn_default, pafpn_explicit):
        outs = net(features)
        assert [o.shape for o in outs] == [
            (1, 128, 16, 16),
            (1, 128, 8, 8),
            (1, 128, 4, 4),
        ]


# ---------------------------------------------------------------------------
# 2. Detection losses (FCOSLoss, FocalLoss, GIoULoss, CenternessLoss)
# ---------------------------------------------------------------------------


def test_fcos_loss_background_targets_contribute_cls_loss_and_return_tensors():
    """All-background (-1) batches must still produce positive cls_loss with grad and Tensor zeros for reg/centerness."""
    loss_fn = FCOSLoss(num_classes=4)
    cls_preds = [torch.randn(2, 4, 4, 4, requires_grad=True)]
    reg_preds = [torch.rand(2, 4, 4, 4, requires_grad=True) + 1.0]
    cent_preds = [torch.randn(2, 1, 4, 4, requires_grad=True)]

    cls_targets = [torch.full((2, 4, 4), -1, dtype=torch.long)]
    reg_targets = [torch.zeros(2, 4, 4, 4)]
    cent_targets = [torch.zeros(2, 4, 4)]

    out = loss_fn(
        cls_preds, reg_preds, cent_preds, cls_targets, reg_targets, cent_targets
    )
    for key in ("cls_loss", "reg_loss", "centerness_loss", "total_loss"):
        assert isinstance(out[key], torch.Tensor), f"{key} must be a Tensor"
        assert torch.isfinite(out[key])

    assert out["cls_loss"].item() > 0.0
    assert out["reg_loss"].item() == pytest.approx(0.0)
    assert out["centerness_loss"].item() == pytest.approx(0.0)

    out["total_loss"].backward()
    assert cls_preds[0].grad is not None
    assert cls_preds[0].grad.abs().sum().item() > 0.0


def test_fcos_loss_single_normalization_for_cls_and_centerness():
    """Centerness must not be double-normalized and cls_loss must be normalized by num_pos."""
    loss_fn = FCOSLoss(num_classes=3, focal_alpha=0.25, focal_gamma=2.0)
    assert loss_fn.focal_loss.reduction == "sum"
    assert loss_fn.centerness_loss.reduction == "sum"

    cls_preds = [torch.zeros(1, 3, 2, 2)]
    reg_preds = [torch.ones(1, 4, 2, 2) * 5.0]
    cent_preds = [torch.zeros(1, 1, 2, 2)]

    # Two positive positions out of four
    cls_targets = [torch.tensor([[[0, 1], [-1, -1]]], dtype=torch.long)]
    reg_targets = [torch.ones(1, 4, 2, 2) * 5.0]
    cent_targets = [torch.tensor([[[0.5, 0.5], [0.0, 0.0]]])]

    out = loss_fn(
        cls_preds, reg_preds, cent_preds, cls_targets, reg_targets, cent_targets
    )
    # BCEWithLogits(0.0, 0.5) = ln(2); summed over 2 positives then / 2 == ln(2)
    expected_cent = F.binary_cross_entropy_with_logits(
        torch.zeros(2), torch.full((2,), 0.5), reduction="mean"
    )
    assert out["centerness_loss"].item() == pytest.approx(
        expected_cent.item(), abs=1e-6
    )

    # Check dense cls loss normalized by num_pos=2
    dense = torch.zeros(1, 3, 2, 2)
    dense[0, 0, 0, 0] = 1.0
    dense[0, 1, 0, 1] = 1.0
    expected_cls = (
        FocalLoss(alpha=0.25, gamma=2.0, reduction="sum")(cls_preds[0], dense) / 2.0
    )
    assert out["cls_loss"].item() == pytest.approx(expected_cls.item(), abs=1e-6)


def test_fcos_loss_reg_loss_clamps_negative_ltrb():
    """Negative LTRB predictions/targets must never produce negative IoU loss or IoU > 1."""
    loss_fn = FCOSLoss(num_classes=2)
    pred = torch.tensor([[-5.0, -5.0, -5.0, -5.0], [-2.0, 3.0, 4.0, -1.0]])
    target = torch.tensor([[-5.0, -5.0, -5.0, -5.0], [2.0, 3.0, 4.0, 5.0]])
    reg_loss = loss_fn._compute_reg_loss(pred, target)
    assert torch.isfinite(reg_loss)
    assert reg_loss.item() >= 0.0


def test_giou_loss_clamps_inverted_boxes():
    """Inverted boxes (x2 < x1 or y2 < y1) must not produce negative areas or invalid GIoU."""
    giou_loss = GIoULoss(reduction="none")
    pred = torch.tensor([[20.0, 20.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    target = torch.tensor([[15.0, 15.0, 5.0, 5.0], [10.0, 10.0, 0.0, 0.0]])
    loss = giou_loss(pred, target)
    assert torch.isfinite(loss).all()
    assert (loss >= 0.0).all()
    assert (loss <= 2.0 + 1e-5).all()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_focal_loss_empty_inputs(reduction):
    """Empty inputs must return finite zero tensors without NaN."""
    loss_fn = FocalLoss(reduction=reduction)
    empty_2d = torch.empty(0, 5, requires_grad=True)
    targets_2d = torch.empty(0, dtype=torch.long)
    out = loss_fn(empty_2d, targets_2d)
    assert torch.isfinite(out).all()
    if reduction == "none":
        assert out.shape == (0,)
    else:
        assert out.ndim == 0
        assert out.item() == 0.0

    empty_4d = torch.empty(0, 5, 4, 4, requires_grad=True)
    targets_4d = torch.empty(0, 4, 4, dtype=torch.long)
    out_4d = loss_fn(empty_4d, targets_4d)
    assert torch.isfinite(out_4d).all()
    if reduction == "none":
        assert out_4d.shape == (0,)
    else:
        assert out_4d.ndim == 0


def test_focal_loss_reduction_none_preserves_shape_with_ignored_indices():
    """With reduction='none' and -1 ignored targets, output shape matches input batch with 0 at ignored positions."""
    loss_fn = FocalLoss(reduction="none")
    inputs = torch.randn(5, 4, requires_grad=True)
    targets = torch.tensor([0, -1, 2, -1, 3], dtype=torch.long)
    out = loss_fn(inputs, targets)
    assert out.shape == (5,)
    assert out[1].item() == 0.0
    assert out[3].item() == 0.0
    assert out[0].item() > 0.0
    assert out[2].item() > 0.0
    assert out[4].item() > 0.0
    out.sum().backward()
    assert inputs.grad is not None
    assert inputs.grad[1].abs().sum().item() == 0.0
    assert inputs.grad[0].abs().sum().item() > 0.0

    # All-ignored case
    all_ignored = torch.full((5,), -1, dtype=torch.long)
    out_ignored = loss_fn(inputs.detach(), all_ignored)
    assert out_ignored.shape == (5,)
    assert torch.equal(out_ignored, torch.zeros(5))


def test_centerness_loss_non_contiguous_tensors():
    """CenternessLoss must accept non-contiguous pred, target, and weights without crashing."""
    loss_fn = CenternessLoss(reduction="mean")
    pred = torch.randn(4, 3).transpose(0, 1)  # non-contiguous
    target = torch.rand(4, 3).transpose(0, 1)  # non-contiguous
    weights = torch.rand(4, 3).transpose(0, 1)  # non-contiguous
    assert not pred.is_contiguous()

    loss = loss_fn(pred, target, weights=weights)
    assert torch.isfinite(loss)
    assert loss.ndim == 0


# ---------------------------------------------------------------------------
# 3. Heads (DetectionHead, YOLOXHead, MaskHead, ASPP, FPN, _decode_ltrb)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strides", [(8, 16, 32), (8, 16, 32, 64, 128), (4, 8, 16, 32, 64, 128)]
)
def test_detection_and_yolox_heads_scale_count_matches_strides(strides):
    """self.scales must match len(self.strides), not a hardcoded 5."""
    det_head = DetectionHead(
        in_channels=32, num_classes=4, num_convs=1, num_groups=4, strides=strides
    )
    yolox_head = YOLOXHead(
        in_channels=32, num_classes=4, num_convs=1, num_groups=4, strides=strides
    )
    assert len(det_head.scales) == len(strides)
    assert len(yolox_head.scales) == len(strides)


def test_detection_head_forward_single_uses_unclamped_stride():
    """forward_single must look up stride using the unclamped scale_idx."""
    head = DetectionHead(
        in_channels=32,
        num_classes=4,
        num_convs=1,
        num_groups=4,
        strides=(8, 16, 32, 64, 128),
    )
    # Force fewer ScaleModules than strides to directly test unclamped stride lookup
    head.scales = nn.ModuleList(list(head.scales[:2]))
    feat = torch.randn(1, 32, 4, 4)

    with torch.no_grad():
        _, reg_lvl1, _ = head.forward_single(feat, scale_idx=1)
        _, reg_lvl4, _ = head.forward_single(feat, scale_idx=4)

    # Both use scales[1], but stride 128 vs 16 => exact 8x ratio
    ratio = reg_lvl4 / reg_lvl1
    assert torch.allclose(ratio, torch.full_like(ratio, 128.0 / 16.0), rtol=1e-4)


@pytest.mark.parametrize("stride", [8.0, 16.0, 32.0, 64.0, 128.0])
def test_decode_ltrb_float16_does_not_overflow(stride):
    """_decode_ltrb in float16 must clamp logits dynamically so exp(logit) * stride stays finite."""
    logits = torch.tensor([0.0, 5.0, 10.0, 50.0, 100.0], dtype=torch.float16)
    decoded = _decode_ltrb(logits, stride)
    assert decoded.dtype == torch.float16
    assert torch.isfinite(decoded).all()
    assert (decoded > 0).all()


def test_mask_head_interpolates_when_output_differs_from_mask_size():
    """MaskHead must resize output to (mask_size, mask_size) when deconv output size differs."""
    head = MaskHead(
        in_channels=16, num_classes=5, hidden_channels=16, num_convs=1, mask_size=28
    )
    # 7x7 -> deconv -> 14x14 != 28x28 => interpolated to 28x28
    out = head(torch.randn(3, 16, 7, 7))
    assert out.shape == (3, 5, 28, 28)

    # 10x10 -> deconv -> 20x20 != 28x28 => interpolated to 28x28
    out2 = head(torch.randn(2, 16, 10, 10))
    assert out2.shape == (2, 5, 28, 28)


def test_aspp_batch_size_one_training_mode_preserves_state_dict_and_grads():
    """ASPP must work with batch_size=1 in training mode without changing state_dict keys."""
    aspp = ASPP(in_channels=32, out_channels=16, dilation_rates=(2, 4))
    expected_keys = set(aspp.state_dict().keys())
    assert "global_pool.2.running_mean" in expected_keys
    assert "global_pool.2.weight" in expected_keys

    aspp.train()
    x = torch.randn(1, 32, 8, 8, requires_grad=True)
    out = aspp(x)
    assert out.shape == (1, 16, 8, 8)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None
    assert aspp.global_pool[1].weight.grad is not None
    assert set(aspp.state_dict().keys()) == expected_keys

    # DeepLabV3PlusHead end-to-end with batch_size=1 in train mode
    head = DeepLabV3PlusHead(
        in_channels_list=[16, 32, 64, 128],
        num_classes=5,
        aspp_out_channels=16,
        decoder_channels=16,
        dilation_rates=(2, 4),
    )
    head.train()
    feats = [
        torch.randn(1, 16, 16, 16, requires_grad=True),
        torch.randn(1, 32, 8, 8),
        torch.randn(1, 64, 4, 4),
        torch.randn(1, 128, 4, 4, requires_grad=True),
    ]
    seg_out = head(feats)
    assert seg_out.shape == (1, 5, 16, 16)
    seg_out.sum().backward()
    assert feats[0].grad is not None
    assert feats[-1].grad is not None


@pytest.mark.parametrize("activation", ["silu", "relu"])
def test_yolox_head_distinct_activation_modules(activation):
    """Each conv block in YOLOXHead must own a distinct activation nn.Module instance."""
    head = YOLOXHead(
        in_channels=32,
        num_classes=4,
        num_convs=2,
        num_groups=4,
        activation=activation,
    )
    act_type = nn.SiLU if activation == "silu" else nn.ReLU
    act_modules = []
    # Collect from stem_conv + 2 cls_convs + 2 reg_convs = 5 blocks
    for block in [head.stem_conv, *head.cls_convs, *head.reg_convs]:
        acts = [m for m in block if isinstance(m, act_type)]
        assert len(acts) == 1
        act_modules.append(acts[0])

    assert len(act_modules) == 5
    assert len({id(m) for m in act_modules}) == 5


def test_fpn_extra_levels_no_relu_on_returned_p6_p7():
    """FPN must apply ReLU only between P6 and P7, not to the returned P6/P7 feature maps."""
    torch.manual_seed(0)
    fpn = FPN(in_channels_list=[16, 32, 64], out_channels=16, num_extra_levels=2)
    feats = [
        torch.randn(1, 16, 32, 32),
        torch.randn(1, 32, 16, 16),
        torch.randn(1, 64, 8, 8),
    ]
    outs = fpn(feats)
    assert len(outs) == 5
    p5, p6, p7 = outs[2], outs[3], outs[4]

    # P6 and P7 should not be ReLU-clipped (both should contain negative values)
    assert (p6 < 0).any()
    assert (p7 < 0).any()

    # Exact match: P6 = extra_convs[0](P5), P7 = extra_convs[1](relu(P6))
    expected_p6 = fpn.extra_convs[0](p5)
    expected_p7 = fpn.extra_convs[1](F.relu(expected_p6))
    assert torch.allclose(p6, expected_p6)
    assert torch.allclose(p7, expected_p7)


# ---------------------------------------------------------------------------
# 4. Segmentation losses (FocalLossPixelwise, MaskLoss)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_focal_loss_pixelwise_all_ignored_no_nan(reduction):
    """All-ignored targets must return finite zero loss (never NaN) and support backward."""
    loss_fn = FocalLossPixelwise(ignore_index=255, reduction=reduction)
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    targets = torch.full((2, 8, 8), 255, dtype=torch.long)

    out = loss_fn(logits, targets)
    assert torch.isfinite(out).all()
    if reduction == "none":
        assert out.shape == (2, 8, 8)
        assert torch.equal(out, torch.zeros(2, 8, 8))
    else:
        assert out.ndim == 0
        assert out.item() == 0.0

    out.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_pixelwise_reduction_none_shape_and_zeros():
    """FocalLossPixelwise with reduction='none' must return [B, H, W] with 0 at ignored pixels."""
    loss_fn = FocalLossPixelwise(ignore_index=255, reduction="none")
    logits = torch.randn(2, 4, 6, 6, requires_grad=True)
    targets = torch.randint(0, 4, (2, 6, 6))
    targets[0, :2, :2] = 255
    targets[1, 3:, 3:] = 255

    out = loss_fn(logits, targets)
    assert out.shape == (2, 6, 6)
    assert (out[targets == 255] == 0.0).all()
    assert (out[targets != 255] > 0.0).all()
    out.sum().backward()
    assert logits.grad is not None


@pytest.mark.parametrize(
    "target_dtype", [torch.int64, torch.uint8, torch.bool, torch.float32]
)
def test_mask_loss_empty_and_non_float_targets(target_dtype):
    """MaskLoss must handle empty inputs without NaN and cast target_masks to pred_masks.dtype."""
    loss_fn = MaskLoss(reduction="mean")

    # Empty input
    empty_pred = torch.empty(0, 14, 14, requires_grad=True)
    empty_target = torch.empty(0, 14, 14, dtype=target_dtype)
    empty_loss = loss_fn(empty_pred, empty_target)
    assert torch.isfinite(empty_loss)
    assert empty_loss.item() == 0.0
    empty_loss.backward()
    assert empty_pred.grad is not None

    # Non-empty with non-float target dtype
    pred = torch.randn(3, 14, 14, requires_grad=True)
    target = torch.randint(0, 2, (3, 14, 14)).to(dtype=target_dtype)
    loss = loss_fn(pred, target)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    loss.backward()
    assert pred.grad is not None


# ---------------------------------------------------------------------------
# 5. LossRegistry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_loss", [nn.MSELoss(), lambda x, y: x, "not_a_class", 123, None]
)
def test_loss_registry_rejects_non_class_with_value_error(bad_loss):
    """register_loss must raise ValueError (not TypeError) for non-class arguments."""
    registry = LossRegistry()
    with pytest.raises(ValueError, match="subclass of nn.Module"):
        registry.register_loss("bad", bad_loss)


def test_loss_registry_override_alias_name():
    """Registering a custom loss under an existing alias name must supersede the alias."""

    class CustomCE(nn.Module):
        def forward(self, x, y):
            return x.sum() * 0.0

    registry = LossRegistry()
    assert isinstance(registry.get_loss("ce"), nn.CrossEntropyLoss)

    registry.register_loss("ce", CustomCE)
    loss = registry.get_loss("ce")
    assert isinstance(loss, CustomCE)


# ---------------------------------------------------------------------------
# 6. YOLOX scheduler & pretrained utils
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_epochs", [0, -1, -10])
def test_fit_phases_and_scheduler_reject_non_positive_total_epochs(bad_epochs):
    """total_epochs <= 0 must raise ValueError instead of ZeroDivisionError."""
    with pytest.raises(ValueError, match="total_epochs must be positive"):
        _fit_phases(bad_epochs, 0, 0)

    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="total_epochs must be positive"):
        YOLOXLRScheduler(opt, total_epochs=bad_epochs, warmup_epochs=0, no_aug_epochs=0)


def test_fit_phases_zero_warmup_and_no_aug():
    """warmup_epochs=0 and no_aug_epochs=0 with positive total_epochs works cleanly."""
    assert _fit_phases(10, 0, 0) == (0, 0)
    assert _fit_phases(1, 0, 0) == (0, 0)


@pytest.mark.parametrize("bad_source", [False, "", "   "])
def test_load_yolox_pretrained_rejects_false_and_empty_source(bad_source):
    """load_yolox_pretrained must raise ValueError for source=False or empty string."""
    backbone = build_csp_darknet("yolox-tiny")
    neck = build_yolox_pafpn("yolox-tiny")
    with pytest.raises(ValueError):
        load_yolox_pretrained(backbone, neck, "yolox-tiny", source=bad_source)
