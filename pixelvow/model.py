"""Dual-Stream U-Net (RGB MobileNetV3-Small + Forensic ELA/SRM Stream) and Focal+Dice Loss."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ForensicEncoder(nn.Module):
    """Lightweight multi-scale CNN encoder for ELA + SRM noise residual maps."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(ConvBNAct(in_channels, 16, 3, stride=2), ConvBNAct(16, 16, 3, stride=1))  # /2
        self.stage2 = nn.Sequential(ConvBNAct(16, 24, 3, stride=2), ConvBNAct(24, 24, 3, stride=1))  # /4
        self.stage3 = nn.Sequential(ConvBNAct(24, 48, 3, stride=2), ConvBNAct(48, 48, 3, stride=1))  # /8
        self.stage4 = nn.Sequential(ConvBNAct(48, 96, 3, stride=2), ConvBNAct(96, 96, 3, stride=1))  # /16

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_ch + skip_ch, out_ch, kernel_size=3)
        self.conv2 = ConvBNAct(out_ch, out_ch, kernel_size=3)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class DualStreamUNet(nn.Module):
    """Dual-stream segmentation model fusing RGB semantics with ELA/SRM forensic residuals."""

    def __init__(self, pretrained_rgb: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_rgb else None
        backbone = mobilenet_v3_small(weights=weights).features
        # Extract MobileNetV3-Small stages at strides /2, /4, /8, /16
        self.rgb_s1 = backbone[:1]   # out: 16 ch, /2
        self.rgb_s2 = backbone[1:2]  # out: 16 ch, /4
        self.rgb_s3 = backbone[2:4]  # out: 24 ch, /8
        self.rgb_s4 = backbone[4:9]  # out: 48 ch, /16

        self.forensic_encoder = ForensicEncoder(in_channels=3)

        # Fuse RGB + Forensic features at each scale
        self.fuse4 = ConvBNAct(48 + 96, 128, kernel_size=1)
        self.fuse3 = ConvBNAct(24 + 48, 64, kernel_size=1)
        self.fuse2 = ConvBNAct(16 + 24, 40, kernel_size=1)
        self.fuse1 = ConvBNAct(16 + 16, 24, kernel_size=1)

        # U-Net Decoder
        self.dec3 = DecoderBlock(128, 64, 64)
        self.dec2 = DecoderBlock(64, 40, 40)
        self.dec1 = DecoderBlock(40, 24, 24)

        self.seg_head = nn.Sequential(
            ConvBNAct(24, 16, kernel_size=3),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r1 = self.rgb_s1(rgb)
        r2 = self.rgb_s2(r1)
        r3 = self.rgb_s3(r2)
        r4 = self.rgb_s4(r3)

        n1, n2, n3, n4 = self.forensic_encoder(forensic)

        f4 = self.fuse4(torch.cat([r4, n4], dim=1))
        f3 = self.fuse3(torch.cat([r3, n3], dim=1))
        f2 = self.fuse2(torch.cat([r2, n2], dim=1))
        f1 = self.fuse1(torch.cat([r1, n1], dim=1))

        d3 = self.dec3(f4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        mask_logits = F.interpolate(self.seg_head(d1), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        cls_logit = self.cls_head(f4)
        return mask_logits, cls_logit


class FocalDiceLoss(nn.Module):
    """Combined Focal Loss + Soft Dice Loss for severe pixel class imbalance (98% authentic vs 2% forged)."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, dice_weight: float = 1.0, cls_weight: float = 0.25) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight

    def forward(
        self,
        mask_logits: torch.Tensor,
        cls_logit: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # Pixel-wise Binary Focal Loss
        bce = F.binary_cross_entropy_with_logits(mask_logits, targets, reduction="none")
        probs = torch.sigmoid(mask_logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal_loss = (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()

        # Soft Dice Loss
        smooth = 1e-5
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice_loss = (1.0 - (2.0 * intersection + smooth) / (union + smooth)).mean()

        # Document-level tampering classification loss
        doc_targets = (targets_flat.max(dim=1, keepdim=True).values > 0.5).float()
        cls_loss = F.binary_cross_entropy_with_logits(cls_logit, doc_targets)

        return focal_loss + self.dice_weight * dice_loss + self.cls_weight * cls_loss
