"""CXRNet-V10-Base: 100% from-scratch residual CNN with BlurPool, CBAM @ 14x14, DropPath & Dropout2d."""
from __future__ import annotations

import copy

import torch
from torch import nn
import torch.nn.functional as F


class BlurPool2d(nn.Module):
    """Anti-aliased strided downsampling via fixed 3x3 binomial kernel."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2 = torch.outer(k1, k1) / 16.0
        filt = k2.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        self.register_buffer("filt", filt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.filt, stride=2, padding=1, groups=self.channels)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention) built from scratch."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        ca = torch.sigmoid(
            self.fc2(F.relu(self.fc1(avg_p), inplace=True))
            + self.fc2(F.relu(self.fc1(max_p), inplace=True))
        ).view(x.shape[0], x.shape[1], 1, 1)
        x = x * ca

        cat = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        sa = torch.sigmoid(self.spatial(cat))
        return x * sa


class ResBlock(nn.Module):
    """3x3->3x3 residual block with BatchNorm and Stochastic Depth (DropPath)."""

    def __init__(self, cin: int, cout: int, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)
        self.proj = (
            None
            if cin == cout
            else nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, bias=False),
                nn.BatchNorm2d(cout),
            )
        )
        self.drop_path = float(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)), inplace=True)
        h = self.norm2(self.conv2(h))
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) < keep).to(h.dtype) / keep
            h = h * mask
        skip = x if self.proj is None else self.proj(x)
        return F.relu(h + skip, inplace=False)


class CXRNetV10(nn.Module):
    """Custom 5.64M-param single-channel binary CNN ending at 14x14 with CBAM."""

    def __init__(
        self,
        head_dropout: float = 0.35,
        spatial_dropout: float = 0.10,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            BlurPool2d(32),
            ResBlock(32, 48, drop_path=0.02),
            ResBlock(48, 48, drop_path=0.04),
        )
        self.stage2 = nn.Sequential(
            BlurPool2d(48),
            ResBlock(48, 96, drop_path=0.06),
            ResBlock(96, 96, drop_path=0.08),
        )
        self.stage3 = nn.Sequential(
            BlurPool2d(96),
            ResBlock(96, 192, drop_path=0.10),
            ResBlock(192, 192, drop_path=0.12),
            ResBlock(192, 192, drop_path=0.13),
            nn.Dropout2d(spatial_dropout),
        )
        # Stage 4 preserves 14x14 spatial resolution for finer lung localization & CBAM filtering
        self.stage4 = nn.Sequential(
            ResBlock(192, 320, drop_path=0.14),
            ResBlock(320, 320, drop_path=0.15),
            CBAM(320, reduction=8),
            nn.Dropout2d(spatial_dropout),
        )
        self.target_layer = self.stage4[2]
        self.drop = nn.Dropout(head_dropout)
        self.classifier = nn.Linear(320, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.stage4(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        pooled = feat.mean(dim=(2, 3))
        return self.classifier(self.drop(pooled)).flatten()


def build_model_v10(
    head_dropout: float = 0.35, spatial_dropout: float = 0.10
) -> CXRNetV10:
    return CXRNetV10(head_dropout=head_dropout, spatial_dropout=spatial_dropout)


class ModelEMA:
    """EMA over learnable parameters only (BN running stats refreshed cleanly on train)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for p_ema, p_src in zip(self.ema.parameters(), model.parameters()):
            p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


@torch.no_grad()
def refresh_bn_stats(model: nn.Module, batch_iter) -> bool:
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        model.eval()
        return False
    saved_mom = []
    for m in bns:
        saved_mom.append(m.momentum)
        m.reset_running_stats()
        m.momentum = None
    was_training = model.training
    model.train()
    try:
        for xb in batch_iter:
            model(xb)
    finally:
        for m, mom in zip(bns, saved_mom):
            m.momentum = mom
        model.train(was_training)
        model.eval()
    return True
