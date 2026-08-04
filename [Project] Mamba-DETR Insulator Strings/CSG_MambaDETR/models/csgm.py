"""
CSGM: Cross-Scale Guidance Module

Uses high-level insulator semantics to actively guide shallow defect detail features
through a gated attention mechanism, alleviating feature vanishing for small targets.

Deployed at P3, P4, P5 levels in a cascaded manner.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel attention module."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention module."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(attn))


class GatedAttentionBlock(nn.Module):
    """Gated attention: high-level features gate shallow features.

    High-level feature H guides shallow feature S:
        S' = S ⊙ (σ(W_g * [S, H_up]) + 1)
    where σ is sigmoid, ⊙ is element-wise multiplication.
    The residual connection (+1) ensures features are at minimum preserved.
    """
    def __init__(self, shallow_dim, high_dim, hidden_dim=256):
        super().__init__()
        self.shallow_proj = nn.Conv2d(shallow_dim, hidden_dim, 1, bias=False)
        self.high_proj = nn.Conv2d(high_dim, hidden_dim, 1, bias=False)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, 3, padding=1, bias=False),
        )
        self.gate_act = nn.Sigmoid()
        self.channel_attn = ChannelAttention(shallow_dim)
        self.out_proj = nn.Conv2d(shallow_dim, shallow_dim, 1, bias=False)

    def forward(self, shallow_feat, high_feat):
        """
        Args:
            shallow_feat: [B, C_s, H, W] shallow detail features
            high_feat: [B, C_h, H_h, W_h] high-level semantic features
        Returns:
            [B, C_s, H, W] guided features
        """
        # Upsample high features to match shallow resolution
        if high_feat.shape[2:] != shallow_feat.shape[2:]:
            high_feat = F.interpolate(high_feat, size=shallow_feat.shape[2:],
                                       mode='bilinear', align_corners=False)

        # Project to common dimension
        s_proj = self.shallow_proj(shallow_feat)  # [B, hidden, H, W]
        h_proj = self.high_proj(high_feat)         # [B, hidden, H, W]

        # Compute gate: σ(W * [s, h])
        gate_input = torch.cat([s_proj, h_proj], dim=1)  # [B, 2*hidden, H, W]
        gate = self.gate_act(self.gate_conv(gate_input))  # [B, 1, H, W]

        # Apply gated guidance: S' = S ⊙ (gate + 1) + channel_attention(S) ⊙ S
        guided = shallow_feat * (gate + 1.0)
        ca = self.channel_attn(shallow_feat)
        guided = guided + guided * ca

        # Output projection
        out = self.out_proj(guided)
        return out


class CSGM(nn.Module):
    """Cross-Scale Guidance Module.

    Deployed at P3, P4, P5 levels. Each level uses features from the next higher
    level as semantic guidance. The deepest level (P5) uses its own features
    enhanced by self-attention.

    Args:
        in_channels: list of input channels [C_P3, C_P4, C_P5]
        hidden_dim: hidden dimension for gated attention
        deploy_levels: which levels to deploy CSGM at
    """
    def __init__(self,
                 in_channels=[192, 384, 768],
                 hidden_dim=256,
                 deploy_levels=['P3', 'P4', 'P5']):
        super().__init__()
        self.deploy_levels = deploy_levels
        num_levels = len(in_channels)

        self.guide_blocks = nn.ModuleList()
        for i in range(num_levels):
            if i < num_levels - 1:
                # Current level guided by higher level
                guide = GatedAttentionBlock(
                    shallow_dim=in_channels[i],
                    high_dim=in_channels[i + 1],
                    hidden_dim=hidden_dim,
                )
            else:
                # Highest level: self-enhancement
                guide = GatedAttentionBlock(
                    shallow_dim=in_channels[i],
                    high_dim=in_channels[i],
                    hidden_dim=hidden_dim,
                )
            self.guide_blocks.append(guide)

        # Input projection to unify channels before output
        self.input_projs = nn.ModuleList([
            nn.Conv2d(in_channels[i], hidden_dim, 1, bias=False)
            for i in range(num_levels)
        ])

    def forward(self, features):
        """
        Args:
            features: list of feature maps [P3, P4, P5],
                      each [B, C, H_i, W_i]
        Returns:
            list of guided features [B, hidden_dim, H_i, W_i]
        """
        assert len(features) == len(self.guide_blocks), \
            f"Expected {len(self.guide_blocks)} features, got {len(features)}"

        num_levels = len(features)
        outs = []

        for i in range(num_levels):
            shallow = features[i]
            if i < num_levels - 1:
                high = features[i + 1]
            else:
                high = features[i]  # Self-guidance at P5

            guided = self.guide_blocks[i](shallow, high)
            guided = self.input_projs[i](guided)
            outs.append(guided)

        return outs  # [P3', P4', P5'] each [B, hidden_dim, H_i, W_i]
