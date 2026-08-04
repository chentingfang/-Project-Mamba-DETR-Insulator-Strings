"""
VMamba Backbone with DA-SS2D for CSG-MambaDETR

Based on VMamba-T architecture with Direction-Aware SS2D mechanism.
Hierarchical structure: Stem → Stage1 → Stage2 → Stage3 → Stage4
Outputs multi-scale features P3 (stride 8), P4 (stride 16), P5 (stride 32).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .da_ss2d import DA_SS2D


class LayerNorm2d(nn.Module):
    """LayerNorm for channels."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        # x: [B, C, H, W]
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class PatchEmbed(nn.Module):
    """Patch embedding via strided convolution."""
    def __init__(self, in_chans=3, embed_dim=96, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                              stride=patch_size, bias=True)
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class PatchMerging(nn.Module):
    """Patch merging for downsampling (VMamba-style)."""
    def __init__(self, dim, out_dim, norm_layer=LayerNorm2d):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.norm = norm_layer(dim * 4)
        self.reduction = nn.Linear(dim * 4, out_dim, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        if H % 2 != 0 or W % 2 != 0:
            x = F.pad(x, (0, W % 2, 0, H % 2))

        x0 = x[:, :, 0::2, 0::2]  # top-left
        x1 = x[:, :, 1::2, 0::2]  # bottom-left
        x2 = x[:, :, 0::2, 1::2]  # top-right
        x3 = x[:, :, 1::2, 1::2]  # bottom-right
        x = torch.cat([x0, x1, x2, x3], dim=1)  # [B, 4C, H/2, W/2]

        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)  # [B, H/2, W/2, 4C]
        x = self.reduction(x)      # [B, H/2, W/2, out_dim]
        x = x.permute(0, 3, 1, 2)  # [B, out_dim, H/2, W/2]
        return x


class DA_VSSBlock(nn.Module):
    """Direction-Aware VSS Block for VMamba backbone.

    Structure similar to VMamba's VSSBlock but uses DA_SS2D instead of SS2D.
    """
    def __init__(self,
                 dim: int,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 num_directions: int = 6,
                 drop_path: float = 0.):
        super().__init__()
        self.dim = dim

        # Layer norms
        self.norm1 = LayerNorm2d(dim)
        self.norm2 = LayerNorm2d(dim)

        # DA-SS2D module (replaces SS2D)
        self.da_ss2d = DA_SS2D(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            num_directions=num_directions,
        )

        # MLP
        mlp_ratio = 4.0
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(mlp_hidden, dim, 1, bias=True),
        )

        # Drop path
        self.drop_path = nn.Identity()
        if drop_path > 0.:
            self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        # DA-SS2D path
        x = self.norm1(x)
        # DA_SS2D expects [B, C, H, W] and returns [B, C, H, W]
        x = self.da_ss2d(x)
        x = self.drop_path(x)
        x = x + shortcut

        # MLP path
        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.drop_path(x)
        x = x + shortcut

        return x


class DropPath(nn.Module):
    """Stochastic Depth (DropPath)."""
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class VMambaBackbone(nn.Module):
    """VMamba-T backbone with DA-SS2D for CSG-MambaDETR.

    Four-stage hierarchical structure with progressive downsampling.

    Configuration (VMamba-T):
        Stem: 4×4 conv, stride 4 → H/4 × W/4, C=96
        Stage1: 2 × DA-VSS, C=96, stride 4
        Stage2: 2 × DA-VSS + patch merge, C=192, stride 8  → P3
        Stage3: 9 × DA-VSS + patch merge, C=384, stride 16 → P4
        Stage4: 2 × DA-VSS + patch merge, C=768, stride 32 → P5

    Args:
        depths: number of DA-VSS blocks per stage
        dims: channel dimensions per stage
        d_state: SSM state dimension
        drop_path_rate: stochastic depth rate
        out_indices: which stages to output (1-indexed)
        pretrained: path to pretrained weights (optional)
    """
    def __init__(self,
                 depths=[2, 2, 9, 2],
                 dims=[96, 192, 384, 768],
                 d_state=16,
                 d_conv=4,
                 expand=2,
                 num_directions=6,
                 drop_path_rate=0.1,
                 out_indices=[1, 2, 3],
                 pretrained=None):
        super().__init__()
        self.out_indices = out_indices
        self.num_stages = len(depths)

        # Stem: patch embedding (4× down)
        self.stem = PatchEmbed(in_chans=3, embed_dim=dims[0], patch_size=4)

        # Build stages
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cur = 0

        for i in range(self.num_stages):
            # Stage blocks
            stage_blocks = nn.ModuleList()
            for j in range(depths[i]):
                block = DA_VSSBlock(
                    dim=dims[i],
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    num_directions=num_directions,
                    drop_path=dpr[cur + j],
                )
                stage_blocks.append(block)
            self.stages.append(stage_blocks)
            cur += depths[i]

            # Downsample (patch merging) after each stage except the last
            if i < self.num_stages - 1:
                downsample = PatchMerging(dim=dims[i], out_dim=dims[i + 1])
            else:
                downsample = None
            self.downsamples.append(downsample)

        # Output normalization layers
        self.out_norms = nn.ModuleList()
        for i in out_indices:
            self.out_norms.append(LayerNorm2d(dims[i]))

        # Load pretrained weights if provided
        if pretrained is not None:
            self._load_pretrained(pretrained)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.Conv2d,)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _load_pretrained(self, pretrained_path):
        """Load VMamba pretrained weights, mapping standard SS2D params to DA-SS2D."""
        if isinstance(pretrained_path, str):
            state_dict = torch.load(pretrained_path, map_location='cpu')
            if 'model' in state_dict:
                state_dict = state_dict['model']
            # Try loading with strict=False to handle DA-SS2D param differences
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print(f"[VMamba] Loaded pretrained weights from {pretrained_path}")
            print(f"  Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")

    def forward(self, x: torch.Tensor):
        """Forward pass.

        Args:
            x: [B, 3, H, W] input image
        Returns:
            list of feature maps at out_indices
        """
        # Stem
        x = self.stem(x)  # [B, C1, H/4, W/4]

        outs = []
        for i in range(self.num_stages):
            # Apply stage blocks
            for blk in self.stages[i]:
                x = blk(x)

            if i in self.out_indices:
                out = self.out_norms[self.out_indices.index(i)](x)
                outs.append(out)

            # Downsample
            if self.downsamples[i] is not None:
                x = self.downsamples[i](x)

        return outs  # [P3, P4, P5] = [stride8, stride16, stride32]


def build_vmamba_backbone(config: dict) -> VMambaBackbone:
    """Build VMamba backbone from config."""
    return VMambaBackbone(
        depths=config.get('backbone_depths', [2, 2, 9, 2]),
        dims=config.get('backbone_dims', [96, 192, 384, 768]),
        d_state=config.get('da_ss2d', {}).get('d_state', 16),
        d_conv=4,
        expand=2,
        num_directions=config.get('da_ss2d', {}).get('num_directions', 6),
        out_indices=config.get('out_indices', [1, 2, 3]),
        pretrained=config.get('pretrained_path', None),
    )
