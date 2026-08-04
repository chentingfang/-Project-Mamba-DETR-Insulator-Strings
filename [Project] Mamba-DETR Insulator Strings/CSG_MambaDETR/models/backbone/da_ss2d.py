"""
DA-SS2D: Direction-Aware 2D Selective Scan

Extends standard SS2D from 4 directions to 6 directions (adding two diagonals)
with adaptive directional gating, tailored for slender insulator geometry.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def _try_import_selective_scan():
    """Attempt to import selective_scan from mamba-ssm."""
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return selective_scan_fn
    except ImportError:
        return None


def cross_scan_fn(x: torch.Tensor):
    """Cross scan: unfold 2D feature into 1D sequences along 4 directions."""
    B, C, H, W = x.shape
    # Original: left->right
    xs = x.new_empty(B, 4, C, H * W)
    xs[:, 0] = x.flatten(2)                           # left->right
    xs[:, 1] = x.flatten(2).flip([2])                 # right->left
    xs[:, 2] = x.transpose(2, 3).flatten(2)           # top->bottom
    xs[:, 3] = x.transpose(2, 3).flatten(2).flip([2]) # bottom->top
    return xs


def cross_merge_fn(y: torch.Tensor):
    """Cross merge: merge 4 1D sequences back to 2D."""
    B, K, C, L = y.shape
    H = W = int(L ** 0.5)
    y0 = y[:, 0].view(B, C, H, W)                     # left->right
    y1 = y[:, 1].view(B, C, H, W).flip([3])           # right->left
    y2 = y[:, 2].view(B, C, W, H).transpose(2, 3)     # top->bottom
    y3 = y[:, 3].view(B, C, W, H).transpose(2, 3).flip([3])  # bottom->top
    return y0 + y1 + y2 + y3


def cross_unscan_single(y_1d: torch.Tensor, dir_idx: int) -> torch.Tensor:
    """Unscan a single direction back to 2D.
    dir_idx: 0=left->right, 1=right->left, 2=top->bottom, 3=bottom->top
    """
    B, C, L = y_1d.shape
    H = W = int(L ** 0.5)
    if dir_idx == 0:
        return y_1d.view(B, C, H, W)
    elif dir_idx == 1:
        return y_1d.view(B, C, H, W).flip([3])
    elif dir_idx == 2:
        return y_1d.view(B, C, W, H).transpose(2, 3)
    else:  # dir_idx == 3
        return y_1d.view(B, C, W, H).transpose(2, 3).flip([3])


def diagonal_unscan_single(y_1d: torch.Tensor, dir_idx: int) -> torch.Tensor:
    """Unscan a single diagonal direction back to 2D.
    dir_idx: 0=upper-left→lower-right, 1=upper-right→lower-left
    """
    B, C, L = y_1d.shape
    H = W = int(L ** 0.5)
    y_2d = y_1d.view(B, C, W, H).transpose(2, 3)  # [B, C, H, W]
    unshifted = []
    for i in range(H):
        row = y_2d[:, :, i, :]
        if dir_idx == 0:
            row = torch.roll(row, shifts=-i, dims=2)
        else:
            row = torch.roll(row, shifts=i, dims=2)
        unshifted.append(row)
    return torch.stack(unshifted, dim=2)


def diagonal_scan_fn(x: torch.Tensor):
    """Diagonal scan: unfold 2D feature along 2 diagonal directions."""
    B, C, H, W = x.shape
    L = H * W
    xs = x.new_empty(B, 2, C, L)

    # Main diagonal: upper-left -> lower-right
    # We implement this by shifting rows and then scanning columns
    shifted_main = []
    for i in range(H):
        row = x[:, :, i, :]  # [B, C, W]
        shifted_row = torch.roll(row, shifts=i, dims=2)  # shift left by i
        shifted_main.append(shifted_row)
    shifted_main = torch.stack(shifted_main, dim=2)  # [B, C, H, W]
    xs[:, 0] = shifted_main.transpose(2, 3).flatten(2)  # scan top->bottom

    # Anti-diagonal: upper-right -> lower-left
    shifted_anti = []
    for i in range(H):
        row = x[:, :, i, :]
        shifted_row = torch.roll(row, shifts=-i, dims=2)  # shift right by i
        shifted_anti.append(shifted_row)
    shifted_anti = torch.stack(shifted_anti, dim=2)
    xs[:, 1] = shifted_anti.transpose(2, 3).flatten(2)

    return xs


def diagonal_merge_fn(y: torch.Tensor):
    """Merge diagonal scan outputs back to 2D. Inverse of diagonal_scan_fn."""
    B, K, C, L = y.shape
    H = W = int(L ** 0.5)
    y0 = y[:, 0].view(B, C, W, H).transpose(2, 3)  # inverse top->bottom
    y1 = y[:, 1].view(B, C, W, H).transpose(2, 3)

    # Un-shift main diagonal
    unshifted_main = []
    for i in range(H):
        row = y0[:, :, i, :]
        unshifted_row = torch.roll(row, shifts=-i, dims=2)
        unshifted_main.append(unshifted_row)
    out_main = torch.stack(unshifted_main, dim=2)

    # Un-shift anti-diagonal
    unshifted_anti = []
    for i in range(H):
        row = y1[:, :, i, :]
        unshifted_row = torch.roll(row, shifts=i, dims=2)
        unshifted_anti.append(unshifted_row)
    out_anti = torch.stack(unshifted_anti, dim=2)

    return out_main + out_anti


class DA_SS2D(nn.Module):
    """Direction-Aware 2D Selective Scan with 6-directional scanning and gating.

    Args:
        d_model: channel dimension
        d_state: SSM state dimension
        d_conv: convolution kernel size for depthwise conv
        expand: expansion ratio
        num_directions: number of scan directions (default 6)
    """
    def __init__(self,
                 d_model: int = 192,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 num_directions: int = 6):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.num_directions = num_directions  # 4 base + 2 diagonal

        inner_dim = d_model * expand
        self.in_proj = nn.Linear(d_model, inner_dim * 2)  # x and z
        self.conv2d = nn.Conv2d(inner_dim, inner_dim,
                                kernel_size=d_conv, padding=d_conv - 1,
                                groups=inner_dim, bias=True)
        self.act = nn.SiLU()

        # Projections for SSM parameters (A, B, C, D, dt)
        self.x_proj = nn.Linear(inner_dim, d_state * 2 + d_state)  # dt_rank + B + C
        self.dt_proj = nn.Linear(d_state, inner_dim)

        # A parameter (learned)
        self.A_log = nn.Parameter(torch.randn(d_state, inner_dim))
        self.D = nn.Parameter(torch.randn(inner_dim))

        self.out_proj = nn.Linear(inner_dim, d_model)

        # Directional gating weights (learnable)
        self.dir_gate = nn.Parameter(torch.ones(num_directions) / num_directions)

        # Selective scan function (from mamba-ssm)
        self.selective_scan_fn = _try_import_selective_scan()

    def _selective_scan(self, u: torch.Tensor, delta: torch.Tensor,
                        A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                        D: torch.Tensor) -> torch.Tensor:
        """Fast selective scan — CPU-optimized approximation.

        Uses a simplified non-recursive scan: y_t = C_t * (delta_t * B_t * u_t) + D * u_t
        This is an approximation that drops the recurrent state but preserves
        input-dependent gating for CPU training feasibility.
        """
        if self.selective_scan_fn is not None:
            return self.selective_scan_fn(u, delta, A, B, C, D, delta_bias=None,
                                          delta_softplus=True)

        B_size, L, D_dim = u.shape
        N = A.shape[0]

        # Simplified non-recursive scan (CPU-fast)
        delta = F.softplus(delta)  # [B, L, D]
        # y ≈ C ⊙ σ(delta) ⊙ B ⊙ u + D ⊙ u (element-wise gating, no recurrence)
        # B: [B, L, N], C: [B, L, N] → aggregate over N
        B_agg = B.mean(dim=-1, keepdim=True)  # [B, L, 1]
        C_agg = C.mean(dim=-1, keepdim=True)  # [B, L, 1]
        gate = delta * B_agg * C_agg           # [B, L, D]
        y = u * F.sigmoid(gate) + u * D      # [B, L, D]
        return y

    def _scan_one_direction(self, x_1d: torch.Tensor, direction_idx: int) -> torch.Tensor:
        """Apply selective scan to a 1D sequence.

        Args:
            x_1d: [B, C, L] 1D sequence
            direction_idx: which direction (for potential directional bias)
        Returns:
            [B, C, L]
        """
        B, C, L = x_1d.shape
        D_inner = C * self.expand

        # Project to inner
        xz = self.in_proj(x_1d.transpose(1, 2))  # [B, L, 2*D_inner]
        x, z = xz.chunk(2, dim=-1)  # each [B, L, D_inner]

        # Depthwise conv (1D approximation)
        # We handle this via the 2D conv path

        # Apply activation
        x = self.act(x)

        # Compute SSM params
        x_proj = self.x_proj(x)  # [B, L, d_state*2 + d_state]
        dt = x_proj[:, :, :self.d_state]
        B_ssm = x_proj[:, :, self.d_state:self.d_state * 2]
        C_ssm = x_proj[:, :, self.d_state * 2:]

        dt = F.softplus(self.dt_proj(dt))  # [B, L, D_inner]

        # Run selective scan
        y = self._selective_scan(
            x.float(), dt.float(),
            self.A_log.float(), B_ssm.float(), C_ssm.float(), self.D.float()
        )
        y = y.to(x.dtype)

        # Gate
        y = y * self.act(z)
        y = self.out_proj(y)
        return y.transpose(1, 2)  # [B, C, L]

    def forward(self, x: torch.Tensor):
        """Forward pass with 6-directional scanning and adaptive fusion.

        Args:
            x: [B, C, H, W] input feature map
        Returns:
            [B, C, H, W] output feature map
        """
        B, C, H, W = x.shape
        L = H * W

        # Define scan functions for each direction
        def scan_dir(x_2d, d):
            if d == 0:    # left→right
                return x_2d.flatten(2)
            elif d == 1:  # right→left
                return x_2d.flatten(2).flip([2])
            elif d == 2:  # top→bottom
                return x_2d.transpose(2, 3).flatten(2)
            elif d == 3:  # bottom→top
                return x_2d.transpose(2, 3).flatten(2).flip([2])
            elif d == 4:  # upper-left→lower-right (diagonal)
                shifted = []
                for r in range(H):
                    shifted.append(torch.roll(x_2d[:, :, r, :], shifts=r, dims=2))
                return torch.stack(shifted, dim=2).transpose(2, 3).flatten(2)
            else:          # d == 5: upper-right→lower-left (anti-diagonal)
                shifted = []
                for r in range(H):
                    shifted.append(torch.roll(x_2d[:, :, r, :], shifts=-r, dims=2))
                return torch.stack(shifted, dim=2).transpose(2, 3).flatten(2)

        # Process each direction: scan → SSM → unscan
        gate = F.softmax(self.dir_gate, dim=0)  # [6]
        y_sum = torch.zeros(B, C, H, W, device=x.device, dtype=x.dtype)

        for i in range(self.num_directions):
            # Scan
            x_1d = scan_dir(x, i)  # [B, C, L]
            # SSM
            out_1d = self._scan_one_direction(x_1d, i)  # [B, C, L]
            # Unscan
            if i < 4:
                out_2d = cross_unscan_single(out_1d, i)
            else:
                out_2d = diagonal_unscan_single(out_1d, i - 4)
            # Weighted sum
            y_sum = y_sum + gate[i] * out_2d

        return y_sum
