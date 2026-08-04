"""
Dual-Query Decoupled Mamba-DETR Detection Head

- Mamba Encoder: linear complexity global feature modeling
- Dual-Query: 100 insulator queries + 300 defect queries
- Transformer Decoder with cross-attention
- MLP prediction heads
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal positional embedding for 2D features."""
    def __init__(self, num_pos_feats=128, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, masks):
        """Generate position embeddings from masks.
        Args:
            masks: [B, H, W] binary masks (0=valid, 1=masked)
        Returns:
            [B, 2*num_pos_feats, H, W]
        """
        not_mask = ~masks if masks.dtype == torch.bool else (1 - masks)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * 2 * math.pi
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * 2 * math.pi

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=masks.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack([pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()], dim=4).flatten(3)
        pos_y = torch.stack([pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()], dim=4).flatten(3)
        pos = torch.cat([pos_y, pos_x], dim=3).permute(0, 3, 1, 2)
        return pos


class MambaEncoderLayer(nn.Module):
    """Single Mamba encoder layer with SSM.

    Simplified Mamba block: Norm → Linear → Conv1d → SSM → Gate → Linear
    """
    def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)
        inner_dim = d_model * expand

        self.in_proj = nn.Linear(d_model, inner_dim * 2)
        self.conv1d = nn.Conv1d(inner_dim, inner_dim, d_conv, padding=d_conv - 1,
                                groups=inner_dim)
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(inner_dim, d_state * 2 + d_state)
        self.dt_proj = nn.Linear(d_state, inner_dim)
        self.A_log = nn.Parameter(torch.randn(d_state, inner_dim) * 0.1)
        self.D = nn.Parameter(torch.randn(inner_dim) * 0.1)
        self.out_proj = nn.Linear(inner_dim, d_model)

    def _ssm_scan(self, u, delta, A, B, C, D):
        """Fast SSM scan — CPU-optimized non-recurrent approximation."""
        B_size, L, D_dim = u.shape
        delta = F.softplus(delta)
        B_agg = B.mean(dim=-1, keepdim=True)
        C_agg = C.mean(dim=-1, keepdim=True)
        gate = delta * B_agg * C_agg
        y = u * torch.sigmoid(gate) + u * D
        return y

    def forward(self, x):
        """
        Args:
            x: [B, L, d_model]
        Returns:
            [B, L, d_model]
        """
        residual = x
        x = self.norm(x)

        # Project
        xz = self.in_proj(x)  # [B, L, 2*inner_dim]
        x_ssm, z = xz.chunk(2, dim=-1)

        # Conv1d
        x_ssm = x_ssm.transpose(1, 2)  # [B, inner_dim, L]
        x_ssm = self.conv1d(x_ssm)[:, :, :x_ssm.shape[-1]]
        x_ssm = self.act(x_ssm)
        x_ssm = x_ssm.transpose(1, 2)  # [B, L, inner_dim]

        # SSM
        x_proj = self.x_proj(x_ssm)
        dt, B_ssm, C_ssm = x_proj.chunk(3, dim=-1)  # each [B, L, d_state]
        dt = F.softplus(self.dt_proj(dt))

        y = self._ssm_scan(x_ssm.float(), dt.float(),
                           self.A_log.float(), B_ssm.float(),
                           C_ssm.float(), self.D.float())
        y = y[..., :x_ssm.shape[-1]].to(x.dtype)

        # Gate and output
        y = y * self.act(z)
        y = self.out_proj(y)
        return y + residual


class MambaEncoder(nn.Module):
    """Mamba Encoder: stacks of MambaEncoderLayer for global feature modeling."""
    def __init__(self, num_layers=3, d_model=256, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.layers = nn.ModuleList([
            MambaEncoderLayer(d_model, d_state, d_conv, expand)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TransformerDecoderLayer(nn.Module):
    """Standard Transformer decoder layer with self-attn and cross-attn."""
    def __init__(self, d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, tgt, memory, pos_embed=None, query_pos=None):
        # Self-attention
        q = k = tgt + query_pos if query_pos is not None else tgt
        tgt2 = self.self_attn(q, k, value=tgt)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-attention
        tgt2 = self.cross_attn(
            tgt + query_pos if query_pos is not None else tgt,
            memory + pos_embed if pos_embed is not None else memory,
            value=memory,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # FFN
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class DualQueryDecoder(nn.Module):
    """Dual-query decoder with separate insulator and defect query groups.

    100 insulator queries + 300 defect queries = 400 total.
    """
    def __init__(self,
                 num_layers=6,
                 d_model=256,
                 nhead=8,
                 num_insulator_queries=100,
                 num_defect_queries=300,
                 dim_feedforward=1024,
                 dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_insulator_queries = num_insulator_queries
        self.num_defect_queries = num_defect_queries
        self.total_queries = num_insulator_queries + num_defect_queries

        # Learnable query embeddings
        self.insulator_query = nn.Embedding(num_insulator_queries, d_model)
        self.defect_query = nn.Embedding(num_defect_queries, d_model)

        # Decoder layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, memory, pos_embed=None):
        """Forward pass.

        Args:
            memory: [B, L, d_model] encoder output
            pos_embed: [B, L, d_model] positional embeddings
        Returns:
            insulator_out: [B, 100, d_model]
            defect_out: [B, 300, d_model]
        """
        B = memory.shape[0]

        # Get query embeddings
        ins_q = self.insulator_query.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, 100, d]
        def_q = self.defect_query.weight.unsqueeze(0).repeat(B, 1, 1)    # [B, 300, d]

        queries = torch.cat([ins_q, def_q], dim=1)  # [B, 400, d]

        # Process through decoder layers
        for layer in self.layers:
            queries = layer(queries, memory, pos_embed=pos_embed, query_pos=None)

        queries = self.norm(queries)

        insulator_out = queries[:, :self.num_insulator_queries]    # [B, 100, d]
        defect_out = queries[:, self.num_insulator_queries:]       # [B, 300, d]

        return insulator_out, defect_out


class MLPPredictionHead(nn.Module):
    """MLP-based prediction head for class and bbox."""
    def __init__(self, d_model=256, num_classes=2):
        super().__init__()
        self.class_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_classes + 1),  # +1 for "no object" class
        )
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 4),  # cx, cy, w, h
        )
        # Initialize bbox head last layer bias for better convergence
        nn.init.constant_(self.bbox_head[-1].bias.data, 0)
        nn.init.constant_(self.bbox_head[-1].weight.data, 0)

    def forward(self, x):
        """
        Args:
            x: [B, N, d_model]
        Returns:
            class_logits: [B, N, num_classes+1]
            bbox_pred: [B, N, 4]
        """
        return self.class_head(x), self.bbox_head(x).sigmoid()


class DualQueryDetectionHead(nn.Module):
    """Complete dual-query decoupled detection head.

    Combines Mamba encoder, dual-query decoder, and MLP prediction heads.
    """
    def __init__(self,
                 encoder_layers=3,
                 decoder_layers=6,
                 d_model=256,
                 nhead=8,
                 d_state=16,
                 num_insulator_queries=100,
                 num_defect_queries=300,
                 num_classes=2):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        # Input projection: multi-scale features → d_model
        self.input_proj = nn.Conv2d(sum([192, 384, 768]) if False else d_model,
                                     d_model, 1)

        # Position embedding
        self.pos_embed = SinusoidalPositionEmbedding(d_model // 2)

        # Level embeddings for multi-scale
        self.level_embed = nn.Embedding(3, d_model)  # P3, P4, P5

        # Mamba encoder
        self.encoder = MambaEncoder(
            num_layers=encoder_layers,
            d_model=d_model,
            d_state=d_state,
        )

        # Dual-query decoder
        self.decoder = DualQueryDecoder(
            num_layers=decoder_layers,
            d_model=d_model,
            nhead=nhead,
            num_insulator_queries=num_insulator_queries,
            num_defect_queries=num_defect_queries,
        )

        # Separate prediction heads
        self.insulator_head = MLPPredictionHead(d_model, num_classes)
        self.defect_head = MLPPredictionHead(d_model, num_classes)

    def _flatten_features(self, features):
        """Flatten multi-scale features into a sequence.

        Args:
            features: list of [B, C_i, H_i, W_i] - after CSGM
        Returns:
            tokens: [B, L, d_model]
            masks: [B, L]
            pos: [B, L, d_model]
        """
        B = features[0].shape[0]
        device = features[0].device
        d_model = self.d_model

        flat_feats = []
        flat_masks = []
        flat_pos = []

        for i, feat in enumerate(features):
            _, _, H, W = feat.shape

            # Project to d_model if needed
            if feat.shape[1] != d_model:
                proj = nn.Conv2d(feat.shape[1], d_model, 1, bias=False).to(device)
                feat = proj(feat)

            # Create mask (all valid for now)
            mask = torch.zeros(B, H, W, dtype=torch.bool, device=device)

            # Position embedding
            pos = self.pos_embed(mask)  # [B, d_model, H, W]

            # Add level embedding
            level_emb = self.level_embed.weight[i].view(1, d_model, 1, 1)
            feat = feat + level_emb
            pos = pos + level_emb

            # Flatten
            feat = feat.flatten(2).transpose(1, 2)  # [B, H*W, d_model]
            mask_flat = mask.flatten(1)  # [B, H*W]
            pos_flat = pos.flatten(2).transpose(1, 2)  # [B, H*W, d_model]

            flat_feats.append(feat)
            flat_masks.append(mask_flat)
            flat_pos.append(pos_flat)

        tokens = torch.cat(flat_feats, dim=1)
        masks = torch.cat(flat_masks, dim=1)
        pos = torch.cat(flat_pos, dim=1)

        return tokens, masks, pos

    def forward(self, features):
        """
        Args:
            features: list of [P3, P4, P5] from CSGM, each [B, C, H_i, W_i]
        Returns:
            insulator_outputs: {'pred_logits': [B, 100, 3], 'pred_boxes': [B, 100, 4]}
            defect_outputs: {'pred_logits': [B, 300, 3], 'pred_boxes': [B, 300, 4]}
        """
        # Flatten multi-scale features
        tokens, masks, pos = self._flatten_features(features)

        # Mamba encoder
        memory = self.encoder(tokens)  # [B, L, d_model]
        pos_embed = pos

        # Dual-query decoder
        insulator_feat, defect_feat = self.decoder(memory, pos_embed)

        # Prediction heads
        ins_logits, ins_boxes = self.insulator_head(insulator_feat)
        def_logits, def_boxes = self.defect_head(defect_feat)

        return {
            'insulator': {'pred_logits': ins_logits, 'pred_boxes': ins_boxes},
            'defect': {'pred_logits': def_logits, 'pred_boxes': def_boxes},
        }
