"""
CSG-MambaDETR: Complete Model Assembly

Two-Stage Collaborative Framework Based on Cross-Scale Feature Guidance
for UAV Aerial Inspection of Insulator Strings and Micro-Defects.

Components:
1. DA-SS2D Backbone (Direction-Aware 2D Selective Scan)
2. CSGM (Cross-Scale Guidance Module)
3. Dual-Query Decoupled Detection Head
"""
import torch
import torch.nn as nn
from typing import Dict, List

from .backbone.vmamba import VMambaBackbone
from .csgm import CSGM
from .detection_head import DualQueryDetectionHead


class CSGMambaDETR(nn.Module):
    """CSG-MambaDETR: Cross-Scale Guided Mamba Detection Transformer.

    End-to-end joint detection of insulator strings and minute defects.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        model_cfg = config['model']

        # ── Backbone ──
        self.backbone = VMambaBackbone(
            depths=model_cfg.get('backbone_depths', [2, 2, 9, 2]),
            dims=model_cfg.get('backbone_dims', [96, 192, 384, 768]),
            d_state=model_cfg.get('da_ss2d', {}).get('d_state', 16),
            d_conv=4,
            expand=2,
            num_directions=model_cfg.get('da_ss2d', {}).get('num_directions', 6),
            out_indices=model_cfg.get('out_indices', [1, 2, 3]),
        )

        backbone_out_channels = model_cfg.get('out_channels', [192, 384, 768])

        # ── CSGM ──
        csgm_cfg = model_cfg.get('csgm', {})
        self.csgm = CSGM(
            in_channels=backbone_out_channels,
            hidden_dim=csgm_cfg.get('hidden_dim', 256),
            deploy_levels=csgm_cfg.get('deploy_levels', ['P3', 'P4', 'P5']),
        )

        # ── Detection Head ──
        encoder_cfg = model_cfg.get('encoder', {})
        decoder_cfg = model_cfg.get('decoder', {})
        self.detection_head = DualQueryDetectionHead(
            encoder_layers=encoder_cfg.get('num_layers', 3),
            decoder_layers=decoder_cfg.get('num_layers', 6),
            d_model=decoder_cfg.get('hidden_dim', 256),
            nhead=decoder_cfg.get('nhead', 8),
            d_state=encoder_cfg.get('d_state', 16),
            num_insulator_queries=decoder_cfg.get('num_insulator_queries', 100),
            num_defect_queries=decoder_cfg.get('num_defect_queries', 300),
            num_classes=model_cfg.get('num_classes', 2),
        )

        # ── Feature projection (P3-P5 to CSGM expected dims) ──
        # The backbone outputs at strides 8, 16, 32 with C=192, 384, 768
        # CSGM uses these directly and outputs hidden_dim=256

    def forward(self, x: torch.Tensor):
        """Forward pass.

        Args:
            x: [B, 3, H, W] input image
        Returns:
            outputs: {
                'insulator': {'pred_logits': [B, 100, C+1], 'pred_boxes': [B, 100, 4]},
                'defect': {'pred_logits': [B, 300, C+1], 'pred_boxes': [B, 300, 4]},
            }
        """
        # Backbone: extract multi-scale features
        backbone_feats = self.backbone(x)  # [P3, P4, P5]

        # CSGM: cross-scale feature guidance
        guided_feats = self.csgm(backbone_feats)  # [P3', P4', P5']

        # Detection head: dual-query prediction
        outputs = self.detection_head(guided_feats)

        return outputs

    def get_param_count(self) -> Dict[str, int]:
        """Get parameter count breakdown."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total': total,
            'trainable': trainable,
            'total_M': total / 1e6,
        }

    def get_flops(self, input_size=(640, 640)):
        """Estimate FLOPs (approximate)."""
        try:
            from thop import profile
            dummy = torch.randn(1, 3, *input_size)
            flops, params = profile(self, inputs=(dummy,), verbose=False)
            return flops / 1e9  # GFLOPs
        except ImportError:
            return None


def build_csg_mambadetr(config: dict) -> CSGMambaDETR:
    """Build CSG-MambaDETR model from config."""
    model = CSGMambaDETR(config)
    return model
