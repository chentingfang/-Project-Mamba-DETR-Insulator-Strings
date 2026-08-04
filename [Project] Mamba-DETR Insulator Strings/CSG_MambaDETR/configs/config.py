# CSG-MambaDETR Configuration
# Paper: Two-Stage Collaborative Framework Based on Cross-Scale Feature Guidance
#        for UAV Aerial Inspection of Insulator Strings and Micro-Defects

config = {
    # ── Model Architecture ──
    'model': {
        'name': 'CSG-MambaDETR',
        'backbone': 'vmamba_tiny',       # VMamba-T pretrained backbone
        'pretrained': True,              # Use ImageNet-1K pretrained weights
        'input_size': [320, 320],        # [H, W] — reduced for CPU training
        'num_classes': 2,                # insulator, defect

        # DA-SS2D (six-directional scan)
        'da_ss2d': {
            'num_directions': 6,         # 4 base + 2 diagonals
            'gating': True,              # adaptive directional gating
        },

        # Backbone stages (VMamba-T structure)
        'backbone_dims': [96, 192, 384, 768],       # C1-C4
        'backbone_depths': [2, 2, 4, 2],              # reduced for CPU
        'out_indices': [1, 2, 3],                    # P3(stride8), P4(stride16), P5(stride32)
        'out_channels': [192, 384, 768],

        # CSGM (Cross-Scale Guidance Module)
        'csgm': {
            'deploy_levels': ['P3', 'P4', 'P5'],     # P3+P4+P5 full deployment
            'hidden_dim': 256,
            'guidance_type': 'gated_attention',       # gated attention mechanism
        },

        # Mamba Encoder
        'encoder': {
            'num_layers': 2,              # reduced for CPU
            'hidden_dim': 256,
            'd_state': 16,
            'd_conv': 4,
            'expand': 2,
        },

        # Dual-Query Decoder
        'decoder': {
            'num_layers': 3,              # reduced for CPU
            'hidden_dim': 256,
            'nhead': 8,
            'num_insulator_queries': 50,   # reduced for CPU
            'num_defect_queries': 100,   # reduced for CPU
            'total_queries': 150,          # 50 + 100
        },

        # Prediction heads
        'num_pred': 900,  # max predictions (300 defect queries × 3 def/ins per img)
    },

    # ── Dataset ──
    'dataset': {
        'name': 'CPLID',
        'root': '../CPLID',
        'normal_dir': 'Normal_Insulators',
        'defective_dir': 'Defective_Insulators',
        'categories': [
            {'id': 1, 'name': 'insulator'},
            {'id': 2, 'name': 'defect'},
        ],
        'split_ratio': [0.7, 0.2, 0.1],    # train/val/test
        'random_seed': 42,
    },

    # ── Data Augmentation ──
    'augmentation': {
        'mosaic4_prob': 0.5,
        'copypaste_prob': 0.3,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'flip_prob': 0.5,
        'rotate_degrees': 10.0,
        'translate': 0.1,
        'scale': [0.5, 1.5],
        'perspective_prob': 0.3,
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225],
    },

    # ── Loss Weights ──
    'loss': {
        # Focal Loss params
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        # Loss weights
        'cls_weight': 2.0,
        'l1_weight': 5.0,
        'giou_weight': 2.0,
        'consistency_weight': 2.5,    # spatial consistency constraint
        # Hungarian matcher costs
        'matcher_class_cost': 2.0,
        'matcher_bbox_cost': 5.0,
        'matcher_giou_cost': 2.0,
    },

    # ── Training (reduced for quick iteration) ──
    'train': {
        'epochs': 100,                     # Reduced from 300 for time saving
        'batch_size': 8,                   # Reduced for GPU memory
        'gradient_accumulation': 4,        # Effective batch size = 8 × 4 = 32
        'lr': 1e-4,
        'lr_min': 1e-6,
        'warmup_iters': 500,              # Reduced from 1000
        'weight_decay': 0.05,
        'betas': [0.9, 0.999],
        'eps': 1e-8,
        'grad_clip': 0.1,
        'num_workers': 4,
        'early_stop_patience': 30,
        'save_interval': 10,
        'eval_interval': 5,
    },

    # ── Inference ──
    'inference': {
        'conf_threshold': 0.5,
        'nms_threshold': 0.6,
        'max_detections': 400,
    },
}
