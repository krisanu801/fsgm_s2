"""
Utilities for fSGM on S2
=========================
Config dataclass, checkpointing, logging, seed management.
"""

import torch
import os
import json
import random
import numpy as np
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class ExperimentConfig:
    """Complete configuration for fSGM experiments."""
    
    # Fractional parameters
    H: float = 0.8
    K: int = 3
    r: float = 2.0
    T: float = 1.0
    n_grid: int = 1000
    frac_eps: float = 1e-4
    
    # Network
    hidden_dim: int = 256
    n_layers: int = 4
    time_dim: int = 64
    
    # Training
    n_train_steps: int = 20000
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    t_eps: float = 1e-3       # min sampling time for training
    lambda_weighting: str = 'sigma_sq'  # 'sigma_sq' or 'uniform'
    
    # Sampling
    n_sample_steps: int = 500
    n_samples: int = 2000
    
    # Data
    n_data_points: int = 2000
    dataset: str = 'spiral'   # 'spiral', 'vmf', 'fbm'
    
    # Spiral-specific
    spiral_k: int = 5
    spiral_noise: float = 0.02
    
    # vMF-specific
    vmf_kappa: float = 50.0
    
    # fBM-specific
    fbm_H: float = 0.85
    fbm_dt: float = 0.001
    
    # Device & reproducibility
    seed: int = 42
    device: str = 'auto'
    dtype: str = 'float64'
    
    # Logging
    log_every: int = 100
    save_every: int = 5000
    output_dir: str = './outputs'
    exp_name: str = ''
    
    def get_device(self):
        if self.device == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        return torch.device(self.device)
    
    def get_dtype(self):
        # MPS does not support float64
        if self.get_device().type == 'mps':
            return torch.float32
        return torch.float64 if self.dtype == 'float64' else torch.float32


def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, step, loss, config, path):
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': asdict(config),
    }, path)


def load_checkpoint(path, model, optimizer=None):
    """Load model checkpoint. Returns step and loss."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    return ckpt.get('step', 0), ckpt.get('loss', float('inf'))


class TrainingLogger:
    """Simple training logger that records losses and saves plots."""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.losses = []
        self.steps = []
    
    def log(self, step, loss, extra=None):
        self.steps.append(step)
        self.losses.append(loss)
        if extra:
            # Log additional metrics
            pass
    
    def save_loss_plot(self, filename='loss_curve.png'):
        """Save training loss curve."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.semilogy(self.steps, self.losses, linewidth=0.8)
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss (log scale)')
        ax.set_title('fSGM Training Loss')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=150)
        plt.close()
    
    def save_metrics(self, filename='metrics.json'):
        """Save metrics to JSON."""
        with open(os.path.join(self.output_dir, filename), 'w') as f:
            json.dump({
                'steps': self.steps,
                'losses': self.losses,
            }, f)
