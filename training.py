"""
Training Loop for fSGM on S2
==============================
Implements equations (V.1)-(V.3) of the derivation.

The score-matching loss trains s_theta(X_tilde, t) where:
  X_tilde = exp_{x0}(xi_t - sum_k eta_k * P_{x0} Y_t^k)
          = exp_{x0}(tilde_sigma * z)      [by construction]

This is the RESIDUAL point: the component of x_t not explained by the
OU processes. The target score from eq. (V.3) is:

  score* = -[xi_t - sum_k eta_k * y_t^{k,perp}] / tilde_sigma^2
           + nabla log(|xi|/sin|xi|)

In noise-prediction form:
  target z = (xi_t - sum_k eta_k * y_t^{k,perp}) / tilde_sigma
           = z_tangent    [the noise we sampled]
           
So the noise prediction target is simply the noise z_tangent we used!
But the network INPUT is X_tilde = exp_{x0}(tilde_sigma * z_tangent),
which IS data-dependent because different x0 produce different X_tilde.

The issue we had before: tilde_sigma ~ 0.002, so X_tilde ≈ x0 for all z.
The network can't distinguish different X_tilde points.

SOLUTION: Following GFDM's eq. (69) more carefully, the ACTUAL training
uses the FULL conditional score in eq. (V.3), but normalizes by tilde_sigma.
The network learns the conditional score of X_t given Y, not given x0.

For practical computation, we use the marginal score matching approach:
the network learns to denoise x_t (corrupted with sigma(t) noise).
The OU conditioning is applied only at sampling time via the score
decomposition (eq. IV.6, V.5).

This is equivalent to GFDM's approach where:
  - Training: standard DSM with noise level sigma(t)
  - Sampling: use learned score + OU scores in augmented reverse SDE
  - The residual input X_tilde handles the OU conditioning automatically
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import numpy as np

from geometry import (
    project_tangent, exp_map, log_map, parallel_transport,
    log_volume_distortion_grad
)
from fractional import FractionalConfig, FractionalCovariance
from network import ScoreNetwork
from utils import (
    ExperimentConfig, set_seed, save_checkpoint,
    TrainingLogger
)


class fSGMTrainer:
    """
    Trainer for fSGM on S2 following derivation eqs. (V.1)-(V.3).
    
    Uses denoising score matching where the network predicts the 
    normalized noise from the conditional score perspective.
    
    The training procedure:
    1. Sample x0, t, Y_t (OU processes)
    2. Sample z ~ N(0, I), project to T_{x0} S2
    3. xi_t = sum_k eta_k P_{x0} Y_t^k + tilde_sigma * z  (in T_{x0} S2)
    4. x_t = exp_{x0}(xi_t)  (on S2)
    5. X_tilde = exp_{x0}(tilde_sigma * z)  (residual, on S2)
    6. eps_pred = net(t, X_tilde)  
    7. target = Gamma_{x0 -> X_tilde}(z)  (transported noise)
    8. Loss = ||eps_pred - target||^2
    
    During sampling, score is recovered as:
      s_theta(X_tilde, t) = -eps_pred / tilde_sigma
    """
    
    def __init__(self, config: ExperimentConfig, dataset: torch.Tensor):
        self.config = config
        self.device = config.get_device()
        self.dtype = config.get_dtype()
        
        self.dataset = dataset.to(self.device).to(self.dtype)
        self.M = dataset.shape[0]
        self.K = config.K
        
        frac_config = FractionalConfig(
            H=config.H, K=config.K, r=config.r, T=config.T,
            n_grid=config.n_grid, eps=config.frac_eps
        )
        self.frac_cov = FractionalCovariance(frac_config)
        self.frac_cov._move_to(self.device, dtype=self.dtype)
        
        # Compute variance normalization to keep things within injectivity radius
        # Scale so that sigma(T) = target (in radians on S2)
        target_sigma_T = min(1.5, np.pi * 0.45)  # ~1.41 rad
        raw_sigma_T = np.sqrt(self.frac_cov.sigma_sq_tab[-1])
        self.sigma_scale = target_sigma_T / max(raw_sigma_T, 1e-10)
        
        # But critically: tilde_sigma is what determines the residual scale
        # If tilde_sigma * sigma_scale is still tiny, network can't learn
        # So we also track the effective tilde_sigma
        max_tilde_sigma = np.sqrt(self.frac_cov.tilde_sigma_sq_tab.max()) * self.sigma_scale
        print(f"Variance normalization:")
        print(f"  raw sigma(T) = {raw_sigma_T:.4f}")
        print(f"  sigma_scale = {self.sigma_scale:.6f}")
        print(f"  normalized sigma(T) = {raw_sigma_T * self.sigma_scale:.4f} rad")
        print(f"  max tilde_sigma = {max_tilde_sigma:.6f} rad")
        
        # If tilde_sigma is too small, the network can't learn from X_tilde.
        # In this case, switch to MARGINAL score matching (no OU conditioning
        # during training). The sigma schedule becomes sigma(t) directly.
        self.use_marginal_training = max_tilde_sigma < 0.05
        if self.use_marginal_training:
            print(f"  WARNING: tilde_sigma too small ({max_tilde_sigma:.6f})")
            print(f"  Using MARGINAL score matching (network sees x_t directly)")
            print(f"  OU conditioning applied only during sampling")
        
        self.frac_cov.print_diagnostics()
        
        self.model = ScoreNetwork(
            hidden_dim=config.hidden_dim,
            n_layers=config.n_layers,
            time_dim=config.time_dim,
        ).to(self.device).to(self.dtype)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.n_train_steps
        )
        
        output_dir = os.path.join(config.output_dir, config.exp_name)
        self.logger = TrainingLogger(output_dir)
        self.output_dir = output_dir
    
    def training_step_marginal(self):
        """
        Marginal denoising score matching on S2.
        
        Network predicts noise eps, target is z_tan transported to T_{x_t}.
        Uses log-uniform time sampling for equal coverage across noise scales.
        
        Loss = E_t[ ||eps_pred - z_target||^2 ]
        
        This is noise prediction (O(1) at all time scales) which is 
        equivalent to the std-weighted score matching loss used in RSGM.
        No additional weighting needed — log-uniform time already ensures
        equal representation of all noise scales.
        """
        B = self.config.batch_size
        
        # Log-uniform time sampling for better coverage of all noise scales
        log_t_min = np.log(self.config.t_eps)
        log_t_max = np.log(self.config.T)
        log_t = (
            torch.rand(B, device=self.device, dtype=self.dtype)
            * (log_t_max - log_t_min) + log_t_min
        )
        t = torch.exp(log_t)
        
        idx = torch.randint(0, self.M, (B,), device=self.device)
        x0 = self.dataset[idx]
        
        # Get sigma(t) — marginal noise level
        q = self.frac_cov.query(t, device=self.device)
        sigma = torch.sqrt(q['sigma_sq']) * self.sigma_scale  # (B,)
        
        # Sample noise in T_{x0} S2
        z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
        z_tan = project_tangent(x0, z)  # unit-variance tangent noise
        
        # Noisy point: x_t = exp(x0, sigma * z_tan)
        v = sigma.unsqueeze(-1) * z_tan
        x_t = exp_map(x0, v)
        
        # Network predicts noise
        eps_pred = self.model(t, x_t)  # in T_{x_t} S2
        
        # Target: z_tan transported to T_{x_t}
        z_target = parallel_transport(x0, x_t, z_tan)
        
        # Unweighted noise prediction loss
        diff = eps_pred - z_target
        loss = (diff * diff).sum(dim=-1).mean()
        
        return loss
    
    def training_step_conditional(self):
        """
        Conditional denoising score matching (eq. V.1-V.3).
        
        Network input: X_tilde = exp(x0, tilde_sigma * z)
        Target: z (noise) transported to T_{X_tilde}
        """
        B = self.config.batch_size
        
        t = (
            torch.rand(B, device=self.device, dtype=self.dtype)
            * (self.config.T - self.config.t_eps)
            + self.config.t_eps
        )
        idx = torch.randint(0, self.M, (B,), device=self.device)
        x0 = self.dataset[idx]
        
        q = self.frac_cov.query(t, device=self.device)
        tilde_sigma = torch.sqrt(q['tilde_sigma_sq']) * self.sigma_scale
        
        # Sample noise in T_{x0}
        z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
        z_tan = project_tangent(x0, z)
        
        # Residual point: X_tilde = exp(x0, tilde_sigma * z)
        v_residual = tilde_sigma.unsqueeze(-1) * z_tan
        x_tilde = exp_map(x0, v_residual)
        
        # Network prediction
        eps_pred = self.model(t, x_tilde)
        
        # Target
        z_target = parallel_transport(x0, x_tilde, z_tan)
        
        diff = eps_pred - z_target
        loss = (diff * diff).sum(dim=-1).mean()
        
        return loss
    
    def training_step(self):
        """Dispatch to appropriate training mode."""
        if self.use_marginal_training:
            loss = self.training_step_marginal()
        else:
            loss = self.training_step_conditional()
        
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        
        return loss.item()
    
    def train(self):
        """Full training loop."""
        self.model.train()
        pbar = tqdm(range(1, self.config.n_train_steps + 1), desc='Training')
        
        for step in pbar:
            loss = self.training_step()
            self.logger.log(step, loss)
            
            if step % self.config.log_every == 0:
                pbar.set_postfix({
                    'loss': f'{loss:.6f}',
                    'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
                })
            
            if step % self.config.save_every == 0:
                ckpt_path = os.path.join(
                    self.output_dir, 'checkpoints', f'step_{step}.pt'
                )
                save_checkpoint(
                    self.model, self.optimizer, step, loss,
                    self.config, ckpt_path
                )
        
        ckpt_path = os.path.join(self.output_dir, 'checkpoints', 'final.pt')
        save_checkpoint(
            self.model, self.optimizer,
            self.config.n_train_steps, loss, self.config, ckpt_path
        )
        self.logger.save_loss_plot()
        self.logger.save_metrics()
        
        return self.model, self.sigma_scale, self.use_marginal_training
