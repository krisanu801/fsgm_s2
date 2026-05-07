"""
Sampling / Generation for fSGM on S2 — CORRECTED
===================================================
The forward SDE from eq. (I.1) is:
  dX = -X dt + P_X dW     (Ito BM on S2)

The reverse SDE (Anderson) is:
  dX_bar = [X_bar + nabla log p_{T-t}(X_bar)] dt + P_{X_bar} dW_bar

The score nabla log p_t is recovered from the network:
  eps_pred = net(t, x_t)   =>  score = -eps_pred / sigma(t)

For the augmented system eq. (II.4a), the diffusion is scaled by omega_bar:
  dX = -omega_bar^2 X dt + omega_bar P_X dW

And the reverse is eq. (IV.5a):
  dX_bar = [omega_bar^2 X_bar + omega_bar^2 * score + ...] dt + omega_bar P_{X_bar} dW_bar
"""

import torch
from tqdm import tqdm

from geometry import project_tangent, exp_map, log_map, sample_uniform_sphere
from fractional import FractionalCovariance


class fSGMSampler:
    """
    Sampler for fSGM on S2.
    """
    
    def __init__(self, score_net, frac_cov: FractionalCovariance,
                 sigma_scale=1.0, marginal_mode=True,
                 T=1.0, device='cpu', dtype=torch.float64):
        self.score_net = score_net
        self.frac_cov = frac_cov
        self.sigma_scale = sigma_scale
        self.marginal_mode = marginal_mode
        self.T = T
        self.device = device
        self.dtype = dtype
        self.K = frac_cov.K
        
        self.frac_cov._move_to(device, dtype=dtype)
        
        self.omega_bar = torch.tensor(
            frac_cov.omega_bar, device=device, dtype=dtype
        )
        self.omega = frac_cov.omega_torch.to(device).to(dtype)
        self.gammas = frac_cov.gammas_torch.to(device).to(dtype)
    
    def _get_score(self, t_tensor, X):
        """Get score from the network: score = -eps / sigma(t)."""
        q = self.frac_cov.query(t_tensor, device=self.device, dtype=self.dtype)
        sigma = torch.sqrt(q['sigma_sq']) * self.sigma_scale  # (B,)
        eps_pred = self.score_net(t_tensor, X)
        score = -eps_pred / sigma.unsqueeze(-1).clamp(min=1e-6)
        score = project_tangent(X, score)
        return score, sigma
    
    @torch.no_grad()
    def sample_simple(self, n_samples, n_steps=500, verbose=True):
        """
        Reverse-time SDE for BM on S2 (eq. I.1 reversed).
        
        Forward:  dX = -X dt + P_X dW          (Ito BM on S2)
        Reverse:  dX = [X + score] dt + P_X dW  (reverse BM)
        
        In noise-prediction form:
          score = -eps_pred / sigma(t)
          
        Euler-Maruyama with exp-map projection:
          V = dt * [X + score] + sqrt(dt) * P_X(Z)
          X_{n+1} = exp_X(V_tan)
        """
        self.score_net.eval()
        B = n_samples
        dt = self.T / n_steps
        sqrt_dt = dt ** 0.5
        
        X = sample_uniform_sphere(B, device=self.device, dtype=self.dtype)
        
        iterator = range(n_steps)
        if verbose:
            iterator = tqdm(iterator, desc='Sampling')
        
        for n in iterator:
            t_curr = self.T - n * dt
            t_curr = max(t_curr, 1e-4)
            t_tensor = torch.full(
                (B,), t_curr, device=self.device, dtype=self.dtype
            )
            
            # Score from network
            score, sigma = self._get_score(t_tensor, X)
            
            # Noise
            Z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
            PZ = project_tangent(X, Z)
            
            # Reverse drift: [X + score] dt
            # The "+X" is the reversal of the "-X" Ito correction in forward BM.
            # But P_X(X) = 0, so X is purely normal component.
            # In the exp map step, only the tangent part matters.
            # P_X(X + score) = P_X(score) = score (already in tangent space)
            
            # So the effective tangent drift is just: score * dt
            # Plus diffusion: sqrt(dt) * P_X(Z)
            V = dt * score
            
            # Add noise (skip on last step for cleaner samples)
            if n < n_steps - 1:
                V = V + sqrt_dt * PZ
            
            V = project_tangent(X, V)
            X = exp_map(X, V)
        
        return X
    
    @torch.no_grad()
    def sample_predictor_corrector(self, n_samples, n_steps=500, 
                                    n_corrector=1, snr=0.1, verbose=True):
        """
        Predictor-corrector sampling.
        
        Predictor: Euler-Maruyama reverse SDE step (as above)
        Corrector: Langevin MCMC step using the score
        
        The Langevin corrector is:
          z ~ N(0, I)
          V_lang = (snr * ||z||/||score||)^2 * score + snr * ||z||/||score|| * z
          X = exp_X(P_X(V_lang))
        """
        self.score_net.eval()
        B = n_samples
        dt = self.T / n_steps
        sqrt_dt = dt ** 0.5
        
        X = sample_uniform_sphere(B, device=self.device, dtype=self.dtype)
        
        iterator = range(n_steps)
        if verbose:
            iterator = tqdm(iterator, desc='PC Sampling')
        
        for n in iterator:
            t_curr = self.T - n * dt
            t_curr = max(t_curr, 1e-4)
            t_tensor = torch.full(
                (B,), t_curr, device=self.device, dtype=self.dtype
            )
            
            # === Corrector (Langevin) ===
            for _ in range(n_corrector):
                score, sigma = self._get_score(t_tensor, X)
                z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
                pz = project_tangent(X, z)
                
                score_norm = score.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                noise_norm = pz.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                
                step_size = (snr * noise_norm / score_norm) ** 2
                V_lang = step_size * score + torch.sqrt(2 * step_size) * pz
                V_lang = project_tangent(X, V_lang)
                X = exp_map(X, V_lang)
            
            # === Predictor (reverse SDE) ===
            score, sigma = self._get_score(t_tensor, X)
            Z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
            PZ = project_tangent(X, Z)
            
            V = dt * score
            if n < n_steps - 1:
                V = V + sqrt_dt * PZ
            
            V = project_tangent(X, V)
            X = exp_map(X, V)
        
        return X
    
    @torch.no_grad()
    def sample_augmented(self, n_samples, n_steps=1000, n_corrector=2, snr=0.15, temperature=1.0, verbose=True):
        """
        Full augmented sampling with OU processes (eq. IV.5a-b) + Langevin Corrector.
        """
        self.score_net.eval()
        B = n_samples
        dt = self.T / n_steps
        sqrt_dt = dt ** 0.5
        omega_bar = self.omega_bar * self.sigma_scale
        omega_bar_sq = omega_bar ** 2
        
        X = sample_uniform_sphere(B, device=self.device, dtype=self.dtype)
        Y = torch.zeros(B, self.K, 3, device=self.device, dtype=self.dtype)
        for k in range(self.K):
            std_k = (1.0 / (2.0 * self.gammas[k])) ** 0.5 * self.sigma_scale
            Y[:, k, :] = torch.randn(
                B, 3, device=self.device, dtype=self.dtype
            ) * std_k
        
        iterator = range(n_steps)
        if verbose:
            iterator = tqdm(iterator, desc='Augmented PC Sampling')
        
        for n in iterator:
            t_fwd = self.T - n * dt
            t_fwd = max(t_fwd, 1e-4)
            t_tensor = torch.full(
                (B,), t_fwd, device=self.device, dtype=self.dtype
            )
            
            q = self.frac_cov.query(t_tensor, device=self.device, dtype=self.dtype)
            Sigma_y_inv = q['Sigma_y_inv']
            eta = q['eta']
            
            # === Corrector (Langevin on marginal score) ===
            # We apply Langevin only on the X state to pull it to the manifold
            if n_corrector > 0 and n < n_steps - 10:  # Skip corrector at very end
                for _ in range(n_corrector):
                    score, sigma = self._get_score(t_tensor, X)
                    score = score * temperature
                    z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
                    pz = project_tangent(X, z)
                    
                    score_norm = score.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    noise_norm = pz.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    
                    step_size = (snr * noise_norm / score_norm) ** 2
                    V_lang = step_size * score + torch.sqrt(2 * step_size) * pz
                    V_lang = project_tangent(X, V_lang)
                    X = exp_map(X, V_lang)
            
            # === Predictor (Augmented reverse SDE) ===
            score, sigma = self._get_score(t_tensor, X)
            score = score * temperature
            
            # OU score
            OU_score = -torch.einsum('bkl,bld->bkd', Sigma_y_inv, Y)
            
            Z_X = torch.randn(B, 3, device=self.device, dtype=self.dtype)
            Z_Y = torch.randn(B, self.K, 3, device=self.device, dtype=self.dtype)
            
            # X drift (eq. IV.5a)
            term1 = omega_bar_sq * X  # Ito correction reversal
            og = self.omega * self.gammas * self.sigma_scale
            PY = Y - (Y * X.unsqueeze(1)).sum(
                dim=-1, keepdim=True
            ) * X.unsqueeze(1)
            term2 = (og.unsqueeze(0).unsqueeze(-1) * PY).sum(dim=1)
            term3 = omega_bar_sq * score
            inner = -eta.unsqueeze(-1) * score.unsqueeze(1) + OU_score
            inner_proj = inner - (
                inner * X.unsqueeze(1)
            ).sum(dim=-1, keepdim=True) * X.unsqueeze(1)
            term4 = omega_bar * inner_proj.sum(dim=1)
            
            drift_X = dt * (term1 + term2 + term3 + term4)
            PZ_X = project_tangent(X, Z_X)
            
            # No noise at the very last step to reduce jitter
            if n == n_steps - 1:
                diffusion_X = torch.zeros_like(PZ_X)
                diffusion_Y = torch.zeros_like(Z_Y)
            else:
                diffusion_X = sqrt_dt * omega_bar * PZ_X
                diffusion_Y = sqrt_dt * Z_Y
            
            V_X = project_tangent(X, drift_X + diffusion_X)
            
            # Y drift (eq. IV.5b)
            termA = self.gammas.unsqueeze(0).unsqueeze(-1) * Y
            PX_s = project_tangent(X, score)
            termB = omega_bar * PX_s
            termC = inner_proj.sum(dim=1)
            drift_Y = dt * (termA + (termB + termC).unsqueeze(1))
            
            X = exp_map(X, V_X)
            Y = Y + drift_Y + diffusion_Y
        
        return X

    @torch.no_grad()
    def sample_ve_sde(self, n_samples, n_steps=1000, n_corrector=1, snr=0.15, temperature=1.0, verbose=True):
        """
        Riemannian Variance Exploding (VE) SDE Sampler.
        Uses the exact marginal variance schedule precomputed from the fractional process.
        This provides a pure marginal sampling path that exactly matches the training objective.
        """
        self.score_net.eval()
        B = n_samples
        dt = self.T / n_steps
        
        # Start from uniform distribution on S2
        X = sample_uniform_sphere(B, device=self.device, dtype=self.dtype)
        
        iterator = range(n_steps)
        if verbose:
            iterator = tqdm(iterator, desc='VE-SDE Sampling')
            
        for n in iterator:
            t_fwd = self.T - n * dt
            t_fwd = max(t_fwd, 1e-4)
            
            # Need t_fwd and t_fwd - dt to compute g^2(t) numerically
            t_prev = max(t_fwd - dt, 1e-5)
            
            t_tensor = torch.full((B,), t_fwd, device=self.device, dtype=self.dtype)
            t_prev_tensor = torch.full((B,), t_prev, device=self.device, dtype=self.dtype)
            
            q_curr = self.frac_cov.query(t_tensor, device=self.device, dtype=self.dtype)
            q_prev = self.frac_cov.query(t_prev_tensor, device=self.device, dtype=self.dtype)
            
            # sigma^2(t)
            sig2_curr = q_curr['sigma_sq'] * (self.sigma_scale ** 2)
            sig2_prev = q_prev['sigma_sq'] * (self.sigma_scale ** 2)
            
            # g^2(t) \approx d(sigma^2)/dt
            g2 = (sig2_curr - sig2_prev) / dt
            g2 = g2.clamp(min=1e-6)
            g = torch.sqrt(g2)
            
            # Predictor step (Reverse VE-SDE)
            # dX_rev = g^2(t) * score * dt + g(t) * dW_rev
            score, sigma = self._get_score(t_tensor, X)
            score = score * temperature
            
            Z = torch.randn(B, 3, device=self.device, dtype=self.dtype)
            PZ = project_tangent(X, Z)
            
            drift = g2.unsqueeze(-1) * score * dt
            
            if n == n_steps - 1:
                diffusion = torch.zeros_like(PZ)
            else:
                diffusion = g.unsqueeze(-1) * PZ * (dt ** 0.5)
            
            V = project_tangent(X, drift + diffusion)
            X = exp_map(X, V)
            
            # Corrector step (Langevin Dynamics)
            if n_corrector > 0 and n < n_steps - 10:
                for _ in range(n_corrector):
                    score, sigma = self._get_score(t_prev_tensor, X)
                    score = score * temperature
                    
                    z_c = torch.randn(B, 3, device=self.device, dtype=self.dtype)
                    pz_c = project_tangent(X, z_c)
                    
                    score_norm = score.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    noise_norm = pz_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    
                    step_size = (snr * noise_norm / score_norm) ** 2
                    
                    V_lang = step_size * score + torch.sqrt(2 * step_size) * pz_c
                    V_lang = project_tangent(X, V_lang)
                    X = exp_map(X, V_lang)
                    
        return X
