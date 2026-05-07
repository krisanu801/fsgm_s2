"""
MA-fBM Covariance Precomputation
=================================
Precomputes all scalar covariance quantities for the Markov approximation
of fractional Brownian motion (MA-fBM) used in the fSGM algorithm.

These quantities depend only on time t (not on data) and are tabulated
on a grid, then interpolated during training/sampling.

Key quantities (all scalar functions of t):
  - Sigma_t^y: K×K OU covariance matrix
  - sigma^2(t): total variance of the MA-fBM
  - rho_t^l: cross-covariance between MA-fBM and l-th OU process
  - eta_t^k: regression coefficients for conditioning
  - tilde_sigma^2(t): conditional variance after conditioning on Y
"""

import numpy as np
import torch
from scipy import special, integrate
from dataclasses import dataclass


@dataclass
class FractionalConfig:
    """Configuration for MA-fBM covariance computation."""
    H: float = 0.8           # Hurst index in (0, 1)
    K: int = 3               # Number of OU augmenting processes
    r: float = 2.0           # Speed ratio for gamma_k
    T: float = 1.0           # Terminal diffusion time
    n_grid: int = 1000       # Number of grid points for tabulation
    eps: float = 1e-4        # Minimum time (avoid singularity at t=0)


class FractionalCovariance:
    """
    Precomputes and stores all MA-fBM covariance schedules.
    
    After initialization, call `query(t)` to get all quantities at time t
    via linear interpolation on the precomputed grid.
    """
    
    def __init__(self, config: FractionalConfig):
        self.config = config
        self.H = config.H
        self.K = config.K
        self.T = config.T
        
        # Step 1: Compute speeds gamma_k = r^{k - (K+1)/2}
        self.gammas = np.array([
            config.r ** (k - (config.K + 1) / 2.0)
            for k in range(1, config.K + 1)
        ])  # shape (K,)
        
        # Step 2: Solve for weights omega via A*omega = b
        self.omega = self._solve_weights()
        self.omega_bar = np.sum(self.omega)  # scalar
        
        # Step 3: Tabulate all time-dependent quantities on a grid
        self.t_grid = np.linspace(config.eps, config.T, config.n_grid)
        self._tabulate()
        
        # Convert to torch tensors for interpolation
        self._to_torch()
    
    def _solve_weights(self):
        """Solve A*omega = b for the MA-fBM weights."""
        K = self.K
        T = self.T
        H = self.H
        g = self.gammas
        
        # Build matrix A: A_{ij} = [2T + (exp(-(_gi+gj)T) - 1)/(gi+gj)] / (gi+gj)
        A = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                gij = g[i] + g[j]
                A[i, j] = (2.0 * T + (np.exp(-gij * T) - 1.0) / gij) / gij
        
        # Build vector b:
        # b_k = T / gamma_k^{H+1/2} * P(H+1/2, gamma_k*T) - (H+1/2) / gamma_k^{H+3/2}
        # where P(z, x) = gammainc(z, x) (regularized lower incomplete gamma)
        b = np.zeros(K)
        hz = H + 0.5
        for k in range(K):
            gk = g[k]
            term1 = T / (gk ** hz) * special.gammainc(hz, gk * T)
            term2 = hz / (gk ** (hz + 1.0))
            b[k] = term1 - term2
        
        # Solve the linear system
        omega = np.linalg.solve(A, b)
        return omega
    
    def _compute_Sigma_y(self, t):
        """Compute K×K OU covariance matrix at time t."""
        K = self.K
        g = self.gammas
        Sigma = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                gij = g[i] + g[j]
                Sigma[i, j] = (1.0 - np.exp(-gij * t)) / gij
        return Sigma
    
    def _alpha(self, t, s):
        """Kernel alpha(t, s) = sum_k omega_k * exp(-gamma_k * (t - s))."""
        dt = t - s
        return np.sum(self.omega * np.exp(-self.gammas * dt))
    
    def _compute_sigma_sq(self, t):
        """sigma^2(t) = integral_0^t alpha^2(t, s) ds."""
        if t < 1e-10:
            return 0.0
        result, _ = integrate.quad(lambda s: self._alpha(t, s) ** 2, 0, t)
        return result
    
    def _compute_rho(self, t, l):
        """rho_t^l = integral_0^t alpha(t, s) * exp(-gamma_l * (t - s)) ds."""
        if t < 1e-10:
            return 0.0
        gl = self.gammas[l]
        result, _ = integrate.quad(
            lambda s: self._alpha(t, s) * np.exp(-gl * (t - s)), 0, t
        )
        return result
    
    def _tabulate(self):
        """Tabulate all quantities on the time grid."""
        n = self.config.n_grid
        K = self.K
        
        # Storage arrays
        self.sigma_sq_tab = np.zeros(n)
        self.tilde_sigma_sq_tab = np.zeros(n)
        self.eta_tab = np.zeros((n, K))
        self.rho_tab = np.zeros((n, K))
        self.Sigma_y_tab = np.zeros((n, K, K))
        self.Sigma_y_chol_tab = np.zeros((n, K, K))
        self.Sigma_y_inv_tab = np.zeros((n, K, K))
        
        for i, t in enumerate(self.t_grid):
            # OU covariance
            Sigma_y = self._compute_Sigma_y(t)
            self.Sigma_y_tab[i] = Sigma_y
            
            # Cholesky for sampling
            try:
                self.Sigma_y_chol_tab[i] = np.linalg.cholesky(Sigma_y)
            except np.linalg.LinAlgError:
                # Add regularization if needed
                self.Sigma_y_chol_tab[i] = np.linalg.cholesky(
                    Sigma_y + 1e-8 * np.eye(K)
                )
            
            # Inverse for conditioning
            self.Sigma_y_inv_tab[i] = np.linalg.inv(
                Sigma_y + 1e-10 * np.eye(K)
            )
            
            # sigma^2(t)
            self.sigma_sq_tab[i] = self._compute_sigma_sq(t)
            
            # rho_t^l for each l
            for l in range(K):
                self.rho_tab[i, l] = self._compute_rho(t, l)
            
            # eta_t^k = sum_l rho_t^l * [Sigma_y_inv]_{lk}
            self.eta_tab[i] = self.rho_tab[i] @ self.Sigma_y_inv_tab[i]
            
            # tau^2 = sum_k eta_t^k * rho_t^k
            tau_sq = np.sum(self.eta_tab[i] * self.rho_tab[i])
            
            # tilde_sigma^2 = sigma^2 - tau^2
            self.tilde_sigma_sq_tab[i] = max(
                self.sigma_sq_tab[i] - tau_sq, 1e-10
            )
    
    def _to_torch(self):
        """Convert all tabulated arrays to torch tensors."""
        # Store in float64 by default; we will cast on _move_to(...) as needed
        # (e.g. MPS does not support float64).
        self.t_grid_torch = torch.tensor(self.t_grid, dtype=torch.float64)
        self.sigma_sq_torch = torch.tensor(self.sigma_sq_tab, dtype=torch.float64)
        self.tilde_sigma_sq_torch = torch.tensor(self.tilde_sigma_sq_tab, dtype=torch.float64)
        self.eta_torch = torch.tensor(self.eta_tab, dtype=torch.float64)
        self.rho_torch = torch.tensor(self.rho_tab, dtype=torch.float64)
        self.Sigma_y_chol_torch = torch.tensor(self.Sigma_y_chol_tab, dtype=torch.float64)
        self.Sigma_y_inv_torch = torch.tensor(self.Sigma_y_inv_tab, dtype=torch.float64)
        self.omega_torch = torch.tensor(self.omega, dtype=torch.float64)
        self.gammas_torch = torch.tensor(self.gammas, dtype=torch.float64)
    
    def _interp_index(self, t):
        """
        Find interpolation indices and weights for time t.
        Returns (idx_lo, idx_hi, weight) for linear interpolation.
        t can be a tensor of shape (B,).
        """
        t_np = t if isinstance(t, torch.Tensor) else torch.tensor(t)
        t_np = t_np.to(self.t_grid_torch.device)
        
        # Clamp to grid range
        t_clamped = torch.clamp(t_np, self.t_grid_torch[0], self.t_grid_torch[-1])
        
        # Find indices via searchsorted
        idx_hi = torch.searchsorted(self.t_grid_torch, t_clamped).clamp(
            1, len(self.t_grid_torch) - 1
        )
        idx_lo = idx_hi - 1
        
        # Interpolation weight
        t_lo = self.t_grid_torch[idx_lo]
        t_hi = self.t_grid_torch[idx_hi]
        w = (t_clamped - t_lo) / (t_hi - t_lo + 1e-10)
        
        return idx_lo, idx_hi, w
    
    def _interp_1d(self, table, idx_lo, idx_hi, w):
        """Linear interpolation on a 1D table."""
        return (1 - w) * table[idx_lo] + w * table[idx_hi]
    
    def _interp_nd(self, table, idx_lo, idx_hi, w):
        """Linear interpolation on an N-D table (first dim is time)."""
        # w shape: (B,), table shape: (n_grid, ...)
        # Expand w for broadcasting
        extra_dims = len(table.shape) - 1
        w_exp = w
        for _ in range(extra_dims):
            w_exp = w_exp.unsqueeze(-1)
        return (1 - w_exp) * table[idx_lo] + w_exp * table[idx_hi]
    
    def query(self, t, device='cpu', dtype=None):
        """
        Query all precomputed quantities at time t.
        
        Args:
            t: Time values, shape (B,) or scalar
            device: target device
        Returns:
            dict with keys:
              'sigma_sq': (B,)
              'tilde_sigma_sq': (B,)
              'eta': (B, K)
              'Sigma_y_chol': (B, K, K)
              'Sigma_y_inv': (B, K, K)
        """
        if isinstance(t, (int, float)):
            t = torch.tensor([t], dtype=torch.float64)
        if t.dim() == 0:
            t = t.unsqueeze(0)
        
        # Move grid to same device (and desired dtype) if needed
        if self.t_grid_torch.device != t.device:
            self._move_to(t.device, dtype=dtype)
        elif dtype is not None and self.t_grid_torch.dtype != dtype:
            self._move_to(t.device, dtype=dtype)
        
        idx_lo, idx_hi, w = self._interp_index(t)
        
        result = {
            'sigma_sq': self._interp_1d(
                self.sigma_sq_torch, idx_lo, idx_hi, w
            ),
            'tilde_sigma_sq': self._interp_1d(
                self.tilde_sigma_sq_torch, idx_lo, idx_hi, w
            ),
            'eta': self._interp_nd(self.eta_torch, idx_lo, idx_hi, w),
            'Sigma_y_chol': self._interp_nd(
                self.Sigma_y_chol_torch, idx_lo, idx_hi, w
            ),
            'Sigma_y_inv': self._interp_nd(
                self.Sigma_y_inv_torch, idx_lo, idx_hi, w
            ),
        }
        if dtype is not None:
            return {k: v.to(device=device, dtype=dtype) for k, v in result.items()}
        return {k: v.to(device) for k, v in result.items()}
    
    def _move_to(self, device, dtype=None):
        """Move all torch tensors to device, casting dtype if provided."""
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if dtype is None:
            # MPS does not support float64
            dtype = torch.float32 if device.type == "mps" else self.t_grid_torch.dtype

        self.t_grid_torch = self.t_grid_torch.to(device=device, dtype=dtype)
        self.sigma_sq_torch = self.sigma_sq_torch.to(device=device, dtype=dtype)
        self.tilde_sigma_sq_torch = self.tilde_sigma_sq_torch.to(device=device, dtype=dtype)
        self.eta_torch = self.eta_torch.to(device=device, dtype=dtype)
        self.rho_torch = self.rho_torch.to(device=device, dtype=dtype)
        self.Sigma_y_chol_torch = self.Sigma_y_chol_torch.to(device=device, dtype=dtype)
        self.Sigma_y_inv_torch = self.Sigma_y_inv_torch.to(device=device, dtype=dtype)
        self.omega_torch = self.omega_torch.to(device=device, dtype=dtype)
        self.gammas_torch = self.gammas_torch.to(device=device, dtype=dtype)
    
    def sample_Y(self, t, batch_size, device='cpu'):
        """
        Sample augmenting OU processes Y_t^{[K]} = (Y_t^1, ..., Y_t^K).
        
        Y_t ~ N(0, Sigma_t^y ⊗ I_3), sampled via Cholesky.
        The 3 ambient coordinates are independent, each sharing the
        same K×K covariance Sigma_t^y.
        
        Args:
            t: Time, shape (B,) - same t for all, or scalar
            batch_size: int
            device: torch device
        Returns:
            Y: shape (B, K, 3)
        """
        q = self.query(t, device=device)
        L = q['Sigma_y_chol']  # (B, K, K) or (1, K, K)
        
        if L.shape[0] == 1:
            L = L.expand(batch_size, -1, -1)
        
        # Sample z ~ N(0, I_{K×3}) and transform: Y = L @ z for each coord
        z = torch.randn(batch_size, self.K, 3, device=device, dtype=L.dtype)
        # L @ z: for each of the 3 coordinates independently
        # L shape: (B, K, K), z shape: (B, K, 3)
        # We want Y[:, :, d] = L @ z[:, :, d] for d=0,1,2
        Y = torch.einsum('bkl,bld->bkd', L, z)
        
        return Y
    
    def print_diagnostics(self):
        """Print diagnostic information about the precomputed quantities."""
        print(f"=== MA-fBM Covariance Diagnostics ===")
        print(f"H = {self.H}, K = {self.K}, T = {self.T}")
        print(f"Gammas: {self.gammas}")
        print(f"Omega: {self.omega}")
        print(f"Omega_bar: {self.omega_bar}")
        print(f"sigma^2 range: [{self.sigma_sq_tab.min():.6f}, "
              f"{self.sigma_sq_tab.max():.6f}]")
        print(f"tilde_sigma^2 range: [{self.tilde_sigma_sq_tab.min():.6f}, "
              f"{self.tilde_sigma_sq_tab.max():.6f}]")
        print(f"eta range: [{self.eta_tab.min():.6f}, {self.eta_tab.max():.6f}]")
        
        # Check positive definiteness of Sigma_y at all grid points.
        # Theoretical Sigma_y is PD; tiny negative eigenvalues can arise from
        # floating-point roundoff (e.g. ~ -1e-17).
        min_eig = min(
            np.linalg.eigvalsh(self.Sigma_y_tab[i]).min()
            for i in range(len(self.t_grid))
        )
        print(f"Min eigenvalue of Sigma_y: {min_eig:.6e}")
        print(f"All tilde_sigma^2 > 0: "
              f"{(self.tilde_sigma_sq_tab > 0).all()}")
        print(f"===================================")
