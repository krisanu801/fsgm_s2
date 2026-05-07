"""
S2 Differential Geometry Primitives
====================================
All operations on the unit 2-sphere S2 = {x in R3 : |x| = 1},
embedded in R3. Fully batched PyTorch operations on (..., 3) tensors.

Numerical stability: All trig ratios use Taylor expansions when theta < EPS.
"""

import torch
import torch.nn.functional as F

EPS = 1e-6
ANTIPODAL_EPS = 1e-4


def _safe_norm(v, dim=-1, keepdim=True):
    return torch.clamp(torch.norm(v, dim=dim, keepdim=keepdim), min=EPS)


def _sinc(theta):
    """sin(theta)/theta with Taylor for small theta."""
    theta_sq = theta * theta
    small = (theta.abs() < EPS)
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    result_std = torch.sin(safe_theta) / safe_theta
    result_taylor = 1.0 - theta_sq / 6.0 + theta_sq * theta_sq / 120.0
    return torch.where(small, result_taylor, result_std)


def _theta_over_sin(theta):
    """theta/sin(theta) with Taylor for small theta."""
    theta_sq = theta * theta
    small = (theta.abs() < EPS)
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    result_std = safe_theta / torch.sin(safe_theta)
    result_taylor = 1.0 + theta_sq / 6.0 + 7.0 * theta_sq * theta_sq / 360.0
    return torch.where(small, result_taylor, result_std)


def _volume_grad_coeff(theta):
    """(1 - theta*cot(theta)) / theta with Taylor for small theta."""
    theta_sq = theta * theta
    small = (theta.abs() < EPS)
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    cos_t = torch.cos(safe_theta)
    sin_t = torch.sin(safe_theta)
    result_std = (sin_t - safe_theta * cos_t) / (safe_theta * sin_t)
    result_taylor = theta / 3.0 + theta_sq * theta / 45.0
    return torch.where(small, result_taylor, result_std)


def project_tangent(x, v):
    """P_x(v) = v - <v,x>x. Projects v onto T_x S2."""
    return v - (v * x).sum(dim=-1, keepdim=True) * x


def exp_map(x, v):
    """Exponential map: exp_x(v) = cos|v| x + sin|v| v_hat."""
    norm_v = torch.norm(v, dim=-1, keepdim=True)
    cos_nv = torch.cos(norm_v)
    sinc_nv = _sinc(norm_v)
    result = cos_nv * x + sinc_nv * v
    return F.normalize(result, dim=-1)


def log_map(x, y):
    """Logarithmic map: log_x(y) in T_x S2 such that exp_x(v) = y."""
    dot = torch.clamp((x * y).sum(dim=-1, keepdim=True), -1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.arccos(dot)
    y_perp = y - dot * x
    scale = _theta_over_sin(theta)
    return scale * y_perp


def parallel_transport(x, y, v):
    """
    Parallel transport v in T_x S2 to T_y S2 along minimizing geodesic.
    Closed-form: Gamma(v) = v - <log_x(y), v>/theta^2 * (log_x(y) + log_y(x))
    """
    log_xy = log_map(x, y)
    log_yx = log_map(y, x)
    theta_sq = (log_xy * log_xy).sum(dim=-1, keepdim=True)
    coeff_num = (log_xy * v).sum(dim=-1, keepdim=True)
    small = (theta_sq < EPS * EPS)
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    coeff = coeff_num / safe_theta_sq
    transported = v - coeff * (log_xy + log_yx)
    transported_fallback = project_tangent(y, v)
    transported = torch.where(small, transported_fallback, transported)
    return project_tangent(y, transported)


def log_volume_distortion_grad(x0, xt):
    """
    Gradient of log volume distortion: nabla_{xt} log j(x0, xt).
    j = sin(theta)/theta, grad = (1 - theta*cot(theta))/theta * e_theta
    """
    log_xt_x0 = log_map(xt, x0)
    theta = torch.norm(log_xt_x0, dim=-1, keepdim=True)
    small = (theta < EPS)
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    e_theta = log_xt_x0 / safe_theta
    coeff = _volume_grad_coeff(theta.squeeze(-1)).unsqueeze(-1)
    result = coeff * e_theta
    return torch.where(small, torch.zeros_like(result), result)


def geodesic_distance(x, y):
    """d(x, y) = arccos(<x, y>)."""
    dot = torch.clamp((x * y).sum(dim=-1), -1.0 + 1e-7, 1.0 - 1e-7)
    return torch.arccos(dot)


def sample_uniform_sphere(n, device='cpu', dtype=torch.float64):
    """Sample n points uniformly on S2."""
    z = torch.randn(n, 3, device=device, dtype=dtype)
    return F.normalize(z, dim=-1)


def sample_tangent_gaussian(x, sigma):
    """Sample isotropic Gaussian in T_x S2 with std sigma."""
    z = torch.randn_like(x)
    v = project_tangent(x, z)
    if isinstance(sigma, (int, float)):
        return sigma * v
    return sigma * v
