"""
utils.py — Collocation point sampling, analytical solution, and seed utilities.

The 1D heat equation:  u_t = alpha * u_xx
Domain: x in [0,1], t in [0,1]
BCs:    u(0,t) = u(1,t) = 0
IC:     u(x,0) = sin(pi*x)
Exact:  u(x,t) = exp(-alpha * pi^2 * t) * sin(pi*x)
"""

import torch
import numpy as np

ALPHA = 0.01  # thermal diffusivity


def fix_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def analytical_solution(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Exact solution to the 1D heat equation.
    u(x,t) = exp(-alpha * pi^2 * t) * sin(pi * x)
    """
    return torch.exp(-ALPHA * (torch.pi ** 2) * t) * torch.sin(torch.pi * x)


def sample_interior(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample n collocation points uniformly from the interior domain.
    x in (0,1), t in (0,1].
    Points require_grad=True so autograd can differentiate through them.
    """
    fix_seed(42)
    x = torch.rand(n, 1, device=device, dtype=torch.float64) * 0.98 + 0.01  # avoid exact boundaries
    t = torch.rand(n, 1, device=device, dtype=torch.float64) * 0.99 + 0.01  # avoid t=0
    x = x.requires_grad_(True)
    t = t.requires_grad_(True)
    return x, t


def sample_boundary(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample n points on the spatial boundaries: x=0 and x=1, t in [0,1].
    Returns (x_bc, t_bc, u_bc) where u_bc = 0 by the boundary condition.
    """
    fix_seed(43)
    t_left = torch.rand(n // 2, 1, device=device, dtype=torch.float64)
    t_right = torch.rand(n - n // 2, 1, device=device, dtype=torch.float64)

    x_left = torch.zeros(n // 2, 1, device=device, dtype=torch.float64)
    x_right = torch.ones(n - n // 2, 1, device=device, dtype=torch.float64)

    x_bc = torch.cat([x_left, x_right], dim=0)
    t_bc = torch.cat([t_left, t_right], dim=0)
    u_bc = torch.zeros_like(x_bc)  # u(0,t) = u(1,t) = 0

    return x_bc, t_bc, u_bc


def sample_initial(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample n points on the initial condition: t=0, x in [0,1].
    Returns (x_ic, t_ic, u_ic) where u_ic = sin(pi*x).
    """
    fix_seed(44)
    x_ic = torch.rand(n, 1, device=device, dtype=torch.float64)
    t_ic = torch.zeros(n, 1, device=device, dtype=torch.float64)
    u_ic = torch.sin(torch.pi * x_ic)
    return x_ic, t_ic, u_ic


def make_grid(nx: int = 100, nt: int = 100, device: torch.device = torch.device("cpu")) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create a uniform (nx x nt) grid over [0,1] x [0,1] for visualisation.
    Returns flattened x and t tensors suitable for network input.
    """
    x_vals = torch.linspace(0, 1, nx, device=device, dtype=torch.float64)
    t_vals = torch.linspace(0, 1, nt, device=device, dtype=torch.float64)
    xx, tt = torch.meshgrid(x_vals, t_vals, indexing="ij")  # shape (nx, nt)
    return xx.reshape(-1, 1), tt.reshape(-1, 1)
