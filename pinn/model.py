# PINN for the 1D heat equation: u_t = alpha * u_xx

import torch
import torch.nn as nn
from pinn.utils import ALPHA


class PINN(nn.Module):
    """Physics-Informed Neural Network with tanh MLP: input (x,t), output u."""

    def __init__(self, hidden_dim: int = 64, n_layers: int = 4) -> None:
        super().__init__()

        # Input layer: [x, t] -> hidden
        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), nn.Tanh()]

        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]

        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        # Xavier init for stable activations
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)

    def compute_pde_residual(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return PDE residual r = u_t - alpha * u_xx via double backprop."""
        u = self.forward(x, t)

        # First-order derivatives; create_graph=True keeps graph for u_xx
        u_t = torch.autograd.grad(
            outputs=u, inputs=t,
            grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True,
        )[0]

        u_x = torch.autograd.grad(
            outputs=u, inputs=x,
            grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True,
        )[0]

        # Second-order spatial derivative
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
        )[0]

        return u_t - ALPHA * u_xx
