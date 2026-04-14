"""
model.py — Physics-Informed Neural Network for the 1D heat equation.

Architecture: 4 hidden layers, 64 units each, tanh activations.
Double backpropagation is used to compute second-order spatial derivatives
via two sequential torch.autograd.grad calls with create_graph=True.
"""

import torch
import torch.nn as nn
from pinn.utils import ALPHA


class PINN(nn.Module):
    """
    Physics-Informed Neural Network.

    Input:  (x, t) — spatial coordinate and time, each shape (N, 1)
    Output: u       — predicted PDE solution, shape (N, 1)

    The network approximates u(x,t) and its residual is penalised via
    the heat equation: r = u_t - alpha * u_xx = 0.
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 4) -> None:
        super().__init__()

        # Input layer: [x, t] -> hidden
        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), nn.Tanh()]

        # Hidden layers
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]

        # Output layer: hidden -> u
        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)

        # Initialise weights with Xavier uniform to keep activations stable
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass. Concatenates x and t then passes through the MLP.

        Args:
            x: shape (N, 1), requires_grad=True for PDE residual computation
            t: shape (N, 1), requires_grad=True for PDE residual computation

        Returns:
            u: shape (N, 1), network prediction of the solution
        """
        inputs = torch.cat([x, t], dim=1)  # (N, 2)
        return self.net(inputs)             # (N, 1)

    def compute_pde_residual(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute the PDE residual r = u_t - alpha * u_xx at the given points.

        This method performs *double backpropagation*:
          1. First-order: differentiate u w.r.t. t  -> u_t
                          differentiate u w.r.t. x  -> u_x
          2. Second-order: differentiate u_x w.r.t. x -> u_xx
             This second call requires the first-order gradient graph to still
             exist, which is why create_graph=True is mandatory in step 1.

        Args:
            x: interior collocation points, shape (N, 1), requires_grad=True
            t: interior collocation points, shape (N, 1), requires_grad=True

        Returns:
            residual: shape (N, 1), should be near zero for the correct solution
        """
        u = self.forward(x, t)  # network prediction; shape (N, 1)

        # --- First-order derivative w.r.t. t ---
        # create_graph=True retains the computational graph of this gradient
        # so that we can differentiate THROUGH it in subsequent calls.
        # Without create_graph=True the graph is freed and the second-order
        # spatial derivative below would raise a RuntimeError.
        u_t = torch.autograd.grad(
            outputs=u,
            inputs=t,
            grad_outputs=torch.ones_like(u),  # chain-rule seed: du/dt summed
            create_graph=True,                # KEEP graph for second backprop
            retain_graph=True,                # keep u's graph for the x gradient
        )[0]  # shape (N, 1)

        # --- First-order derivative w.r.t. x ---
        # Again create_graph=True because we need to differentiate u_x once more.
        u_x = torch.autograd.grad(
            outputs=u,
            inputs=x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,   # KEEP graph — u_x itself will be differentiated
            retain_graph=True,
        )[0]  # shape (N, 1)

        # --- Second-order derivative w.r.t. x (the double-backprop step) ---
        # We differentiate u_x (itself a gradient) with respect to x.
        # This is only possible because u_x was computed with create_graph=True,
        # meaning u_x's own computational graph is still live.
        # create_graph=True here allows loss.backward() to propagate through
        # u_xx into the network weights during training.
        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,   # needed so the training loss can backprop through u_xx
        )[0]  # shape (N, 1)

        # Heat equation residual: u_t - alpha * u_xx = 0
        residual = u_t - ALPHA * u_xx  # shape (N, 1)
        return residual
