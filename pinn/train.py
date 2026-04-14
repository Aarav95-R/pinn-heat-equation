"""
train.py — Training loop for the PINN.

Strategy:
  Phase 1: Adam optimiser (lr=1e-3, 3000 steps) — fast descent into a good basin.
  Phase 2: L-BFGS (max_iter=500) — second-order refinement for tight convergence.

Loss:
  L = w_data * L_data + w_residual * L_residual
  L_data     : MSE on boundary (u=0) + initial condition (u=sin(pi*x)) points
  L_residual : MSE of PDE residual on interior collocation points

Weight sweep:
  5 independent training runs with w_residual in {0.01, 0.1, 1.0, 10.0, 100.0}
  and w_data=1.0 fixed. Demonstrates numerical instability as w_residual grows.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from pinn.model import PINN
from pinn.utils import (
    ALPHA,
    analytical_solution,
    fix_seed,
    sample_boundary,
    sample_initial,
    sample_interior,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_INTERIOR = 2000   # interior collocation points for PDE residual
N_BOUNDARY = 500    # boundary + IC collocation points
ADAM_STEPS = 3000
LBFGS_MAX_ITER = 500
LOG_EVERY = 50      # log metrics every N Adam steps


# ---------------------------------------------------------------------------
# Core training helpers
# ---------------------------------------------------------------------------

def _grad_norm(model: nn.Module) -> float:
    """Compute the L2 norm of all parameter gradients (after a backward pass)."""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm().item() ** 2
    return total ** 0.5


def compute_losses(
    model: PINN,
    x_int: torch.Tensor,
    t_int: torch.Tensor,
    x_bc: torch.Tensor,
    t_bc: torch.Tensor,
    u_bc: torch.Tensor,
    x_ic: torch.Tensor,
    t_ic: torch.Tensor,
    u_ic: torch.Tensor,
    w_data: float,
    w_residual: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute composite loss and its two components.

    Returns:
        loss:        scalar composite loss
        loss_data:   data fidelity term (BC + IC)
        loss_res:    PDE residual term
    """
    # --- Data loss ---
    # Boundary: u(0,t) = u(1,t) = 0
    u_pred_bc = model(x_bc, t_bc)
    loss_bc = nn.functional.mse_loss(u_pred_bc, u_bc)

    # Initial condition: u(x,0) = sin(pi*x)
    u_pred_ic = model(x_ic, t_ic)
    loss_ic = nn.functional.mse_loss(u_pred_ic, u_ic)

    loss_data = loss_bc + loss_ic

    # --- PDE residual loss ---
    residual = model.compute_pde_residual(x_int, t_int)
    loss_res = nn.functional.mse_loss(residual, torch.zeros_like(residual))

    # --- Composite loss ---
    loss = w_data * loss_data + w_residual * loss_res

    return loss, loss_data.detach(), loss_res.detach()


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    w_data: float = 1.0,
    w_residual: float = 1.0,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[PINN, dict]:
    """
    Train a fresh PINN with the given loss weights.

    Returns:
        model:   trained PINN
        history: dict with keys 'adam' and 'lbfgs', each a list of log entries
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fix_seed(42)

    model = PINN().to(device).to(torch.float64)

    # --- Collocation points ---
    x_int, t_int = sample_interior(N_INTERIOR, device)
    x_bc, t_bc, u_bc = sample_boundary(N_BOUNDARY, device)
    x_ic, t_ic, u_ic = sample_initial(N_BOUNDARY, device)

    # Move data tensors to device (they don't need grad)
    x_bc, t_bc, u_bc = x_bc.to(device), t_bc.to(device), u_bc.to(device)
    x_ic, t_ic, u_ic = x_ic.to(device), t_ic.to(device), u_ic.to(device)

    history: dict = {"adam": [], "lbfgs": []}

    # -----------------------------------------------------------------------
    # Phase 1: Adam
    # -----------------------------------------------------------------------
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Training — w_data={w_data}, w_residual={w_residual}")
        print(f"{'='*60}")
        print(f"  Device: {device}")
        print(f"  Phase 1: Adam ({ADAM_STEPS} steps)")

    for step in range(1, ADAM_STEPS + 1):
        optimiser.zero_grad()

        loss, l_data, l_res = compute_losses(
            model, x_int, t_int, x_bc, t_bc, u_bc, x_ic, t_ic, u_ic,
            w_data, w_residual,
        )

        loss.backward()
        optimiser.step()

        if step % LOG_EVERY == 0 or step == 1:
            grad_norm = _grad_norm(model)
            entry = {
                "step": step,
                "phase": "adam",
                "loss": loss.item(),
                "loss_data": l_data.item(),
                "loss_residual": l_res.item(),
                "grad_norm": grad_norm,
            }
            history["adam"].append(entry)

            if verbose:
                print(
                    f"  Step {step:5d} | loss={loss.item():.4e} | "
                    f"L_data={l_data.item():.4e} | L_res={l_res.item():.4e} | "
                    f"|grad|={grad_norm:.4e}"
                )

    # -----------------------------------------------------------------------
    # Phase 2: L-BFGS
    # -----------------------------------------------------------------------
    if verbose:
        print(f"\n  Phase 2: L-BFGS (max_iter={LBFGS_MAX_ITER})")

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        max_iter=LBFGS_MAX_ITER,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    lbfgs_step_counter = [0]

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        loss, l_data, l_res = compute_losses(
            model, x_int, t_int, x_bc, t_bc, u_bc, x_ic, t_ic, u_ic,
            w_data, w_residual,
        )
        loss.backward()

        lbfgs_step_counter[0] += 1
        step_num = lbfgs_step_counter[0]

        if step_num % 50 == 0 or step_num == 1:
            grad_norm = _grad_norm(model)
            entry = {
                "step": ADAM_STEPS + step_num,
                "phase": "lbfgs",
                "loss": loss.item(),
                "loss_data": l_data.item(),
                "loss_residual": l_res.item(),
                "grad_norm": grad_norm,
            }
            history["lbfgs"].append(entry)

            if verbose:
                print(
                    f"  L-BFGS {step_num:4d} | loss={loss.item():.4e} | "
                    f"L_data={l_data.item():.4e} | L_res={l_res.item():.4e} | "
                    f"|grad|={grad_norm:.4e}"
                )

        return loss

    lbfgs.step(closure)

    # Log the final state after L-BFGS
    _, l_data_final, l_res_final = compute_losses(
        model, x_int, t_int, x_bc, t_bc, u_bc, x_ic, t_ic, u_ic,
        w_data, w_residual,
    )

    if verbose:
        total_loss_final = w_data * l_data_final.item() + w_residual * l_res_final.item()
        print(f"\n  Final loss: {total_loss_final:.4e}")

    return model, history


# ---------------------------------------------------------------------------
# Weight sweep
# ---------------------------------------------------------------------------

def weight_sweep(
    device: torch.device | None = None,
    output_dir: Path = Path("outputs"),
) -> list[dict]:
    """
    Train 5 models with different w_residual values and log final losses.

    w_residual values: [0.01, 0.1, 1.0, 10.0, 100.0]
    w_data = 1.0 (fixed)

    This sweep directly surfaces numerical instability: very high w_residual
    causes the gradient of the residual loss to dominate, making optimisation
    unstable; very low w_residual means the PDE constraint is nearly ignored.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    w_residual_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    w_data = 1.0

    sweep_results = []

    print("\n" + "=" * 60)
    print("  Weight Sweep (w_data=1.0 fixed)")
    print("=" * 60)

    for w_res in w_residual_values:
        print(f"\n  --- w_residual = {w_res} ---")
        model, history = train(w_data=w_data, w_residual=w_res, device=device, verbose=True)

        # Extract the very last log entries
        last_adam = history["adam"][-1] if history["adam"] else {}
        last_lbfgs = history["lbfgs"][-1] if history["lbfgs"] else {}
        last = last_lbfgs if last_lbfgs else last_adam

        result = {
            "w_residual": w_res,
            "w_data": w_data,
            "final_loss": last.get("loss"),
            "final_loss_data": last.get("loss_data"),
            "final_loss_residual": last.get("loss_residual"),
        }
        sweep_results.append(result)

        # Save per-run history
        run_path = output_dir / f"history_wres_{str(w_res).replace('.', 'p')}.json"
        with open(run_path, "w") as f:
            json.dump(history, f, indent=2)

    # Save sweep summary
    summary_path = output_dir / "weight_sweep_results.json"
    with open(summary_path, "w") as f:
        json.dump(sweep_results, f, indent=2)

    print("\n  Weight sweep complete. Summary:")
    print(f"  {'w_residual':>12}  {'final_loss':>14}  {'L_data':>14}  {'L_res':>14}")
    for r in sweep_results:
        print(
            f"  {r['w_residual']:>12}  "
            f"{r['final_loss']:>14.4e}  "
            f"{r['final_loss_data']:>14.4e}  "
            f"{r['final_loss_residual']:>14.4e}"
        )

    return sweep_results


# ---------------------------------------------------------------------------
# Convenience: train a single canonical model and save artefacts
# ---------------------------------------------------------------------------

def train_and_save(
    output_dir: Path = Path("outputs"),
    device: torch.device | None = None,
    run_sweep: bool = True,
) -> tuple[PINN, dict, list[dict]]:
    """
    Train the canonical model (w_data=1, w_residual=1) and run the weight sweep.

    Saves:
      outputs/model.pt                     — saved model state dict
      outputs/history_canonical.json       — training log for the canonical run
      outputs/history_wres_*.json          — per-run logs for the weight sweep
      outputs/weight_sweep_results.json    — sweep summary
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Training canonical model (w_data=1.0, w_residual=1.0) ...")
    model, history = train(w_data=1.0, w_residual=1.0, device=device, verbose=True)

    # Save model
    torch.save(model.state_dict(), output_dir / "model.pt")

    # Save canonical history
    with open(output_dir / "history_canonical.json", "w") as f:
        json.dump(history, f, indent=2)

    # Weight sweep
    if run_sweep:
        sweep_results = weight_sweep(device=device, output_dir=output_dir)
    else:
        sweep_results = []

    return model, history, sweep_results
