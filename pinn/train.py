# Training loop: Adam phase then L-BFGS refinement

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

N_INTERIOR = 2000   # interior collocation points for PDE residual
N_BOUNDARY = 500    # boundary + IC collocation points
ADAM_STEPS = 3000
LBFGS_MAX_ITER = 500
LOG_EVERY = 50      # log metrics every N Adam steps


def _grad_norm(model: nn.Module) -> float:
    """L2 norm of all parameter gradients."""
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
    """Return (composite loss, data loss, residual loss)."""
    # Boundary condition loss
    u_pred_bc = model(x_bc, t_bc)
    loss_bc = nn.functional.mse_loss(u_pred_bc, u_bc)

    # Initial condition loss
    u_pred_ic = model(x_ic, t_ic)
    loss_ic = nn.functional.mse_loss(u_pred_ic, u_ic)

    loss_data = loss_bc + loss_ic

    # PDE residual loss
    residual = model.compute_pde_residual(x_int, t_int)
    loss_res = nn.functional.mse_loss(residual, torch.zeros_like(residual))

    loss = w_data * loss_data + w_residual * loss_res
    return loss, loss_data.detach(), loss_res.detach()


def train(
    w_data: float = 1.0,
    w_residual: float = 1.0,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[PINN, dict]:
    """Train a fresh PINN; returns (model, history)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fix_seed(42)
    model = PINN().to(device).to(torch.float64)

    x_int, t_int = sample_interior(N_INTERIOR, device)
    x_bc, t_bc, u_bc = sample_boundary(N_BOUNDARY, device)
    x_ic, t_ic, u_ic = sample_initial(N_BOUNDARY, device)

    x_bc, t_bc, u_bc = x_bc.to(device), t_bc.to(device), u_bc.to(device)
    x_ic, t_ic, u_ic = x_ic.to(device), t_ic.to(device), u_ic.to(device)

    history: dict = {"adam": [], "lbfgs": []}

    # Phase 1: Adam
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
                "step": step, "phase": "adam",
                "loss": loss.item(), "loss_data": l_data.item(),
                "loss_residual": l_res.item(), "grad_norm": grad_norm,
            }
            history["adam"].append(entry)
            if verbose:
                print(
                    f"  Step {step:5d} | loss={loss.item():.4e} | "
                    f"L_data={l_data.item():.4e} | L_res={l_res.item():.4e} | "
                    f"|grad|={grad_norm:.4e}"
                )

    # Phase 2: L-BFGS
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
                "step": ADAM_STEPS + step_num, "phase": "lbfgs",
                "loss": loss.item(), "loss_data": l_data.item(),
                "loss_residual": l_res.item(), "grad_norm": grad_norm,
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

    _, l_data_final, l_res_final = compute_losses(
        model, x_int, t_int, x_bc, t_bc, u_bc, x_ic, t_ic, u_ic,
        w_data, w_residual,
    )
    if verbose:
        total_loss_final = w_data * l_data_final.item() + w_residual * l_res_final.item()
        print(f"\n  Final loss: {total_loss_final:.4e}")

    return model, history


def weight_sweep(
    device: torch.device | None = None,
    output_dir: Path = Path("outputs"),
) -> list[dict]:
    """Train with w_residual in [0.01, 0.1, 1, 10, 100] and log final losses."""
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

        last_adam = history["adam"][-1] if history["adam"] else {}
        last_lbfgs = history["lbfgs"][-1] if history["lbfgs"] else {}
        last = last_lbfgs if last_lbfgs else last_adam

        result = {
            "w_residual": w_res, "w_data": w_data,
            "final_loss": last.get("loss"),
            "final_loss_data": last.get("loss_data"),
            "final_loss_residual": last.get("loss_residual"),
        }
        sweep_results.append(result)

        run_path = output_dir / f"history_wres_{str(w_res).replace('.', 'p')}.json"
        with open(run_path, "w") as f:
            json.dump(history, f, indent=2)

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


def train_and_save(
    output_dir: Path = Path("outputs"),
    device: torch.device | None = None,
    run_sweep: bool = True,
) -> tuple[PINN, dict, list[dict]]:
    """Train canonical model (w=1,1), save artefacts, optionally run weight sweep."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Training canonical model (w_data=1.0, w_residual=1.0) ...")
    model, history = train(w_data=1.0, w_residual=1.0, device=device, verbose=True)

    torch.save(model.state_dict(), output_dir / "model.pt")

    with open(output_dir / "history_canonical.json", "w") as f:
        json.dump(history, f, indent=2)

    sweep_results = weight_sweep(device=device, output_dir=output_dir) if run_sweep else []

    return model, history, sweep_results
