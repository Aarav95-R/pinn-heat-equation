"""
visualise.py — All plots for the PINN heat-equation project.

Plots produced:
  1. Predicted vs analytical u(x,t) — side-by-side heatmaps
  2. Absolute error heatmap
  3. Loss curves (total, data, residual) with Adam / L-BFGS phase marker
  4. Gradient norm vs training step
  5. Bar chart — final composite loss across weight sweep runs
  6. Collocation scale benchmark — wall time vs n_colloc (log-scale x-axis)

All figures saved to outputs/figures/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

from pinn.model import PINN
from pinn.utils import analytical_solution, fix_seed, make_grid

FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

NX = 100  # grid resolution for heatmaps
NT = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model(model_path: Path, device: torch.device) -> PINN:
    model = PINN().to(device).to(torch.float64)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def _history_to_arrays(history: dict) -> tuple[np.ndarray, ...]:
    """
    Flatten Adam + L-BFGS history dicts into numpy arrays.
    Returns: steps, loss, loss_data, loss_res, grad_norm, adam_lbfgs_step
    """
    all_entries = history.get("adam", []) + history.get("lbfgs", [])
    steps = np.array([e["step"] for e in all_entries])
    loss = np.array([e["loss"] for e in all_entries])
    loss_data = np.array([e["loss_data"] for e in all_entries])
    loss_res = np.array([e["loss_residual"] for e in all_entries])
    grad_norm = np.array([e["grad_norm"] for e in all_entries])

    # Step at which L-BFGS starts
    adam_steps = [e["step"] for e in history.get("adam", [])]
    adam_lbfgs_step = max(adam_steps) if adam_steps else None

    return steps, loss, loss_data, loss_res, grad_norm, adam_lbfgs_step


# ---------------------------------------------------------------------------
# Plot 1 & 2: Solution heatmaps + error
# ---------------------------------------------------------------------------

def plot_solution_and_error(
    model: PINN,
    device: torch.device,
    output_dir: Path = FIG_DIR,
) -> None:
    """
    Plot 1: Predicted vs analytical u(x,t) as side-by-side heatmaps.
    Plot 2: Absolute error |u_pred - u_exact|.
    """
    fix_seed(42)

    with torch.no_grad():
        x_grid, t_grid = make_grid(NX, NT, device)
        u_pred = model(x_grid, t_grid).cpu().numpy().reshape(NX, NT)
        u_exact = analytical_solution(x_grid, t_grid).cpu().numpy().reshape(NX, NT)

    x_vals = np.linspace(0, 1, NX)
    t_vals = np.linspace(0, 1, NT)
    error = np.abs(u_pred - u_exact)

    vmin = min(u_pred.min(), u_exact.min())
    vmax = max(u_pred.max(), u_exact.max())

    # --- Plot 1: side-by-side heatmaps ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, data, title in zip(
        axes,
        [u_pred, u_exact],
        ["PINN prediction  $\\hat{u}(x,t)$", "Analytical solution  $u(x,t)$"],
    ):
        im = ax.pcolormesh(
            t_vals, x_vals, data,
            cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="auto"
        )
        ax.set_xlabel("$t$", fontsize=13)
        ax.set_ylabel("$x$", fontsize=13)
        ax.set_title(title, fontsize=13)
        fig.colorbar(im, ax=ax, label="$u$")

    fig.suptitle(
        "1D Heat Equation  $u_t = \\alpha\\, u_{xx}$,  $\\alpha=0.01$",
        fontsize=14, y=1.01
    )
    fig.tight_layout()
    save_path = output_dir / "plot1_solution_heatmaps.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")

    # --- Plot 2: absolute error ---
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.pcolormesh(t_vals, x_vals, error, cmap="hot_r", shading="auto")
    ax.set_xlabel("$t$", fontsize=13)
    ax.set_ylabel("$x$", fontsize=13)
    ax.set_title("Absolute error  $|\\hat{u} - u|$", fontsize=13)
    fig.colorbar(im, ax=ax, label="$|\\hat{u} - u|$")
    fig.tight_layout()
    save_path = output_dir / "plot2_error_heatmap.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Plots 3 & 4: Loss curves and gradient norm
# ---------------------------------------------------------------------------

def plot_loss_curves(
    history: dict,
    output_dir: Path = FIG_DIR,
) -> None:
    """
    Plot 3: Loss components (total, data, residual) vs step.
             A vertical dashed line marks the Adam → L-BFGS transition.
    Plot 4: Gradient norm vs step, same transition marker.
    """
    steps, loss, loss_data, loss_res, grad_norm, transition = _history_to_arrays(history)

    # --- Plot 3: loss curves ---
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.semilogy(steps, loss, label="Total loss", lw=2, color="black")
    ax.semilogy(steps, loss_data, label="$L_{data}$", lw=1.5, linestyle="--", color="steelblue")
    ax.semilogy(steps, loss_res, label="$L_{residual}$", lw=1.5, linestyle=":", color="tomato")

    if transition is not None:
        ax.axvline(
            transition, color="gray", linestyle="-.", lw=1.5,
            label=f"Adam → L-BFGS (step {transition})"
        )

    ax.set_xlabel("Training step", fontsize=12)
    ax.set_ylabel("Loss (log scale)", fontsize=12)
    ax.set_title("Training loss curves", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_path = output_dir / "plot3_loss_curves.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")

    # --- Plot 4: gradient norm ---
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(steps, grad_norm, lw=1.5, color="purple")

    if transition is not None:
        ax.axvline(transition, color="gray", linestyle="-.", lw=1.5,
                   label=f"Adam → L-BFGS (step {transition})")
        ax.legend(fontsize=11)

    ax.set_xlabel("Training step", fontsize=12)
    ax.set_ylabel("Gradient norm (log scale)", fontsize=12)
    ax.set_title("Gradient norm vs training step", fontsize=13)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_path = output_dir / "plot4_grad_norm.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Plot 5: Weight sweep bar chart
# ---------------------------------------------------------------------------

def plot_weight_sweep(
    sweep_results: list[dict],
    output_dir: Path = FIG_DIR,
) -> None:
    """
    Plot 5: Bar chart of final composite loss for each w_residual value.
    Highlights numerical instability when w_residual is extreme.
    """
    w_vals = [r["w_residual"] for r in sweep_results]
    losses = [r["final_loss"] for r in sweep_results]
    labels = [str(w) for w in w_vals]

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(w_vals)))
    bars = ax.bar(labels, losses, color=colors, edgecolor="black", linewidth=0.8)

    # Annotate each bar with its value
    for bar, val in zip(bars, losses):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.05,
            f"{val:.2e}",
            ha="center", va="bottom", fontsize=9
        )

    ax.set_yscale("log")
    ax.set_xlabel("$w_{residual}$  (w_data = 1.0 fixed)", fontsize=12)
    ax.set_ylabel("Final composite loss (log scale)", fontsize=12)
    ax.set_title("Weight sweep: effect of $w_{residual}$ on final loss", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_path = output_dir / "plot5_weight_sweep.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Plot 6: Collocation scale benchmark
# ---------------------------------------------------------------------------

def plot_scale_benchmark(
    benchmark_results: list[dict],
    output_dir: Path = FIG_DIR,
) -> None:
    """
    Plot 6: Wall time (ms per step) vs n_colloc for CPU and GPU.
    x-axis is log-scaled to show the super-linear scaling of double backprop.
    """
    # Group by device
    data: dict[str, tuple[list, list]] = {}
    for row in benchmark_results:
        dev = row["device"]
        if dev not in data:
            data[dev] = ([], [])
        data[dev][0].append(row["n_colloc"])
        data[dev][1].append(row["ms_per_step"])

    fig, ax = plt.subplots(figsize=(8, 5))

    colors_map = {"cpu": "steelblue", "cuda": "tomato"}
    markers_map = {"cpu": "o", "cuda": "s"}

    for dev, (ns, times) in data.items():
        ax.plot(
            ns, times,
            marker=markers_map.get(dev, "^"),
            color=colors_map.get(dev, "gray"),
            label=dev.upper(),
            lw=2, markersize=7,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of collocation points  (log scale)", fontsize=12)
    ax.set_ylabel("Wall time per step (ms)", fontsize=12)
    ax.set_title(
        "Collocation scale benchmark\n"
        "(forward + PDE residual, 100-step average)",
        fontsize=13
    )
    ax.legend(fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_path = output_dir / "plot6_scale_benchmark.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def visualise_all(
    model_path: Path = Path("outputs/model.pt"),
    history_path: Path = Path("outputs/history_canonical.json"),
    sweep_path: Path = Path("outputs/weight_sweep_results.json"),
    benchmark_path: Path = Path("outputs/colloc_benchmark.csv"),
    output_dir: Path = FIG_DIR,
) -> None:
    """Produce all 6 plots from saved artefacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Generating visualisations")
    print("=" * 60)

    # --- Plots 1 & 2: heatmaps ---
    if model_path.exists():
        model = _load_model(model_path, device)
        plot_solution_and_error(model, device, output_dir)
    else:
        print(f"  [skip] model not found: {model_path}")

    # --- Plots 3 & 4: loss + grad norm ---
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        plot_loss_curves(history, output_dir)
    else:
        print(f"  [skip] history not found: {history_path}")

    # --- Plot 5: weight sweep ---
    if sweep_path.exists():
        with open(sweep_path) as f:
            sweep_results = json.load(f)
        plot_weight_sweep(sweep_results, output_dir)
    else:
        print(f"  [skip] sweep results not found: {sweep_path}")

    # --- Plot 6: benchmark ---
    if benchmark_path.exists():
        import csv
        with open(benchmark_path) as f:
            reader = csv.DictReader(f)
            benchmark_results = [
                {
                    "n_colloc": int(r["n_colloc"]),
                    "device": r["device"],
                    "ms_per_step": float(r["ms_per_step"]),
                }
                for r in reader
            ]
        plot_scale_benchmark(benchmark_results, output_dir)
    else:
        print(f"  [skip] benchmark CSV not found: {benchmark_path}")

    print(f"\n  All figures saved to {output_dir}/")
