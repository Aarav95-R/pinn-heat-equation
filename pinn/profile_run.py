# PyTorch profiler and collocation scale benchmark

import csv
import time
from pathlib import Path

import torch

from pinn.model import PINN
from pinn.utils import fix_seed, sample_interior, sample_boundary, sample_initial

N_PROFILE_INTERIOR = 2000
N_PROFILE_BOUNDARY = 500
BENCHMARK_REPEATS = 100


def run_profiler(device: torch.device | None = None, output_dir: Path = Path("outputs")) -> None:
    """Profile one full Adam training step and print top-10 ops."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir.mkdir(parents=True, exist_ok=True)

    fix_seed(42)
    model = PINN().to(device).to(torch.float64)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_int, t_int = sample_interior(N_PROFILE_INTERIOR, device)
    x_bc, t_bc, u_bc = sample_boundary(N_PROFILE_BOUNDARY, device)
    x_ic, t_ic, u_ic = sample_initial(N_PROFILE_BOUNDARY, device)
    x_bc, t_bc, u_bc = x_bc.to(device), t_bc.to(device), u_bc.to(device)
    x_ic, t_ic, u_ic = x_ic.to(device), t_ic.to(device), u_ic.to(device)

    import torch.nn as nn

    def one_step() -> None:
        optimiser.zero_grad()
        u_pred_bc = model(x_bc, t_bc)
        loss_bc = nn.functional.mse_loss(u_pred_bc, u_bc)
        u_pred_ic = model(x_ic, t_ic)
        loss_ic = nn.functional.mse_loss(u_pred_ic, u_ic)
        loss_data = loss_bc + loss_ic
        residual = model.compute_pde_residual(x_int, t_int)
        loss_res = nn.functional.mse_loss(residual, torch.zeros_like(residual))
        loss = loss_data + loss_res
        loss.backward()
        optimiser.step()

    one_step()  # warm-up

    print("\n" + "=" * 60)
    print("  PyTorch Profiler — single training step")
    print("=" * 60)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            *(
                [torch.profiler.ProfilerActivity.CUDA]
                if torch.cuda.is_available()
                else []
            ),
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        one_step()

    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=10)
    print(table)

    trace_path = output_dir / "profile_trace.json"
    prof.export_chrome_trace(str(trace_path))
    print(f"\n  Trace saved to {trace_path}")


def _time_n_steps(model: PINN, n_colloc: int, n_repeats: int, device: torch.device) -> float:
    """Return total wall time in seconds for n_repeats of forward+residual."""
    x, t = sample_interior(n_colloc, device)

    _ = model.compute_pde_residual(x, t)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(n_repeats):
        residual = model.compute_pde_residual(x, t)
        x = x.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)

    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter() - start


def run_scale_benchmark(output_dir: Path = Path("outputs")) -> list[dict]:
    """Benchmark forward+residual wall time across collocation sizes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_colloc_values = [500, 1000, 5000, 10000, 50000]
    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))

    fix_seed(42)
    model_cpu = PINN().to(torch.float64)
    model_cpu.eval()

    results = []

    print("\n" + "=" * 60)
    print("  Collocation Scale Benchmark")
    print("=" * 60)
    print(f"  {'n_colloc':>10}  {'device':>6}  {'wall_time_s':>12}  {'ms_per_step':>12}")

    for dev in devices_to_test:
        model = model_cpu if dev.type == "cpu" else model_cpu.to(dev)

        for n in n_colloc_values:
            wall_time = _time_n_steps(model, n, BENCHMARK_REPEATS, dev)
            ms_per_step = (wall_time / BENCHMARK_REPEATS) * 1000

            row = {
                "n_colloc": n, "device": dev.type,
                "wall_time_s": round(wall_time, 6),
                "ms_per_step": round(ms_per_step, 4),
                "n_repeats": BENCHMARK_REPEATS,
            }
            results.append(row)
            print(f"  {n:>10}  {dev.type:>6}  {wall_time:>12.4f}  {ms_per_step:>12.4f}")

    csv_path = output_dir / "colloc_benchmark.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n  Benchmark saved to {csv_path}")
    return results


def run_all(output_dir: Path = Path("outputs")) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_profiler(device=device, output_dir=output_dir)
    results = run_scale_benchmark(output_dir=output_dir)
    return results
