# PINN — 1D Heat Equation

A **Physics-Informed Neural Network** (PINN) that solves the 1D heat equation using PyTorch, demonstrating autograd depth, numerical stability investigation, and performance profiling.

---

## Results

The trained network matches the analytical solution to a **relative L2 error of 1.5 × 10⁻⁴** (max absolute error 3.8 × 10⁻⁴), measured on a 201 × 201 grid over x, t ∈ [0, 1] using the saved model in `outputs/model.pt`.

| PINN solution vs analytical | Absolute error |
|---|---|
| ![Solution heatmaps](outputs/figures/plot1_solution_heatmaps.png) | ![Error heatmap](outputs/figures/plot2_error_heatmap.png) |

---

## The PDE

```
u_t = α · u_xx       x ∈ [0,1],  t ∈ [0,1]
u(0,t) = u(1,t) = 0  (Dirichlet boundary conditions)
u(x,0) = sin(πx)     (initial condition)
α = 0.01
```

**Analytical solution:**

```
u(x,t) = exp(−α π² t) · sin(πx)
```

The network learns to satisfy both the boundary/initial data and the PDE simultaneously.

---

## What "double backprop" means here

PINNs enforce the PDE by penalising its residual `r = u_t − α u_xx` at interior collocation points. Computing `u_xx` requires **two sequential calls** to `torch.autograd.grad`:

1. **First call** — differentiate `u` w.r.t. `x` to get `u_x`.  
   `create_graph=True` keeps the gradient computation graph alive so that it can itself be differentiated.

2. **Second call** — differentiate `u_x` w.r.t. `x` to get `u_xx`.  
   This is the "double backprop": we are walking the gradient tape of the first derivative. Only possible because step 1 retained the graph.

When `loss.backward()` is then called for training, PyTorch must propagate through `u_xx`, which is already a second-order object — making this effectively **third-order** graph traversal in total. This is why the residual computation dominates the profiler output.

---

## Repo structure

```
pinn-heat-equation/
│
├── main.py                  Entry point: train → profile → visualise
│
├── pinn/
│   ├── model.py             PINN nn.Module + compute_pde_residual
│   ├── train.py             Adam + L-BFGS training loop, weight sweep
│   ├── profile_run.py       torch.profiler + collocation scale benchmark
│   ├── visualise.py         6 publication-quality plots
│   └── utils.py             Sampling, analytical solution, seed utilities
│
├── outputs/                 Created at runtime
│   ├── model.pt
│   ├── history_canonical.json
│   ├── weight_sweep_results.json
│   ├── colloc_benchmark.csv
│   └── figures/
│       ├── plot1_solution_heatmaps.png
│       ├── plot2_error_heatmap.png
│       ├── plot3_loss_curves.png
│       ├── plot4_grad_norm.png
│       ├── plot5_weight_sweep.png
│       └── plot6_scale_benchmark.png
│
└── requirements.txt
```

---

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Full pipeline (train + profile + visualise)
python main.py

# 3. Skip profiler (faster, no benchmark CSV needed for plots)
python main.py --skip-profile

# 4. Force CPU even when a GPU is present
python main.py --device cpu
```

All outputs land in `outputs/`. Figures are in `outputs/figures/`.

---

## Training strategy

| Phase   | Optimiser | Steps        | Purpose                              |
|---------|-----------|-------------|--------------------------------------|
| Phase 1 | Adam      | 3 000        | Fast descent into a good loss basin  |
| Phase 2 | L-BFGS    | ≤ 500 iters  | Second-order refinement              |

**Loss function:**

```
L = w_data · L_data  +  w_residual · L_residual
```

- `L_data` — MSE on boundary (u=0) and initial condition (u=sin πx) points  
- `L_residual` — MSE of PDE residual `r = u_t − α u_xx` on interior points

---

## Weight sweep

Five independent training runs with `w_residual ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` and `w_data = 1.0` fixed show how the balance between the two loss terms changes what the network learns:

| `w_residual` | Final total loss | Data loss | Residual loss |
|---:|---:|---:|---:|
| 0.01 | 1.06e-06 | 4.69e-07 | 5.93e-05 |
| 0.1 | 8.58e-07 | 2.71e-07 | 5.87e-06 |
| 1.0 | 2.95e-07 | 3.30e-08 | 2.62e-07 |
| **10.0** | **1.66e-07** | **9.43e-09** | 1.56e-08 |
| 100.0 | 3.90e-07 | 1.71e-07 | **2.19e-09** |

- **Small `w_residual` (0.01–0.1)**: the PDE constraint is under-weighted, so the residual stays two to four orders of magnitude higher.
- **Large `w_residual` (100)**: the residual is driven lowest, but the boundary and initial-condition fit gets worse: the optimiser trades data fit for physics.
- **`w_residual` = 10** gave the lowest total and data loss in this sweep, with 1.0 close behind. The canonical run uses 1.0. (Losses are not directly comparable across weights, since the weights change the objective; the error against the analytical solution is the fairer comparison.)

Results are logged to `outputs/weight_sweep_results.json` and visualised in Plot 5.

---

## Profiling notes

`torch.profiler` with `record_shapes=True` and `profile_memory=True` is run for a single training step. The top-10 ops by CPU time are printed to stdout and a Chrome trace is saved to `outputs/profile_trace.json` (open in `chrome://tracing` or [Perfetto](https://ui.perfetto.dev/)).

The collocation scale benchmark times 100 forward+residual passes at 5 grid sizes on CPU (and GPU if available). Results are in `outputs/colloc_benchmark.csv` and visualised on a log-scale x-axis in Plot 6.
