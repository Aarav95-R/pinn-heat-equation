# Entry point: train → profile → visualise

import argparse
from pathlib import Path

import torch

from pinn.train import train_and_save, weight_sweep
from pinn.profile_run import run_all as run_profile
from pinn.visualise import visualise_all
from pinn.utils import fix_seed

OUTPUT_DIR = Path("outputs")


def main() -> None:
    parser = argparse.ArgumentParser(description="PINN 1D Heat Equation")
    parser.add_argument("--skip-profile", action="store_true",
                        help="Skip PyTorch profiler and scale benchmark")
    parser.add_argument("--skip-sweep", action="store_true",
                        help="Skip the w_residual weight sweep")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: 'cpu' or 'cuda'")
    args = parser.parse_args()

    fix_seed(42)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nUsing device: {device}")

    print("\n[1/3] Training PINN ...")
    model, history, sweep_results = train_and_save(
        output_dir=OUTPUT_DIR,
        device=device,
        run_sweep=not args.skip_sweep,
    )

    if not args.skip_profile:
        print("\n[2/3] Profiling ...")
        run_profile(output_dir=OUTPUT_DIR)
    else:
        print("\n[2/3] Profiling skipped.")

    print("\n[3/3] Generating plots ...")
    visualise_all(
        model_path=OUTPUT_DIR / "model.pt",
        history_path=OUTPUT_DIR / "history_canonical.json",
        sweep_path=OUTPUT_DIR / "weight_sweep_results.json",
        benchmark_path=OUTPUT_DIR / "colloc_benchmark.csv",
        output_dir=OUTPUT_DIR / "figures",
    )

    print("\nDone. Outputs saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
