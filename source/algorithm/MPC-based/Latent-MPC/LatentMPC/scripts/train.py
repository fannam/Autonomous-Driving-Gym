from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Heavy imports stay inside main(): spawned env workers re-import this file, and
# importing torch in each of them would waste several GB.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the latent-space MPC highway agent.")
    parser.add_argument("--config-path", type=str, default=None)
    parser.add_argument("--env-steps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--metrics-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=21)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from LatentMPC.core.settings import load_config
    from LatentMPC.training.trainer import resolve_path, train

    config = load_config(args.config_path)
    for name, value in (
        ("total_env_steps", args.env_steps),
        ("n_envs", args.n_envs),
        ("model_path", args.save_path and str(Path(args.save_path).resolve())),
        ("metrics_path", args.metrics_path and str(Path(args.metrics_path).resolve())),
    ):
        if value is not None:
            setattr(config.training, name, value)
    train(config, device=args.device, seed=args.seed, max_minutes=args.max_minutes)
    print({"checkpoint_path": str(resolve_path(config.training.model_path))})


if __name__ == "__main__":
    main()
