from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Heavy imports stay inside main(), see train.py.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Give a trained agent more dynamics networks, so it can doubt itself."
    )
    parser.add_argument("--checkpoint-path", type=str, default="models/latent_mpc_highway.pt")
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--members", type=int, default=2, help="how many networks to add")
    parser.add_argument("--env-steps", type=int, default=25_000)
    parser.add_argument("--updates", type=int, default=12_000, help="per added network")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=900_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from LatentMPC.training.extra_dynamics import (
        collect_driving,
        train_member,
        with_extra_dynamics,
    )
    from LatentMPC.training.replay_buffer import ReplayBuffer
    from LatentMPC.training.trainer import LatentMPCAgent, resolve_device

    torch.manual_seed(args.seed)
    agent = LatentMPCAgent.load(args.checkpoint_path, resolve_device(args.device))
    # Room for the extra final frame of every episode, however short.
    replay = ReplayBuffer(int(args.env_steps * 1.3) + 1_000, agent.config.model.obs_shape)
    print(f"Collecting {args.env_steps} steps of driving", flush=True)
    collect_driving(agent, replay, env_steps=args.env_steps, n_envs=args.n_envs, seed=args.seed)
    first = agent.config.model.dynamics_members
    agent = with_extra_dynamics(agent, args.members)
    for member in range(first, first + args.members):
        train_member(
            agent,
            member,
            replay,
            updates=args.updates,
            log=lambda update, metrics, member=member: print(
                {"network": member + 1, "update": update, **metrics}, flush=True
            ),
            log_every=1_000,
        )
        print({"checkpoint_path": str(agent.save(args.save_path))}, flush=True)


if __name__ == "__main__":
    main()
