from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Heavy imports stay inside main(): spawned env workers re-import this file, and
# importing torch in each of them would waste several GB.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a latent-MPC checkpoint.")
    parser.add_argument("--checkpoint-path", type=str, default="models/latent_mpc_highway.pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument("--horizon", type=int, default=None, help="Override planning horizon.")
    parser.add_argument("--n-envs", type=int, default=10)
    parser.add_argument("--stage", choices=("train", "evaluation"), default="train",
                        help="'evaluation' stops an episode once the success distance is reached.")
    parser.add_argument(
        "--second-checkpoint",
        type=str,
        default=None,
        help="another trained model to ask for a second opinion on every plan",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from LatentMPC.evaluation import open_loop_report, run_episodes, summarize
    from LatentMPC.training.replay_buffer import ReplayBuffer
    from LatentMPC.training.trainer import LatentMPCAgent, resolve_device

    agent = LatentMPCAgent.load(args.checkpoint_path, resolve_device(args.device))
    if args.second_checkpoint:
        agent.add_advisor(LatentMPCAgent.load(args.second_checkpoint, agent.device))
    planner = agent.driving_planner(args.horizon)
    replay = ReplayBuffer(args.episodes * 45, agent.config.model.obs_shape)
    episodes = run_episodes(
        lambda frames: agent.act(frames, planner=planner),
        list(range(args.seed_start, args.seed_start + args.episodes)),
        n_envs=args.n_envs,
        stack=agent.config.model.frame_stack,
        replay=replay,
        stage=args.stage,
        heading=agent.config.model.observe_heading,
    )
    print({"horizon": planner.horizon, **summarize(episodes)})
    print({"open_loop": open_loop_report(agent, replay)})


if __name__ == "__main__":
    main()
