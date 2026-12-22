from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Heavy imports stay inside main(): spawned env workers re-import this file, and
# importing torch in each of them would waste several GB.

ACTION_NAMES = ("LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare what the model imagined with what really happened."
    )
    parser.add_argument("--checkpoint-path", type=str, default="models/latent_mpc_highway.pt")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--step", type=int, default=None,
                        help="Episode step to imagine from. Default: just before the episode ends.")
    parser.add_argument("--output", type=str, default="outputs/imagination.png")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def to_rgb(grid):
    """``[C, W, H]`` in [0, 1] with presence, speed, on_lane, on_road -> image (x to the right)."""
    import numpy as np

    presence, _, lane, road = grid[:4]
    image = np.repeat((0.15 + 0.35 * road)[..., None], 3, axis=-1)
    image = np.maximum(image, 0.75 * lane[..., None])
    car = np.array([1.0, 0.45, 0.1])
    image = image * (1 - presence[..., None]) + car * presence[..., None]
    return np.clip(image.transpose(1, 0, 2), 0, 1)


def main() -> None:
    args = parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from LatentMPC.evaluation import run_episodes
    from LatentMPC.training.replay_buffer import ReplayBuffer
    from LatentMPC.training.trainer import LatentMPCAgent, resolve_device, resolve_path

    agent = LatentMPCAgent.load(args.checkpoint_path, resolve_device(args.device))
    stack = agent.config.model.frame_stack
    replay = ReplayBuffer(200, agent.config.model.obs_shape)
    planner = agent.driving_planner()
    shown = agent.config.loss.horizon  # as far as the model was trained to look
    run_episodes(
        lambda frames: agent.act(frames, planner=planner),
        [args.seed],
        n_envs=1,
        stack=stack,
        replay=replay,
        heading=agent.config.model.observe_heading,
    )
    first, last = replay.episodes[0]
    length = last - first
    begin = max(0, length - shown) if args.step is None else args.step
    if not 0 <= begin < length:
        raise SystemExit(f"--step must be in [0, {length - 1}] for this episode.")
    steps = min(shown, length - begin)

    def encode(t: int):
        index = [max(first, first + t - back) for back in range(stack - 1, -1, -1)]
        return agent.model.encode(torch.as_tensor(replay.obs[index])[None].to(agent.device))

    def decode(z):
        return agent.decoder(z)[0].float().sigmoid().cpu().numpy()

    with torch.no_grad():
        z = encode(begin)
        index = [max(first, first + begin - back) for back in range(stack - 1, -1, -1)]
        frames = torch.as_tensor(replay.obs[index])[None].to(agent.device)
        plan = planner.plan_views(agent.views(frames, mirror_check=planner.mirror_check))
        rows = [("now", replay.obs[first + begin] / 255.0, decode(z), decode(z))]
        # Follow the executed actions, so any difference is the model's error.
        for k in range(steps):
            t = first + begin + k
            action = int(replay.action[t])
            z, reward_logits, termination = agent.model.step(
                z, torch.tensor([action], device=agent.device)
            )
            reward = float(agent.model.reward_bins.decode(reward_logits))
            title = (
                f"+{k + 1}s {ACTION_NAMES[action]}   reward {reward:+.1f} (real "
                f"{replay.reward[t]:+.1f})   crash {float(termination.sigmoid().mean()):.0%} "
                f"(real {'yes' if replay.terminated[t] else 'no'})"
            )
            rows.append((title, replay.obs[t + 1] / 255.0, decode(encode(begin + k + 1)), decode(z)))

    figure, axes = plt.subplots(len(rows), 3, figsize=(16, 1.75 * len(rows)), squeeze=False)
    extent = (-50, 50, 12, -12)
    for row, (title, *grids) in zip(axes, rows):
        for axis, grid in zip(row, grids):
            axis.imshow(to_rgb(np.asarray(grid)), extent=extent, aspect="auto")
            axis.set_yticks([])
        row[1].set_title(title, fontsize=9)
    for axis, name in zip(axes[-1], ("real", "decoded from the real frame", "imagined")):
        axis.set_xlabel(f"{name}  (metres from own car)")
    planned = " ".join(ACTION_NAMES[a] for a in plan.sequence[0].tolist())
    figure.suptitle(f"seed {args.seed}, step {begin} of {length}. Plan made here: {planned}")
    figure.tight_layout()
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=90)
    print({"image": str(output)})


if __name__ == "__main__":
    main()
