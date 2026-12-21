# Autonomous Driving Gym

Reinforcement-learning experiments for autonomous driving on a local fork of `highway-env`: AlphaZero-style (adversarial, two-agent) self-play and PPO-based (traditional and evolutionary) single-agent training.

## Layout

```
source/
  highway-env/                          # local highway-env fork (editable workspace member)
  algorithm/
    AlphaZero-based/
      autonomous_driving_shared/        # shared adversarial MCTS / game / network / trainer code
      AlphaZero-adversarial-autonomous-driving/        # package AlphaZeroAdversarial
      AlphaZero-meta-adversarial-autonomous-driving/   # package AlphaZeroMetaAdversarial
    PPO-based/
      PPO-traditional/                  # package PPOTraditional
      PPO-evolutionary-algorithm/       # package PPOEvolutionary
    MPC-based/
      Latent-MPC/                       # package LatentMPC
legacy/AlphaZero-based-autonomous-driving/   # original single-agent AlphaZero (package AlphaZero), read-mostly
scripts/     # bash launchers (Kaggle dual-GPU self-play, local PPO train/infer/resume)
notebooks/   # workflow and analysis notebooks
tests/       # pytest suite
tools/       # repo_layout.py (canonical paths), bootstrap helpers
docs/plans/  # design notes
```

Use `source/` for new development; treat `legacy/` as read-mostly. `tools/repo_layout.py` is the single source of truth for package paths (used by `tests/conftest.py`).

## Installation

Requirements: Python `>= 3.12` and `uv`. From the repository root:

```bash
uv sync
```

This installs the root workspace and the local editable `source/highway-env` package.

## Tests

`pytest` is not a project dependency, so run it through `uv`:

```bash
uv run --with pytest python -m pytest tests -q
```

## Main Entry Points

Run commands from the repository root.

PPO (traditional):

```bash
uv run python source/algorithm/PPO-based/PPO-traditional/PPOTraditional/scripts/train.py --updates 2
```

PPO + evolutionary algorithm:

```bash
uv run python source/algorithm/PPO-based/PPO-evolutionary-algorithm/PPOEvolutionary/scripts/train.py \
  --generations 2 \
  --population-size 4 \
  --workers 2
```

Latent-space MPC (world model + planning in latent space):

```bash
uv run python source/algorithm/MPC-based/Latent-MPC/LatentMPC/scripts/train.py --env-steps 100000
```

Meta-adversarial AlphaZero training:

```bash
uv run python source/algorithm/AlphaZero-based/AlphaZero-meta-adversarial-autonomous-driving/AlphaZeroMetaAdversarial/scripts/train.py \
  --iterations 3 \
  --episodes-per-iteration 2
```

Adversarial render/debug flow on `highway-v0` with two controlled vehicles:

```bash
uv run python source/algorithm/AlphaZero-based/AlphaZero-adversarial-autonomous-driving/AlphaZeroAdversarial/scripts/render_steps.py \
  --env-id highway-v0 \
  --scenario-name highway_adversarial \
  --controlled-vehicles 2 \
  --steps 8
```

Legacy single-agent self-play:

```bash
uv run python legacy/AlphaZero-based-autonomous-driving/AlphaZero/scripts/self_play_parallel.py \
  --workers 2 \
  --episodes-per-worker 2 \
  --finish-laps 1 \
  --duration 80
```

Single-agent render smoke test on `highway-v0`:

```bash
uv run python source/highway-env/scripts/render_highway_v0.py \
  --steps 20 \
  --render-mode rgb_array
```

Two-agent `DiscreteMetaAction` render on `highway-v0` with both controlled vehicles visible:

```bash
uv run python source/highway-env/scripts/render_highway_v0_discrete_meta.py \
  --steps 20 \
  --render-mode human \
  --camera-mode midpoint
```

The bash wrappers under `scripts/` are Kaggle self-play launchers plus local PPO train/infer/resume helpers. Outside Kaggle, prefer the `uv run python ...` commands directly. If you are on Windows, use the Python entrypoints instead of `.sh` wrappers.

## Notes

- The legacy racetrack workflow still uses lap-based finish semantics in the local `highway-env` fork.
- Adversarial and meta-adversarial packages share common logic via `source/algorithm/AlphaZero-based/autonomous_driving_shared/`.
- Tests and local path bootstrapping are aligned with the layout through `tests/conftest.py` and `tools/repo_layout.py`.
- `DetailedOccupancyGrid` encodes velocities relative to the observer, so the observer's own speed cells are 0 unless `ego_absolute_speed: true` is set (enabled in both PPO configs).
