from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from LatentMPC.core.settings import LatentMPCConfig, ModelConfig, load_config
from LatentMPC.environment.factory import make_env
from LatentMPC.network import TwoHot
from LatentMPC.planning import TreePlanner, View
from LatentMPC.training.replay_buffer import (
    MIRRORED_ACTION,
    ReplayBuffer,
    mirror_frames,
    random_shift,
)
from LatentMPC.training.extra_dynamics import train_member, with_extra_dynamics
from LatentMPC.training.trainer import LatentMPCAgent, lambda_returns, train

SHAPE = (4, 16, 8)


def _small_config() -> LatentMPCConfig:
    config = load_config()
    config.model = ModelConfig(
        obs_shape=SHAPE, encoder_channels=(16, 16), latent_dim=64, simnorm_groups=8, hidden_dim=64
    )
    config.loss.horizon = 3
    config.planner.horizon = 2
    return config


def _episode(length: int, tag: int, rng: np.random.Generator | None = None):
    """Every pixel of frame ``t`` equals ``tag + t``, so frames identify themselves."""
    if rng is None:
        frames = [np.full(SHAPE, tag + t, dtype=np.uint8) for t in range(length + 1)]
    else:
        frames = list(rng.integers(0, 256, (length + 1, *SHAPE), dtype=np.uint8))
    return frames, [t % 5 for t in range(length)], [float(tag + t) for t in range(length)]


def _filled_replay(seed: int = 0) -> ReplayBuffer:
    rng = np.random.default_rng(seed)
    replay = ReplayBuffer(200, SHAPE)
    for index in range(8):
        replay.add_episode(*_episode(6, 0, rng), terminated=index % 2 == 0)
    return replay


def test_sequences_never_cross_episodes_and_keep_termination_separate() -> None:
    replay = ReplayBuffer(100, SHAPE)
    replay.add_episode(*_episode(4, 0), terminated=True)
    replay.add_episode(*_episode(6, 100), terminated=False)
    batch = replay.sample(400, 5)
    values = batch.frames[:, :, 0, 0, 0].int()
    first_episode = values[:, 1] < 100
    assert first_episode.any() and (~first_episode).any()
    assert ((values < 100) == first_episode[:, None]).all()
    for row in range(400):
        start = int(values[row, 1])
        offset, length = (start, 4) if first_episode[row] else (start - 100, 6)
        steps = min(5, length - offset)
        assert batch.mask[row].tolist() == [1.0] * steps + [0.0] * (5 - steps)
        assert batch.rewards[row, :steps].tolist() == [start + k for k in range(steps)]
        assert values[row, 0] == max(start - 1, 0 if first_episode[row] else 100)
        # Only the crash ending is terminal; the time-limit ending must bootstrap.
        expected = float(first_episode[row] and steps == length - offset)
        assert batch.terminated[row].sum() == expected


def test_replay_overwrites_oldest_episodes_whole() -> None:
    replay = ReplayBuffer(20, SHAPE)
    for tag in range(0, 200, 10):
        replay.add_episode(*_episode(5, tag), terminated=False)
        assert sum(last - first for first, last in replay.episodes) == len(replay) <= 20
    batch = replay.sample(200, 3, stack=1)
    values = batch.frames[:, :, 0, 0, 0].int()
    assert (values // 10 == values[:, :1] // 10).all()
    assert values.min() >= 170


def test_crash_oversampling_weights_are_unbiased() -> None:
    replay = ReplayBuffer(2000, SHAPE)
    for index in range(40):
        replay.add_episode(*_episode(30, 0), terminated=index < 4)
    plain = replay.sample(20000, 3)
    boosted = replay.sample(20000, 3, crash_fraction=0.5)
    rate = float(plain.terminated.amax(1).mean())
    assert float(boosted.terminated.amax(1).mean()) > 10 * rate
    weighted = (boosted.weights * boosted.terminated.amax(1)).sum() / boosted.weights.sum()
    assert float(weighted) == pytest.approx(rate, abs=0.005)


def test_flip_mirrors_frames_and_swaps_lane_changes() -> None:
    replay = ReplayBuffer(10, SHAPE)
    frame = np.zeros(SHAPE, dtype=np.uint8)
    frame[..., 0] = 9
    replay.add_episode([frame, frame], [0], [1.0], terminated=False)
    batch = replay.sample(200, 1, flip=True)
    mirrored = batch.frames[:, 0, 0, 0, -1] == 9
    assert mirrored.any() and (~mirrored).any()
    assert (batch.actions[mirrored, 0] == 2).all()
    assert (batch.actions[~mirrored, 0] == 0).all()


def test_random_shift_moves_a_whole_sequence_together() -> None:
    frames = torch.zeros(64, 3, 4, 16, 8, dtype=torch.uint8)
    frames[..., 8, 4] = 1
    shifted = random_shift(frames, (3, 1))
    assert (shifted == shifted[:, :1, :1]).all()
    assert (shifted.sum((3, 4)) == 1).all()
    rows = shifted[:, 0, 0].amax(2).int().argmax(1)
    assert rows.min() == 5 and rows.max() == 11
    assert torch.equal(random_shift(frames, (0, 0)), frames)


def test_two_hot_round_trip() -> None:
    bins = TwoHot(-10.0, 30.0, 41)
    values = torch.tensor([-10.0, -3.3, 0.0, 12.25, 30.0])
    assert torch.allclose((bins.encode(values) * bins.bins).sum(-1), values, atol=1e-4)


class ToyModel:
    """Deterministic model whose latent is the action history, with random rewards."""

    n_actions = 3

    class _Identity:
        @staticmethod
        def decode(x):
            return x

    reward_bins = _Identity()

    def __init__(self, horizon: int, deadly: int | None = None) -> None:
        generator = torch.Generator().manual_seed(3)
        self.rewards = torch.rand(self.n_actions**horizon * 4, generator=generator)
        self.values = torch.rand(self.n_actions**horizon * 4, generator=generator) * 5
        self.deadly = deadly

    def step(self, z, action):
        code = z[:, 0].long() * self.n_actions + action + 1
        logit = torch.full(code.shape, -50.0)
        if self.deadly is not None:
            logit[action == self.deadly] = 50.0
        # A second, unworried ensemble member must be overruled.
        members = torch.stack((logit, torch.full_like(logit, -50.0)), dim=-1)
        return code[:, None].float(), self.rewards[code], members

    def value(self, z):
        return self.values[z[:, 0].long()]


@pytest.mark.parametrize("deadly", [None, 1])
def test_planner_matches_brute_force(deadly) -> None:
    horizon, gamma = 4, 0.9
    model = ToyModel(horizon, deadly)
    best_score, best_sequence = -np.inf, None
    for sequence in itertools.product(range(3), repeat=horizon):
        z, score, alive = torch.zeros(1, 1), 0.0, 1.0
        for k, action in enumerate(sequence):
            z, reward, _ = model.step(z, torch.tensor([action]))
            score += gamma**k * alive * float(reward)
            alive *= float(action != deadly)
        score += gamma**horizon * alive * float(model.value(z))
        if score > best_score:
            best_score, best_sequence = score, sequence
    plan = TreePlanner(horizon=horizon, gamma=gamma, envs_per_chunk=2).plan(
        model, torch.zeros(3, 1)
    )
    assert plan.sequence.tolist() == [list(best_sequence)] * 3
    assert plan.action.tolist() == [best_sequence[0]] * 3
    assert float(plan.first_action_scores.max()) == pytest.approx(best_score, abs=1e-4)


def test_second_view_can_veto_an_action_under_its_own_numbering() -> None:
    model, z = ToyModel(2), torch.zeros(3, 1)
    planner = TreePlanner(horizon=2, gamma=0.9, envs_per_chunk=2)
    alone = planner.plan(model, z)
    # Same rewards and values, but this view fears action 0, which it knows as action 2.
    worried = ToyModel(2, deadly=2)
    plan = planner.plan_views([View(model, z), View(worried, z, (2, 1, 0))])
    vetoed = plan.first_action_scores[:, 0]
    immediate = 0.5 * (model.rewards[1] + worried.rewards[3])
    assert torch.allclose(vetoed, immediate.expand(3), atol=1e-4)  # nothing after the crash
    # Two identical views change nothing.
    twice = planner.plan_views([View(model, z), View(model, z)])
    assert torch.allclose(twice.first_action_scores, alone.first_action_scores)
    assert twice.sequence.tolist() == alone.sequence.tolist()


def test_mirror_check_makes_driving_symmetric() -> None:
    config = load_config()
    config.model.obs_shape = (6, 100, 24)
    config.model.hidden_dim = 32
    agent = LatentMPCAgent(config)
    for parameter in agent.model.parameters():
        parameter.data += 0.05 * torch.randn_like(parameter)
    frames = torch.randint(0, 256, (4, 2, 6, 100, 24), dtype=torch.uint8)
    planner = agent.make_planner(2, mirror_check=True)

    def scores(road):
        return planner.plan_views(agent.views(road, mirror_check=True)).first_action_scores

    flipped = scores(mirror_frames(frames))[:, torch.as_tensor(MIRRORED_ACTION)]
    assert torch.allclose(scores(frames), flipped, atol=1e-3)
    assert agent.act(frames.numpy(), planner=planner).shape == (4,)


def test_advisors_are_asked_and_must_see_the_same_grid() -> None:
    config = load_config()
    config.model.obs_shape = (6, 100, 24)
    config.model.hidden_dim = 32
    agent, advisor = LatentMPCAgent(config), LatentMPCAgent(config)
    agent.add_advisor(advisor)
    views = agent.views(torch.zeros(1, 2, 6, 100, 24, dtype=torch.uint8), mirror_check=True)
    assert [view.model for view in views] == [agent.model] * 2 + [advisor.model] * 2
    with pytest.raises(ValueError):
        agent.add_advisor(LatentMPCAgent(_small_config()))


def test_world_model_overfits_one_batch() -> None:
    torch.manual_seed(0)
    config = _small_config()
    config.training.learning_rate = 1e-3
    agent = LatentMPCAgent(config)
    batch = _filled_replay().sample(16, 3)
    first = agent.update(batch)
    for _ in range(250):
        last = agent.update(batch)
    assert last["reward"] < 0.2 * first["reward"]
    assert last["termination"] < 0.1 * first["termination"]


@pytest.mark.parametrize("grad_weight", [0.0, 0.5])
def test_debug_decoder_does_not_touch_world_model(grad_weight) -> None:
    torch.manual_seed(0)
    agent = LatentMPCAgent(_small_config())
    batch = _filled_replay().sample(8, 3)

    def encoder_gradient(with_decoder: bool) -> torch.Tensor:
        agent.model.zero_grad()
        loss, z0, _ = agent.world_model_loss(batch)
        if with_decoder:
            loss = loss + agent.decoder.loss(z0, batch.frames[:, 1], grad_weight)
        loss.backward()
        return torch.cat([p.grad.flatten() for p in agent.model.conv.parameters()])

    unchanged = torch.equal(encoder_gradient(False), encoder_gradient(True))
    assert unchanged == (grad_weight == 0.0)


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="horizn"):
        LatentMPCConfig.from_dict({"planner": {"horizn": 3}})


def test_training_loop_saves_a_loadable_agent(tmp_path) -> None:
    config = load_config()
    config.model.hidden_dim = 32
    config.model.encoder_channels = (8, 8, 8)
    config.planner.horizon = 1
    config.training.n_envs = 1
    config.training.total_env_steps = 50
    config.training.warmup_steps = 42  # longer than any episode, so replay is not empty
    config.training.batch_size = 8
    config.training.log_every_steps = 25
    config.training.model_path = str(tmp_path / "agent.pt")
    config.training.metrics_path = str(tmp_path / "metrics.jsonl")
    agent = train(config, device="cpu", verbose=False)
    assert agent.updates > 0
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 2
    loaded = LatentMPCAgent.load(tmp_path / "agent.pt")
    frames = np.random.default_rng(0).integers(0, 256, (3, 2, 6, 100, 24), dtype=np.uint8)
    assert loaded.act(frames).tolist() == agent.act(frames).tolist()


def _spatial_config() -> LatentMPCConfig:
    config = _small_config()
    config.model.latent_type = "spatial"
    config.model.encoder_channels = (16, 16, 16)
    config.model.spatial_channels = 16
    config.model.spatial_hidden = 16
    return config


def test_spatial_latent_groups_stay_inside_one_cell() -> None:
    agent = LatentMPCAgent(_spatial_config())
    frames = torch.randint(0, 256, (3, 2, *SHAPE), dtype=torch.uint8)
    z = agent.model.encode(frames)
    imagined, _, _ = agent.model.step(z, torch.tensor([0, 1, 2]))
    for latent in (z, imagined):
        cells = latent.view(3, 2, 8, 4, 4)  # batch, groups, group size, map
        assert torch.allclose(cells.sum(2), torch.ones(3, 2, 4, 4), atol=1e-5)
    assert agent.decoder(z).shape == (3, *SHAPE)


@pytest.mark.parametrize("make_config", [_small_config, _spatial_config])
def test_imagined_grid_loss_trains_dynamics_but_never_the_decoder(make_config) -> None:
    config = make_config()
    config.loss.imagined_grid_coef = 1.0
    agent = LatentMPCAgent(config)
    # Untrained output layers are zero and would block every gradient.
    for module in (agent.model.dynamics, agent.decoder):
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
    frames = torch.randint(0, 256, (4, 2, *SHAPE), dtype=torch.uint8)
    z, _, _ = agent.model.step(agent.model.encode(frames), torch.arange(4))
    agent.decoder.imagined_loss(z, frames[:, -1]).sum().backward()
    assert all(p.grad is None for p in agent.decoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in agent.model.dynamics.parameters())
    metrics = agent.update(_filled_replay().sample(16, 3, crash_fraction=0.25))
    assert torch.isfinite(metrics["imagined_grid"])


def test_lambda_returns() -> None:
    batch = _filled_replay().sample(64, 3)
    value = torch.rand(64, 3)
    alive = 1.0 - batch.terminated
    one_step = batch.rewards + 0.9 * alive * value
    assert torch.allclose(lambda_returns(batch, value, gamma=0.9, td_lambda=0.0), one_step)
    full = lambda_returns(batch, value, gamma=0.9, td_lambda=1.0)
    for row in range(64):
        steps = int(batch.mask[row].sum())
        expected = float(value[row, steps - 1])
        for k in reversed(range(steps)):
            expected = float(batch.rewards[row, k] + 0.9 * alive[row, k] * expected)
        assert float(full[row, 0]) == pytest.approx(expected, rel=1e-5)


def test_heading_layers_show_turned_cars_and_leave_the_rest_alone() -> None:
    plain, turned = make_env(), make_env(heading=True)
    base, _ = plain.reset(seed=0)
    obs, _ = turned.reset(seed=0)
    assert base.shape == (4, 100, 24) and obs.shape == (6, 100, 24)
    assert turned.observation_space.contains(obs)
    seen = [False, False]
    for action in (2, 1, 0, 1, 2, 1, 0, 1):
        base, reward, terminated, truncated, _ = plain.step(action)
        obs, other_reward, *_ = turned.step(action)
        assert np.array_equal(base, obs[:4]) and reward == other_reward
        ego = turned.unwrapped.vehicle
        for car in turned.unwrapped.road.vehicles:
            sine = np.sin(car.heading - ego.heading)
            c, s = np.cos(ego.heading), np.sin(ego.heading)
            dx, dy = np.array([[c, s], [-s, c]]) @ (car.position - ego.position)
            if car is ego or abs(sine) < 0.02 or abs(dx) > 48 or abs(dy) > 10:
                continue
            cell = obs[4:, int(dx + 50), int(dy + 12)]
            layer = 0 if sine > 0 else 1
            assert cell[layer] == pytest.approx(min(1.0, abs(sine) / 0.25), abs=1e-3)
            assert cell[1 - layer] == 0.0
            seen[layer] = True
        if terminated or truncated:
            break
    assert all(seen)


def test_flip_swaps_the_heading_layers() -> None:
    frames = [np.zeros((6, 16, 8), dtype=np.uint8) for _ in range(5)]
    for frame in frames:
        frame[4, 3, 1] = 200  # one car, turned right
    replay = ReplayBuffer(50, (6, 16, 8))
    replay.add_episode(frames, [1] * 4, [0.0] * 4, terminated=False)
    batch = replay.sample(64, 2, flip=True)
    mirrored = batch.frames[:, 0, 4, 3, 1] == 0
    assert mirrored.any() and (~mirrored).any()
    assert (batch.frames[mirrored][:, :, 5, 3, 6] == 200).all()
    assert (batch.frames[mirrored][:, :, 4] == 0).all()


def test_extra_dynamics_learn_without_changing_the_original_model(tmp_path) -> None:
    torch.manual_seed(0)
    config = _spatial_config()
    config.model.heads_see_next = True
    config.replay.shift_augment = (0, 0)
    agent = LatentMPCAgent(config)
    grown = with_extra_dynamics(agent, 2)
    assert grown.config.model.dynamics_members == 3 and agent.config.model.dynamics_members == 1
    frames = torch.randint(0, 256, (5, 2, *SHAPE), dtype=torch.uint8)
    action = torch.arange(5)
    z = agent.model.encode(frames)
    untouched = [tensor.clone() for tensor in grown.model.step(z, action, 2)]
    history = []
    train_member(
        grown, 1, _filled_replay(), updates=200, learning_rate=2e-3, log_every=20,
        log=lambda _, metrics: history.append(metrics["consistency"]),
    )
    assert history[-1] < history[0]
    # The original predictions and the other new member are exactly as before.
    for old, new in zip(agent.model.step(z, action), grown.model.step(z, action)):
        assert torch.equal(old, new)
    for old, new in zip(untouched, grown.model.step(z, action, 2)):
        assert torch.equal(old, new)
    assert not torch.equal(grown.model.step(z, action, 1)[0], untouched[0])
    # Both roads, three members each, and the checkpoint keeps them.
    grown.save(tmp_path / "grown.pt")
    loaded = LatentMPCAgent.load(tmp_path / "grown.pt")
    views = loaded.views(frames, mirror_check=True)
    assert [view.member for view in views] == [0, 1, 2, 0, 1, 2]
    assert torch.equal(views[1].step(z, action)[0], grown.model.step(z, action, 1)[0])
    planner = loaded.make_planner(1, mirror_check=True)
    assert loaded.act(frames.numpy(), planner=planner).shape == (5,)
    with pytest.raises(ValueError):  # would leave the extra networks untrained
        train(grown.config, device="cpu")
