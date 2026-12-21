"""The shared lane scan and vectorised collision filter must not change the simulation."""

from __future__ import annotations

import numpy as np
from highway_env.road.road import Landmark, Road
from LatentMPC.environment.factory import make_env


def _slow_neighbours(road, vehicle, lane_index=None):
    lane_index = lane_index or vehicle.lane_index
    lane = road.network.get_lane(lane_index)
    s = lane.local_coordinates(vehicle.position)[0]
    s_front = s_rear = v_front = v_rear = None
    for v in road.vehicles + road.objects:
        if v is vehicle or isinstance(v, Landmark):
            continue
        s_v, lat_v = lane.local_coordinates(v.position)
        if not lane.on_lane(v.position, s_v, lat_v, margin=1):
            continue
        if s <= s_v and (s_front is None or s_v <= s_front):
            s_front, v_front = s_v, v
        if s_v < s and (s_rear is None or s_v > s_rear):
            s_rear, v_rear = s_v, v
    return v_front, v_rear


def _slow_step(road, dt):
    for vehicle in road.vehicles:
        vehicle.step(dt)
    for i, vehicle in enumerate(road.vehicles):
        for other in road.vehicles[i + 1 :] + road.objects:
            vehicle.handle_collisions(other, dt)


def _rollout(seed: int) -> tuple[list[np.ndarray], bool]:
    env = make_env()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    states, crashed = [], False
    for _ in range(15):
        obs, reward, terminated, truncated, info = env.step(int(rng.choice([0, 2, 3, 3])))
        cars = [[*v.position, v.speed, v.heading, v.crashed] for v in env.unwrapped.road.vehicles]
        states.append(np.concatenate((obs.ravel(), np.ravel(cars), [reward])))
        if terminated or truncated:
            crashed = bool(info["collision"])
            break
    env.close()
    return states, crashed


def test_simulation_is_identical_to_the_plain_loops(monkeypatch) -> None:
    fast = [_rollout(seed) for seed in range(3)]
    with monkeypatch.context() as patch:
        patch.setattr(Road, "neighbour_vehicles", _slow_neighbours)
        patch.setattr(Road, "step", _slow_step)
        slow = [_rollout(seed) for seed in range(3)]
    assert any(crashed for _, crashed in slow)  # collisions must be covered
    for (a, _), (b, _) in zip(fast, slow):
        assert len(a) == len(b)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
