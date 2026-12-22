from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from LatentMPC.core.settings import load_config
from LatentMPC.environment.factory import make_env, quantize
from LatentMPC.gui.server import build_server
from LatentMPC.gui.session import WorldSession
from LatentMPC.training.trainer import LatentMPCAgent
from PIL import Image

ACTIONS = [3, 3, 0, 3, 1, 2, 3, 1]


@pytest.fixture(scope="module")
def session() -> WorldSession:
    config = load_config()
    config.model.hidden_dim = 32
    config.model.obs_shape = (6, 100, 24)
    config.model.encoder_channels = (8, 8, 8)
    config.planner.eval_mirror_check = True
    return WorldSession(LatentMPCAgent(config))


def _grid(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8).reshape(6, 100, 24)


def test_copied_worlds_match_an_ordinary_episode(session) -> None:
    """Same frames and rewards as plain stepping, including overtake rewards."""
    env = make_env(heading=True)
    obs, _ = env.reset(seed=3)
    session.reset(3)
    assert np.array_equal(session.path[0].frame, quantize(obs))
    overtakes = 0
    for t, action in enumerate(ACTIONS):
        obs, reward, terminated, truncated, info = env.step(action)
        overtakes += info["overtake_count"]
        session.step(t, action)
        assert np.array_equal(session.path[-1].frame, quantize(obs))
        assert session.path[-1].reward == pytest.approx(reward)
        if terminated or truncated:
            break
    env.close()
    assert overtakes > 0  # otherwise this would not test overtake tracking


def test_what_if_uses_the_real_simulator_and_leaves_the_episode_alone(session) -> None:
    session.reset(3)
    session.step(0, 1)
    before = list(session.path)
    result = session.imagine(0, length=2, actions=[3, 0])
    assert session.path == before
    assert [s["action"] for s in result["steps"]] == [3, 0]
    session.step(0, 3)  # branch: replaces what was recorded after step 0
    session.step(1, 0)
    assert len(session.path) == 3
    for step, node in zip(result["steps"], session.path[1:]):
        assert np.array_equal(_grid(step["real"]["grid"]), node.frame)
        assert step["real"]["reward"] == node.reward
        assert _grid(step["imagined"]["grid"]).shape == node.frame.shape


def test_scene_shows_the_road(session, monkeypatch) -> None:
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    session.reset(3)
    image = Image.open(io.BytesIO(base64.b64decode(session.scene(0)["image"])))
    assert image.size == (1000, 240)
    assert len(image.getcolors()) > 3  # a disabled viewer returns plain black


def test_real_side_stops_when_the_episode_ends(session) -> None:
    session.reset(3)
    node = session.path[0].advance(1)
    node.outcome = "crash"
    result = session.imagine(0, length=3, actions=[1, 1, 1])
    assert result["steps"][0]["real"]["outcome"] == "crash"
    assert result["steps"][1]["real"] is None and result["steps"][2]["real"] is None
    session.step(0, 1)
    assert session.imagine(1, length=3)["steps"] == []
    assert session.scene(1)["outcome"] == "crash"


def test_server_answers_and_rejects_bad_requests(session) -> None:
    server = build_server(session, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(route: str, body: object, content_type: str = "application/json"):
        request = urllib.request.Request(
            base + route, json.dumps(body).encode(), {"Content-Type": content_type}
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    try:
        assert b"<title>" in urllib.request.urlopen(base).read()
        status, scene = post("/api/reset", {"seed": 5})
        assert status == 200 and scene["t"] == 0 and len(scene["scores"]) == 5
        status, scene = post("/api/step", {"t": 0, "depth": 2})
        assert status == 200 and scene["t"] == scene["last"] == 1
        assert len(post("/api/imagine", {"t": 1, "length": 2})[1]["steps"]) == 2
        for route, body, expected in (
            ("/api/scene", {"t": 99}, 400),
            ("/api/step", {"t": 1, "action": 7}, 400),
            ("/api/imagine", {"t": 0, "actions": [1] * 6}, 400),
            ("/api/reset", {"seed": "x"}, 400),
            ("/api/reset", [1], 400),
            ("/api/nope", {}, 404),
        ):
            assert post(route, body)[0] == expected, (route, body)
        assert post("/api/reset", {"seed": 1}, "text/plain")[0] == 415
    finally:
        server.shutdown()
        server.server_close()
