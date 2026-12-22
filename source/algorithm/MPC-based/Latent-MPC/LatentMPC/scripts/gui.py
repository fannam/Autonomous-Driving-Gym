from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="See the real and the imagined road in a browser.")
    parser.add_argument("--checkpoint-path", type=str, default="models/latent_mpc_highway.pt")
    parser.add_argument("--port", type=int, default=4000)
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
    # Drawing is off screen, so no display is needed. highway-env draws nothing at all
    # when this is "dummy", which would leave the road view black.
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        del os.environ["SDL_VIDEODRIVER"]
    # Otherwise SDL swallows the signal that `kill` sends and the server lives on.
    os.environ["SDL_NO_SIGNAL_HANDLERS"] = "1"
    from LatentMPC.gui.server import build_server
    from LatentMPC.gui.session import WorldSession
    from LatentMPC.training.trainer import LatentMPCAgent, resolve_device

    agent = LatentMPCAgent.load(args.checkpoint_path, resolve_device(args.device))
    if args.second_checkpoint:
        agent.add_advisor(LatentMPCAgent.load(args.second_checkpoint, agent.device))
    server = build_server(WorldSession(agent), args.port)
    print(f"Open http://localhost:{server.server_port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
