import argparse
import asyncio
import ctypes
import os
from pathlib import Path

from core.executor import execute_loop
from core.inferencer import infer_loop
from core.listener import listen_loop
from core.observer import observe_loop
from core.state import AgentState

# Match OS pixel coordinates to physical screen coordinates under display scaling
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def load_dotenv_if_present():
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


async def main():
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Real-time <1s Windows computer-use agent (Gemini Live WebSocket).")
    parser.add_argument(
        "--mode",
        choices=["pcm", "deepgram", "text"],
        default="pcm",
        help="Input pipeline: direct 16kHz PCM -> Live API (fastest), Deepgram STT -> Live text, or terminal text.",
    )
    parser.add_argument("--fps", type=float, default=2.0, help="Max background frame push rate to Live API.")
    parser.add_argument("--vad-rms", type=float, default=350.0, help="RMS energy threshold for VAD speech gating.")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without sending OS mouse/keyboard input.")
    args = parser.parse_args()

    state = AgentState(input_mode=args.mode, stream_fps=args.fps)
    try:
        await asyncio.gather(
            observe_loop(state),
            listen_loop(state, vad_rms_threshold=args.vad_rms),
            infer_loop(state),
            execute_loop(state, dry_run=args.dry_run),
        )
    except KeyboardInterrupt:
        state.running = False


if __name__ == "__main__":
    asyncio.run(main())
