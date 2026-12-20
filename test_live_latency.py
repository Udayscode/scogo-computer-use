import argparse
import asyncio
import ctypes
import os
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import dxcam
import numpy as np
from google import genai
from google.genai import types

# Match pixel coordinates to physical screen under Windows DPI scaling
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

DEFAULT_MODELS = [
    "gemini-3.1-flash-live-preview",
    "gemini-3.8-live",
    "gemini-4-live",
    "gemini-2.5-flash-native-audio-latest",
    "gemini-robotics-er-2-streaming-preview",
]

TASKS = [
    "click the Windows start button",
    "click the search bar",
    "click the middle of the taskbar",
]

TEXT_SYSTEM_PROMPT = """You are a real-time Windows computer-use agent.
Screen coordinates are normalized 0-1000 (0,0 top-left, 1000,1000 bottom-right).
Output ONLY one line: CLICK x y
No markdown, no explanation."""

TOOL_SYSTEM_PROMPT = """You are a real-time Windows computer-use agent.
Screen coordinates are normalized 0-1000 (0,0 top-left, 1000,1000 bottom-right).
Immediately call click(x, y) for the requested target. Do not speak or explain."""

CLICK_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="click",
            description="Click at normalized 0-1000 screen coordinates.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x": types.Schema(type=types.Type.INTEGER, description="Normalized X (0-1000)"),
                    "y": types.Schema(type=types.Type.INTEGER, description="Normalized Y (0-1000)"),
                },
                required=["x", "y"],
            ),
        )
    ]
)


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


def capture_frame_jpeg(width: int = 768, quality: int = 50, synthetic: bool = False) -> tuple[bytes, float, float]:
    t0 = time.perf_counter()
    if synthetic:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:] = (32, 32, 32)
        cv2.rectangle(frame, (0, 1030), (1920, 1080), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, 1035), (50, 1075), (220, 120, 30), -1)
        cv2.rectangle(frame, (60, 1035), (280, 1075), (200, 200, 200), -1)
    else:
        camera = dxcam.create(output_color="BGR")
        frame = None
        deadline = time.perf_counter() + 3.0
        while frame is None and time.perf_counter() < deadline:
            frame = camera.grab()
        if frame is None:
            raise RuntimeError("dxcam.grab() returned None (no frame captured).")
    t1 = time.perf_counter()
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, int(h * (width / w))))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed.")
    t2 = time.perf_counter()
    return buf.tobytes(), (t1 - t0) * 1000, (t2 - t1) * 1000


def build_mode_configs(selected: list[str] | None = None) -> list[tuple[str, types.LiveConnectConfig, bool]]:
    """Returns list of (mode_name, config, expects_tool_call)."""
    all_modes = [
        (
            "text",
            types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TEXT_SYSTEM_PROMPT)]),
                temperature=0.0,
                max_output_tokens=24,
            ),
            False,
        ),
        (
            "text_think0",
            types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TEXT_SYSTEM_PROMPT)]),
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                temperature=0.0,
                max_output_tokens=24,
            ),
            False,
        ),
        (
            "text_tool",
            types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                temperature=0.0,
            ),
            True,
        ),
        (
            "audio_tool",
            types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                temperature=0.0,
            ),
            True,
        ),
        (
            "audio_tool_think0",
            types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                temperature=0.0,
            ),
            True,
        ),
        (
            "audio_tool_think_min",
            types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
                temperature=0.0,
            ),
            True,
        ),
        (
            "audio_tool_think_low",
            types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
                temperature=0.0,
            ),
            True,
        ),
        (
            "text_tool_think_min",
            types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=types.Content(parts=[types.Part.from_text(text=TOOL_SYSTEM_PROMPT)]),
                tools=[CLICK_TOOL],
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
                temperature=0.0,
            ),
            True,
        ),
    ]
    if not selected:
        return all_modes
    wanted = {m.strip() for m in selected}
    return [item for item in all_modes if item[0] in wanted]


async def run_turn(
    session,
    task: str,
    use_realtime_text: bool,
    timeout_s: float = 12.0,
    silent_tool: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if use_realtime_text:
        await session.send_realtime_input(text=task)
    else:
        await session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part.from_text(text=task)]),
            turn_complete=True,
        )

    ttft_ms: float | None = None
    ttfa_ms: float | None = None
    full_text = ""
    tool_calls: list[str] = []
    audio_bytes = 0
    tool_sent = False

    async def _consume():
        nonlocal ttft_ms, ttfa_ms, full_text, audio_bytes, tool_sent
        async for resp in session.receive():
            now_ms = (time.perf_counter() - t0) * 1000

            if resp.tool_call and resp.tool_call.function_calls:
                batch_responses: list[types.FunctionResponse] = []
                for fc in resp.tool_call.function_calls:
                    if ttft_ms is None:
                        ttft_ms = now_ms
                    if ttfa_ms is None:
                        ttfa_ms = now_ms
                    args = dict(fc.args or {})
                    tool_calls.append(f"{fc.name}({args.get('x')},{args.get('y')})")
                    fr_kwargs: dict[str, Any] = {
                        "id": fc.id,
                        "name": fc.name,
                        "response": {"status": "ok"},
                    }
                    if silent_tool:
                        fr_kwargs["scheduling"] = types.FunctionResponseScheduling.SILENT
                    batch_responses.append(types.FunctionResponse(**fr_kwargs))
                if batch_responses:
                    await session.send_tool_response(function_responses=batch_responses)
                    tool_sent = True
                    # Drain until turn_complete so the next turn doesn't consume this turn's tail
                continue

            sc = resp.server_content
            if not sc:
                continue
            if sc.model_turn and sc.model_turn.parts:
                for part in sc.model_turn.parts:
                    if part.text:
                        if ttft_ms is None:
                            ttft_ms = now_ms
                        full_text += part.text
                        if ttfa_ms is None and ("CLICK" in full_text.upper() or "\n" in full_text):
                            tokens = full_text.strip().split()
                            if len(tokens) >= 3:
                                ttfa_ms = now_ms
                    elif part.inline_data and part.inline_data.data:
                        if ttft_ms is None:
                            ttft_ms = now_ms
                        audio_bytes += len(part.inline_data.data)
            if sc.output_transcription and sc.output_transcription.text:
                if ttft_ms is None:
                    ttft_ms = now_ms
                full_text += sc.output_transcription.text
            if sc.turn_complete:
                break

    timed_out = False
    try:
        await asyncio.wait_for(_consume(), timeout=timeout_s)
    except asyncio.TimeoutError:
        timed_out = True

    total_ms = (time.perf_counter() - t0) * 1000
    if ttfa_ms is None:
        ttfa_ms = ttft_ms

    out_summary = "; ".join(tool_calls) if tool_calls else full_text.replace("\n", " ").strip()
    if not out_summary and audio_bytes:
        out_summary = f"<audio {audio_bytes}B>"
    if tool_sent and audio_bytes:
        out_summary += f" (+{audio_bytes}B audio)"
    if timed_out:
        out_summary = f"[TIMEOUT] {out_summary}".strip()

    return {
        "task": task,
        "ttft_ms": ttft_ms,
        "ttfa_ms": ttfa_ms,
        "total_ms": total_ms,
        "out": out_summary,
        "timed_out": timed_out,
        "audio_bytes": audio_bytes,
    }


async def benchmark_model_mode(
    client: genai.Client,
    model: str,
    mode_name: str,
    config: types.LiveConnectConfig,
    jpeg_bytes: bytes,
    use_realtime_text: bool,
    settle_s: float,
    turn_timeout_s: float,
    silent_tool: bool = True,
) -> dict[str, Any]:
    t_conn = time.perf_counter()
    try:
        async with asyncio.timeout(12.0):
            ctx = client.aio.live.connect(model=model, config=config)
            session = await ctx.__aenter__()
    except Exception as e:
        return {"model": model, "mode": mode_name, "error": f"connect: {type(e).__name__}: {e}"}

    connect_ms = (time.perf_counter() - t_conn) * 1000
    try:
        # Prefill screenshot before the first command; use video= (media= is deprecated on 3.1)
        t_push = time.perf_counter()
        await session.send_realtime_input(
            video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
        )
        push_ms = (time.perf_counter() - t_push) * 1000
        await asyncio.sleep(settle_s)

        turns = []
        for task in TASKS:
            res = await run_turn(
                session,
                task,
                use_realtime_text=use_realtime_text,
                timeout_s=turn_timeout_s,
                silent_tool=silent_tool,
            )
            turns.append(res)
            print(
                f"  [{model} | {mode_name}] {task:<31} | "
                f"TTFT: {(res['ttft_ms'] or 0):6.1f} ms | "
                f"TTFA: {(res['ttfa_ms'] or 0):6.1f} ms | "
                f"Total: {res['total_ms']:6.1f} ms | {res['out']}"
            )
            if res["timed_out"]:
                break

        ttfts = [t["ttft_ms"] for t in turns if t["ttft_ms"] is not None]
        ttfas = [t["ttfa_ms"] for t in turns if t["ttfa_ms"] is not None]
        totals = [t["total_ms"] for t in turns if not t["timed_out"]]
        return {
            "model": model,
            "mode": mode_name,
            "connect_ms": connect_ms,
            "push_ms": push_ms,
            "med_ttft": statistics.median(ttfts) if ttfts else None,
            "med_ttfa": statistics.median(ttfas) if ttfas else None,
            "med_total": statistics.median(totals) if totals else None,
            "turns": turns,
            "error": None,
        }
    except Exception as e:
        return {"model": model, "mode": mode_name, "error": f"runtime: {type(e).__name__}: {e}"}
    finally:
        try:
            await ctx.__aexit__(None, None, None)
        except Exception:
            pass


async def main():
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Benchmark Gemini Live WebSocket hot-cache latency.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Live model IDs to test")
    parser.add_argument("--modes", nargs="+", default=None, help="Subset of modes: text text_think0 text_tool audio_tool audio_tool_think0")
    parser.add_argument("--width", type=int, default=768, help="JPEG resize width")
    parser.add_argument("--quality", type=int, default=50, help="JPEG quality")
    parser.add_argument("--settle", type=float, default=0.5, help="Seconds to wait after pushing frame before command")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-turn timeout in seconds")
    parser.add_argument("--realtime-text", action="store_true", help="Send text via send_realtime_input(text=...) instead of send_client_content")
    parser.add_argument("--no-silent-tool", action="store_true", help="Do not set SILENT scheduling on FunctionResponse")
    parser.add_argument("--save-frame", type=str, default=None, help="Save captured JPEG to this path for accuracy inspection")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic 1080p frame instead of dxcam")
    args = parser.parse_args()

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment or .env")

    jpeg_bytes, cap_ms, enc_ms = capture_frame_jpeg(args.width, args.quality, synthetic=args.synthetic)
    if args.save_frame:
        Path(args.save_frame).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_frame).write_bytes(jpeg_bytes)
    print(f"Frame ready: {args.width}px q={args.quality} | {len(jpeg_bytes)/1024:.1f} KB | capture={cap_ms:.1f}ms encode={enc_ms:.1f}ms")
    print(f"Send path: {'send_realtime_input(text=...)' if args.realtime_text else 'send_client_content(...)'} | silent_tool={not args.no_silent_tool}\n")

    client = genai.Client(http_options={"api_version": "v1alpha"})
    mode_configs = build_mode_configs(args.modes)

    results = []
    for model in args.models:
        print(f"=== {model} ===")
        for mode_name, cfg, _ in mode_configs:
            res = await benchmark_model_mode(
                client=client,
                model=model,
                mode_name=mode_name,
                config=cfg,
                jpeg_bytes=jpeg_bytes,
                use_realtime_text=args.realtime_text,
                settle_s=args.settle,
                turn_timeout_s=args.timeout,
                silent_tool=not args.no_silent_tool,
            )
            if res["error"]:
                print(f"  [{model} | {mode_name}] FAILED -> {res['error']}")
            results.append(res)
        print()

    ok_results = [r for r in results if not r["error"] and r.get("med_ttfa") is not None]
    ok_results.sort(key=lambda r: r["med_ttfa"])

    print("\n| Model | Mode | Connect | Push | Median TTFT | Median TTFA | Median Total |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in ok_results:
        tot = f"{r['med_total']:.1f} ms" if r["med_total"] is not None else "n/a"
        print(
            f"| `{r['model']}` | `{r['mode']}` | {r['connect_ms']:.0f} ms | {r['push_ms']:.1f} ms | "
            f"{r['med_ttft']:.1f} ms | **{r['med_ttfa']:.1f} ms** | {tot} |"
        )


if __name__ == "__main__":
    asyncio.run(main())
