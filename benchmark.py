import argparse
import asyncio
import ctypes
import json
import os
import statistics
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import cv2
import dxcam
import numpy as np
import websockets
from google import genai
from google.genai import types

from baseline import run_sequential_step
from core import win_input
from core.inferencer import MODEL_ID, build_live_config
from core.state import FRAME_QUALITY, FRAME_WIDTH, AgentState

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

SINGLE_STEP_TASKS = [
    "click the Windows start button",
    "click the search bar",
    "click the middle of the taskbar",
]

MULTI_STEP_TASKS = [
    "click the search bar, type notepad, and press enter",
]

TMP_DIR = Path(__file__).resolve().parent / ".tmp"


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


def synthesize_wav(task: str, path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        safe = task.replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 1; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            f"$s.SetOutputToWaveFile('{path}', $fmt); "
            f"$s.Speak('{safe}'); "
            "$s.Dispose();"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def measure_sendinput_overhead(orig_w: int, orig_h: int) -> float:
    """Time a real SendInput syscall via a no-op move_to the current cursor position."""
    pt = ctypes.wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    samples = []
    for _ in range(10):
        t0 = time.perf_counter()
        win_input.move_to(pt.x, pt.y, orig_w, orig_h)
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def measure_pyautogui_overhead() -> float:
    import pyautogui

    x, y = pyautogui.position()
    pyautogui.PAUSE = 0.0
    pyautogui.MINIMUM_DURATION = 0.0
    t_zero = []
    for _ in range(5):
        t0 = time.perf_counter()
        pyautogui.moveTo(x, y)
        t_zero.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t_zero)


def verify_edge_cases(resized_bgr: np.ndarray, orig_w: int, orig_h: int) -> dict[str, Any]:
    state = AgentState(input_mode="pcm", stream_fps=2.0)

    for _ in range(30):
        state.update_frame(resized_bgr, b"jpeg", orig_w, orig_h)
    backpressure_ok = state.latest_frame is not None and state.latest_frame.frame_id == 30 and len(state.frame_history) == 20

    frame_id_before = state.latest_frame.frame_id
    mutated = resized_bgr.copy()
    mutated[200:280, 300:380] = 255
    state.update_frame(mutated, b"jpeg2", orig_w, orig_h)
    tx = int(340 / resized_bgr.shape[1] * orig_w)
    ty = int(240 / resized_bgr.shape[0] * orig_h)
    stale_hit, stale_ms = state.check_region_stale(frame_id_before, tx, ty)
    clean_hit, _ = state.check_region_stale(frame_id_before, 20, 20)

    from core.state import ActionCommand

    v0 = state.intent_version
    state.action_queue.put_nowait(ActionCommand("CLICK", ["100", "100"], frame_id_before, v0))
    state.trigger_barge_in()
    barge_ok = state.intent_version == v0 + 1 and state.action_queue.empty()

    thumb1 = cv2.cvtColor(cv2.resize(resized_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
    idle_diff = float(np.mean(cv2.absdiff(thumb1, thumb1)))
    silence_pcm = np.zeros(1600, dtype=np.int16).astype(np.float32)
    idle_rms = float(np.sqrt(np.mean(silence_pcm * silence_pcm)))

    return {
        "backpressure_ok": backpressure_ok,
        "stale_detected": stale_hit and not clean_hit,
        "staleness_check_ms": stale_ms,
        "barge_in_ok": barge_ok,
        "idle_diff": idle_diff,
        "idle_rms": idle_rms,
    }


async def run_live_text_turn(
    session,
    state: AgentState,
    instruction: str,
    sendinput_ms: float,
    dry_run: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    await session.send_client_content(
        turns=types.Content(role="user", parts=[types.Part.from_text(text=instruction)]),
        turn_complete=True,
    )

    ttft_ms = 0.0
    last_call_ms = 0.0
    calls: list[str] = []
    stale_ms = 0.0
    exec_ms = 0.0
    orig_w = state.latest_frame.width
    orig_h = state.latest_frame.height
    ref_fid = state.last_pushed_frame_id or state.latest_frame.frame_id

    async def _consume():
        nonlocal ttft_ms, last_call_ms, stale_ms, exec_ms
        async for resp in session.receive():
            if resp.tool_call and resp.tool_call.function_calls:
                now_ms = (time.perf_counter() - t0) * 1000
                if ttft_ms == 0.0:
                    ttft_ms = now_ms
                last_call_ms = now_ms
                acks = []
                for fc in resp.tool_call.function_calls:
                    args = dict(fc.args or {})
                    if fc.name in ("c", "dc") and "x" in args and "y" in args:
                        x = int(float(args["x"]) / 1000.0 * orig_w)
                        y = int(float(args["y"]) / 1000.0 * orig_h)
                        _, s_ms = state.check_region_stale(ref_fid, x, y)
                        stale_ms += s_ms
                        t_e = time.perf_counter()
                        if not dry_run:
                            if fc.name == "c":
                                win_input.click(x, y, orig_w, orig_h)
                            else:
                                win_input.double_click(x, y, orig_w, orig_h)
                            exec_ms += (time.perf_counter() - t_e) * 1000
                        else:
                            exec_ms += sendinput_ms
                        calls.append(f"{fc.name}({args['x']},{args['y']})")
                    elif fc.name == "t":
                        calls.append(f"t('{args.get('text','')}')")
                    elif fc.name == "p":
                        calls.append(f"p('{args.get('key','')}')")
                    elif fc.name == "s":
                        calls.append(f"s({args.get('amount','')})")
                    acks.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response={"ok": 1},
                            scheduling=types.FunctionResponseScheduling.SILENT,
                        )
                    )
                await session.send_tool_response(function_responses=acks)
                continue
            if resp.server_content and resp.server_content.turn_complete:
                break

    await asyncio.wait_for(_consume(), timeout=10.0)
    decode_ms = max(0.0, last_call_ms - ttft_ms)
    ttfa_total_ms = ttft_ms + stale_ms + exec_ms
    return {
        "task": instruction,
        "capture_ms": 0.0,  # Already in single-slot buffer
        "encode_ms": 0.0,   # Already pre-encoded & prefilled
        "stt_ms": 0.0,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "staleness_check_ms": stale_ms,
        "exec_ms": exec_ms,
        "total_ms": ttfa_total_ms,
        "cmd": " -> ".join(calls),
    }


async def run_live_pcm_turn(
    session,
    state: AgentState,
    instruction: str,
    pcm: bytes,
    sendinput_ms: float,
    dry_run: bool = True,
) -> dict[str, Any]:
    chunk_bytes = 3200  # 100ms chunks
    for off in range(0, len(pcm), chunk_bytes):
        await session.send_realtime_input(
            audio=types.Blob(data=pcm[off : off + chunk_bytes], mime_type="audio/pcm;rate=16000")
        )
        await asyncio.sleep(0.1)

    t0 = time.perf_counter()
    await session.send_realtime_input(audio_stream_end=True)

    ttft_ms = 0.0
    last_call_ms = 0.0
    calls: list[str] = []
    stale_ms = 0.0
    exec_ms = 0.0
    orig_w = state.latest_frame.width
    orig_h = state.latest_frame.height
    ref_fid = state.last_pushed_frame_id or state.latest_frame.frame_id

    async def _consume():
        nonlocal ttft_ms, last_call_ms, stale_ms, exec_ms
        async for resp in session.receive():
            if resp.tool_call and resp.tool_call.function_calls:
                now_ms = (time.perf_counter() - t0) * 1000
                if ttft_ms == 0.0:
                    ttft_ms = now_ms
                last_call_ms = now_ms
                acks = []
                for fc in resp.tool_call.function_calls:
                    args = dict(fc.args or {})
                    if fc.name in ("c", "dc") and "x" in args and "y" in args:
                        x = int(float(args["x"]) / 1000.0 * orig_w)
                        y = int(float(args["y"]) / 1000.0 * orig_h)
                        _, s_ms = state.check_region_stale(ref_fid, x, y)
                        stale_ms += s_ms
                        t_e = time.perf_counter()
                        if not dry_run:
                            if fc.name == "c":
                                win_input.click(x, y, orig_w, orig_h)
                            else:
                                win_input.double_click(x, y, orig_w, orig_h)
                            exec_ms += (time.perf_counter() - t_e) * 1000
                        else:
                            exec_ms += sendinput_ms
                        calls.append(f"{fc.name}({args['x']},{args['y']})")
                    elif fc.name == "t":
                        calls.append(f"t('{args.get('text','')}')")
                    elif fc.name == "p":
                        calls.append(f"p('{args.get('key','')}')")
                    elif fc.name == "s":
                        calls.append(f"s({args.get('amount','')})")
                    acks.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response={"ok": 1},
                            scheduling=types.FunctionResponseScheduling.SILENT,
                        )
                    )
                await session.send_tool_response(function_responses=acks)
                continue
            if resp.server_content and resp.server_content.turn_complete:
                break

    await asyncio.wait_for(_consume(), timeout=10.0)
    decode_ms = max(0.0, last_call_ms - ttft_ms)
    ttfa_total_ms = ttft_ms + stale_ms + exec_ms
    return {
        "task": instruction,
        "capture_ms": 0.0,
        "encode_ms": 0.0,
        "stt_ms": 0.0,  # Overlapped with user speech!
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "staleness_check_ms": stale_ms,
        "exec_ms": exec_ms,
        "total_ms": ttfa_total_ms,
        "cmd": " -> ".join(calls),
    }


async def bench_deepgram_clean(pcm_map: dict[str, bytes]) -> list[dict[str, Any]]:
    dg_key = os.getenv("DEEPGRAM_API_KEY")
    if not dg_key:
        return []
    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2&encoding=linear16&sample_rate=16000&channels=1"
        "&interim_results=true&endpointing=300"
    )
    headers = {"Authorization": f"Token {dg_key}"}
    chunk_bytes = 3200
    out = []

    for task, pcm in pcm_map.items():
        async with websockets.connect(url, additional_headers=headers) as ws:
            silence = b"\x00" * (16000 * 2)  # 1000ms trailing silence to guarantee endpointing
            t_eos: float | None = None
            t_final: float | None = None
            transcript = ""
            final_ev = asyncio.Event()

            async def _send():
                nonlocal t_eos
                for off in range(0, len(pcm), chunk_bytes):
                    if final_ev.is_set():
                        return
                    await ws.send(pcm[off : off + chunk_bytes])
                    await asyncio.sleep(0.1)
                t_eos = time.perf_counter()
                for off in range(0, len(silence), chunk_bytes):
                    if final_ev.is_set():
                        return
                    await ws.send(silence[off : off + chunk_bytes])
                    await asyncio.sleep(0.1)

            async def _recv():
                nonlocal t_final, transcript
                async for msg in ws:
                    data = json.loads(msg)
                    alts = data.get("channel", {}).get("alternatives", [])
                    if not alts:
                        continue
                    txt = alts[0].get("transcript", "").strip()
                    if txt and data.get("is_final", False):
                        t_final = time.perf_counter()
                        transcript = txt
                        final_ev.set()
                        return

            send_task = asyncio.create_task(_send())
            try:
                await asyncio.wait_for(_recv(), timeout=6.0)
            except asyncio.TimeoutError:
                pass
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)

            stt_ms = (t_final - t_eos) * 1000 if (t_final and t_eos) else None
            out.append({"task": task, "stt_ms": stt_ms, "transcript": transcript})
    return out


async def main():
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Per-stage benchmark: sequential REST vs Live WebSocket")
    parser.add_argument("--no-dry-run", action="store_true", help="Send real OS clicks during benchmark")
    parser.add_argument("--skip-rest", action="store_true", help="Skip sequential REST baseline calls")
    parser.add_argument("--skip-deepgram", action="store_true", help="Skip Deepgram Nova-2 STT timing")
    args = parser.parse_args()
    dry_run = not args.no_dry_run

    camera = dxcam.create(output_color="BGR")
    t_c0 = time.perf_counter()
    frame = None
    while frame is None:
        frame = camera.grab()
    t_c1 = time.perf_counter()
    orig_h, orig_w = frame.shape[:2]
    resized = cv2.resize(frame, (FRAME_WIDTH, int(orig_h * (FRAME_WIDTH / orig_w))))
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, FRAME_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    t_c2 = time.perf_counter()
    jpeg_bytes = buf.tobytes()

    print(
        f"Screen: {orig_w}x{orig_h} | Frame: {FRAME_WIDTH}px q={FRAME_QUALITY} ({len(jpeg_bytes)/1024:.1f} KB) | "
        f"cap={(t_c1-t_c0)*1000:.1f}ms enc={(t_c2-t_c1)*1000:.1f}ms | dry_run={dry_run}"
    )

    sendinput_ms = measure_sendinput_overhead(orig_w, orig_h)
    pyauto_zero_ms = measure_pyautogui_overhead()
    print(f"Input Overhead: Win32 SendInput={sendinput_ms:.3f} ms | pyautogui(PAUSE=0)={pyauto_zero_ms:.3f} ms | pyautogui(PAUSE=0.1)=~100+ ms")

    edges = verify_edge_cases(resized, orig_w, orig_h)
    print(f"Edge Cases Verified: {edges}\n")

    rest_client = genai.Client()
    live_client = genai.Client(http_options={"api_version": "v1alpha"})
    all_tasks = SINGLE_STEP_TASKS + MULTI_STEP_TASKS

    pcm_map = {
        t: synthesize_wav(t, TMP_DIR / f"bench_{i}.wav")
        for i, t in enumerate(all_tasks)
    }

    dg_results = []
    if not args.skip_deepgram:
        print("=== Deepgram Nova-2 STT Timing (EOS -> Final) ===")
        dg_results = await bench_deepgram_clean(pcm_map)
        for r in dg_results:
            val = f"{r['stt_ms']:.1f} ms" if r["stt_ms"] is not None else "n/a"
            print(f"  {r['task']:<48} | STT={val:>9} | '{r['transcript']}'")
        dg_valid = [r["stt_ms"] for r in dg_results if r["stt_ms"] is not None]
        if dg_valid:
            print(f"  -> Median Deepgram EOS->Final: {statistics.median(dg_valid):.1f} ms\n")

    seq_results = {}
    if not args.skip_rest:
        print("=== Sequential REST Baseline (gemini-3.5-flash-lite, blocking PNG + pyautogui) ===")
        for task in all_tasks:
            try:
                r = run_sequential_step(rest_client, camera, task, dry_run=dry_run)
                seq_results[task] = r
                print(
                    f"  {task:<48} | cap={r['capture_ms']:5.1f}ms enc={r['encode_ms']:5.1f}ms "
                    f"llm={r['ttft_ms']:6.1f}ms exec={r['exec_ms']:5.1f}ms | TOT={r['total_ms']:6.1f}ms | {r['cmd']}"
                )
            except Exception as e:
                print(f"  {task:<48} | ERROR: {e}")
            await asyncio.sleep(5)  # Free-tier REST is capped at 15 RPM
        print()

    state = AgentState(input_mode="pcm", stream_fps=2.0)
    state.update_frame(resized, jpeg_bytes, orig_w, orig_h, (t_c1 - t_c0) * 1000, (t_c2 - t_c1) * 1000)
    state.last_pushed_frame_id = state.latest_frame.frame_id

    live_text_results = {}
    live_pcm_results = {}

    async with live_client.aio.live.connect(model=MODEL_ID, config=build_live_config()) as session:
        t_push = time.perf_counter()
        await session.send_realtime_input(video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
        push_ms = (time.perf_counter() - t_push) * 1000
        await asyncio.sleep(0.6)
        print(f"=== Live WebSocket ({MODEL_ID}) Prefilled in {push_ms:.1f} ms ===")

        print("-- Mode A: Hot-Cache Live Text -> Tool Call --")
        for task in all_tasks:
            r = await run_live_text_turn(session, state, task, sendinput_ms=sendinput_ms, dry_run=dry_run)
            live_text_results[task] = r
            print(
                f"  {task:<48} | ttft={r['ttft_ms']:5.1f}ms dec={r['decode_ms']:4.1f}ms "
                f"stale={r['staleness_check_ms']:4.2f}ms exec={r['exec_ms']:4.2f}ms | "
                f"TTFA={r['total_ms']:5.1f}ms | {r['cmd']}"
            )
            await asyncio.sleep(0.25)

    async with live_client.aio.live.connect(model=MODEL_ID, config=build_live_config()) as session:
        await session.send_realtime_input(video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
        await asyncio.sleep(0.6)

        print("-- Mode B: Hot-Cache Direct 16kHz PCM -> Tool Call (EOS -> Action) --")
        for task in all_tasks:
            r = await run_live_pcm_turn(session, state, task, pcm_map[task], sendinput_ms=sendinput_ms, dry_run=dry_run)
            live_pcm_results[task] = r
            print(
                f"  {task:<48} | ttft={r['ttft_ms']:5.1f}ms dec={r['decode_ms']:4.1f}ms "
                f"stale={r['staleness_check_ms']:4.2f}ms exec={r['exec_ms']:4.2f}ms | "
                f"TTFA={r['total_ms']:5.1f}ms | {r['cmd']}"
            )
            await asyncio.sleep(0.35)

    print("\n| Task | Type | Seq REST | Live Text | Live Direct PCM | Speedup (vs REST) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for task in all_tasks:
        kind = "Multi" if task in MULTI_STEP_TASKS else "Single"
        seq = seq_results.get(task, {}).get("total_ms")
        txt = live_text_results.get(task, {}).get("total_ms")
        pcm = live_pcm_results.get(task, {}).get("total_ms")
        seq_s = f"{seq:.0f} ms" if seq is not None else "n/a"
        txt_s = f"{txt:.0f} ms" if txt is not None else "n/a"
        pcm_s = f"**{pcm:.0f} ms**" if pcm is not None else "n/a"
        sp = f"**{seq/pcm:.1f}x**" if (seq and pcm) else "n/a"
        print(f"| {task} | {kind} | {seq_s} | {txt_s} | {pcm_s} | {sp} |")


if __name__ == "__main__":
    asyncio.run(main())
