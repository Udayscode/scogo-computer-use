import asyncio
import ctypes
import io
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

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

MODEL_ID = "gemini-4-live"
TASKS = [
    "click the Windows start button",
    "click the search bar",
    "click the middle of the taskbar",
]

# Reuse compact single-action tool for sweep
CLICK_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="c",
            description="Click at normalized 0-1000 screen coordinates (x, y).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x": types.Schema(type=types.Type.INTEGER),
                    "y": types.Schema(type=types.Type.INTEGER),
                },
                required=["x", "y"],
            ),
        )
    ]
)

SYSTEM_PROMPT = (
    "Windows UI agent. Screen coords are normalized 0-1000 (0,0 top-left, 1000,1000 bottom-right). "
    "Immediately call c(x, y) on the exact target UI element. Do not speak."
)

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


def grab_frame() -> np.ndarray:
    cam = dxcam.create(output_color="BGR")
    frame = None
    deadline = time.perf_counter() + 3.0
    while frame is None and time.perf_counter() < deadline:
        frame = cam.grab()
    if frame is None:
        raise RuntimeError("dxcam.grab() returned None")
    return frame


def detect_taskbar_gt(frame_bgr: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    """Measure approximate ground-truth normalized boxes on bottom taskbar."""
    h, w = frame_bgr.shape[:2]
    y0 = int(h * 0.95)
    strip = frame_bgr[y0:h, :]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    light = gray > 60
    row_counts = np.mean(light, axis=0)
    lx = np.where(row_counts > 0.55)[0]
    segs = [
        (int(s[0] / w * 1000), int(s[-1] / w * 1000))
        for s in np.split(lx, np.where(np.diff(lx) > 6)[0] + 1)
        if len(s) > 10
    ]
    # Fallback heuristics if theme differs
    gt = {
        "click the Windows start button": (104, 121, 955, 995),
        "click the search bar": (143, 298, 955, 995),
        "click the middle of the taskbar": (400, 600, 955, 995),
    }
    if len(segs) >= 2:
        start_seg = segs[0]
        search_seg = next((s for s in segs if (s[1] - s[0]) > 100), segs[1])
        gt["click the Windows start button"] = (start_seg[0], start_seg[1], 955, 995)
        gt["click the search bar"] = (search_seg[0], search_seg[1], 955, 995)
    return gt


def point_in_box_err(x: int | None, y: int | None, box: tuple[int, int, int, int]) -> tuple[bool, float]:
    if x is None or y is None:
        return False, 999.0
    x1, x2, y1, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    inside = x1 <= x <= x2 and y1 <= y <= y2
    dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
    return inside, dist


def encode_jpeg(frame: np.ndarray, width: int, quality: int) -> tuple[bytes, float]:
    t0 = time.perf_counter()
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, int(h * (width / w))))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes(), (time.perf_counter() - t0) * 1000


def synthesize_wavs() -> dict[str, bytes]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, task in enumerate(TASKS):
        wav_path = TMP_DIR / f"cmd_{i}.wav"
        if not wav_path.exists():
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 1; "
                "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
                f"$s.SetOutputToWaveFile('{wav_path}', $fmt); "
                f"$s.Speak('{task}'); "
                "$s.Dispose();"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        with wave.open(str(wav_path), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
        out[task] = pcm
    return out


async def run_sweep_cfg(
    client: genai.Client,
    frame: np.ndarray,
    gt: dict[str, tuple[int, int, int, int]],
    width: int,
    quality: int,
    media_res: str | None = None,
) -> dict[str, Any]:
    jpeg_bytes, enc_ms = encode_jpeg(frame, width, quality)
    cfg_kwargs: dict[str, Any] = dict(
        response_modalities=["AUDIO"],
        system_instruction=types.Content(parts=[types.Part.from_text(text=SYSTEM_PROMPT)]),
        tools=[CLICK_TOOL],
        temperature=0.0,
    )
    if media_res:
        cfg_kwargs["media_resolution"] = getattr(types.MediaResolution, media_res)
    cfg = types.LiveConnectConfig(**cfg_kwargs)

    label = f"{width}px q={quality}" + (f" res={media_res}" if media_res else "")
    try:
        async with client.aio.live.connect(model=MODEL_ID, config=cfg) as session:
            t_push = time.perf_counter()
            await session.send_realtime_input(video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
            push_ms = (time.perf_counter() - t_push) * 1000
            await asyncio.sleep(0.5)

            ttfas, totals, hits, errs, coords_out = [], [], [], [], []
            for task in TASKS:
                t0 = time.perf_counter()
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part.from_text(text=task)]),
                    turn_complete=True,
                )
                ttfa_ms = None
                cx = cy = None

                async def _consume():
                    nonlocal ttfa_ms, cx, cy
                    async for resp in session.receive():
                        if resp.tool_call and resp.tool_call.function_calls:
                            fc = resp.tool_call.function_calls[0]
                            ttfa_ms = (time.perf_counter() - t0) * 1000
                            args = dict(fc.args or {})
                            cx, cy = args.get("x"), args.get("y")
                            await session.send_tool_response(
                                function_responses=[
                                    types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response={"ok": 1},
                                        scheduling=types.FunctionResponseScheduling.SILENT,
                                    )
                                ]
                            )
                            continue
                        if resp.server_content and resp.server_content.turn_complete:
                            break

                await asyncio.wait_for(_consume(), timeout=8.0)
                total_ms = (time.perf_counter() - t0) * 1000
                inside, dist = point_in_box_err(cx, cy, gt[task])
                ttfas.append(ttfa_ms or total_ms)
                totals.append(total_ms)
                hits.append(inside)
                errs.append(dist)
                coords_out.append(f"({cx},{cy}){'✓' if inside else '✗'}")

            return {
                "label": label,
                "kb": len(jpeg_bytes) / 1024,
                "enc_ms": enc_ms,
                "push_ms": push_ms,
                "med_ttfa": statistics.median(ttfas),
                "med_total": statistics.median(totals),
                "hits": sum(hits),
                "n": len(hits),
                "med_err": statistics.median(errs),
                "coords": " ".join(coords_out),
                "error": None,
            }
    except Exception as e:
        return {"label": label, "error": f"{type(e).__name__}: {e}"}


async def bench_deepgram_stt(pcm_map: dict[str, bytes]) -> list[dict[str, Any]]:
    dg_key = os.getenv("DEEPGRAM_API_KEY")
    if not dg_key:
        return []
    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2&encoding=linear16&sample_rate=16000&channels=1"
        "&interim_results=true&endpointing=300"
    )
    headers = {"Authorization": f"Token {dg_key}"}
    results = []
    chunk_bytes = 3200  # 100ms chunks of 16kHz int16 mono

    async with websockets.connect(url, additional_headers=headers) as ws:
        for task, pcm in pcm_map.items():
            # Stream speech in real time, then append 300ms silence to trigger endpointing
            silence = b"\x00" * (16000 * 2 // 2)  # 500ms silence
            payload = pcm + silence
            t_eos = None
            t_final = None
            transcript = ""
            speech_done = asyncio.Event()

            async def _send():
                nonlocal t_eos
                for off in range(0, len(pcm), chunk_bytes):
                    await ws.send(pcm[off : off + chunk_bytes])
                    await asyncio.sleep(0.1)
                t_eos = time.perf_counter()
                speech_done.set()
                for off in range(0, len(silence), chunk_bytes):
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
                    if txt and data.get("is_final", False) and speech_done.is_set():
                        t_final = time.perf_counter()
                        transcript = txt
                        break

            send_task = asyncio.create_task(_send())
            try:
                await asyncio.wait_for(_recv(), timeout=5.0)
            except asyncio.TimeoutError:
                pass
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)

            # Wait briefly between utterances so Deepgram clears buffers
            await asyncio.sleep(0.3)
            stt_ms = (t_final - t_eos) * 1000 if (t_final and t_eos) else None
            results.append({"task": task, "stt_ms": stt_ms, "transcript": transcript})
    return results


async def bench_direct_pcm_live(
    client: genai.Client,
    jpeg_bytes: bytes,
    pcm_map: dict[str, bytes],
) -> list[dict[str, Any]]:
    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=types.Content(parts=[types.Part.from_text(text=SYSTEM_PROMPT)]),
        tools=[CLICK_TOOL],
        temperature=0.0,
    )
    results = []
    chunk_bytes = 3200  # 100ms chunks

    async with client.aio.live.connect(model=MODEL_ID, config=cfg) as session:
        await session.send_realtime_input(video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
        await asyncio.sleep(0.5)

        for task, pcm in pcm_map.items():
            # Stream speech in real-time chunks, mark audio_stream_end right after last speech sample
            for off in range(0, len(pcm), chunk_bytes):
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm[off : off + chunk_bytes], mime_type="audio/pcm;rate=16000")
                )
                await asyncio.sleep(0.1)
            t_eos = time.perf_counter()
            await session.send_realtime_input(audio_stream_end=True)

            ttfa_ms = None
            cx = cy = None

            async def _consume():
                nonlocal ttfa_ms, cx, cy
                async for resp in session.receive():
                    if resp.tool_call and resp.tool_call.function_calls:
                        fc = resp.tool_call.function_calls[0]
                        ttfa_ms = (time.perf_counter() - t_eos) * 1000
                        args = dict(fc.args or {})
                        cx, cy = args.get("x"), args.get("y")
                        await session.send_tool_response(
                            function_responses=[
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response={"ok": 1},
                                    scheduling=types.FunctionResponseScheduling.SILENT,
                                )
                            ]
                        )
                        continue
                    if resp.server_content and resp.server_content.turn_complete:
                        break

            try:
                await asyncio.wait_for(_consume(), timeout=8.0)
            except asyncio.TimeoutError:
                pass
            total_ms = (time.perf_counter() - t_eos) * 1000
            results.append({"task": task, "ttfa_ms": ttfa_ms, "total_ms": total_ms, "coord": f"({cx},{cy})"})
            await asyncio.sleep(0.3)
    return results


async def main():
    load_dotenv_if_present()
    frame = grab_frame()
    gt = detect_taskbar_gt(frame)
    print(f"Screen: {frame.shape[1]}x{frame.shape[0]} | GT boxes: {gt}")

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    jb_ref, _ = encode_jpeg(frame, 768, 50)
    (TMP_DIR / "sweep_ref.jpg").write_bytes(jb_ref)

    client = genai.Client(http_options={"api_version": "v1alpha"})

    print("\n=== 1. Resolution x Quality (+ media_resolution) Sweep ===")
    sweep_plan = [
        (512, 40, None),
        (512, 50, None),
        (640, 40, None),
        (640, 50, None),
        (768, 40, None),
        (768, 50, None),
        (768, 50, "MEDIA_RESOLUTION_LOW"),
        (768, 50, "MEDIA_RESOLUTION_MEDIUM"),
    ]
    rows = []
    for w, q, mr in sweep_plan:
        r = await run_sweep_cfg(client, frame, gt, w, q, mr)
        if r.get("error"):
            print(f"  {r['label']:<28} -> ERROR: {r['error']}")
        else:
            print(
                f"  {r['label']:<28} | {r['kb']:5.1f} KB | enc={r['enc_ms']:4.1f}ms | "
                f"TTFA={r['med_ttfa']:6.1f}ms | Tot={r['med_total']:6.1f}ms | "
                f"Hits={r['hits']}/{r['n']} medErr={r['med_err']:4.1f} | {r['coords']}"
            )
            rows.append(r)

    print("\n=== 2. A/B Audio Hop Test: Deepgram STT vs Direct PCM -> gemini-4-live ===")
    pcm_map = synthesize_wavs()
    for t, pcm in pcm_map.items():
        print(f"  WAV '{t}': {len(pcm)} bytes ({len(pcm)/(16000*2)*1000:.0f} ms audio)")

    print("  [A] Deepgram Nova-2 STT (end-of-speech -> final transcript):")
    dg_res = await bench_deepgram_stt(pcm_map)
    for r in dg_res:
        print(f"    {r['task']:<31} | STT={r['stt_ms'] if r['stt_ms'] else -1:6.1f}ms | '{r['transcript']}'")
    dg_valid = [r["stt_ms"] for r in dg_res if r["stt_ms"] is not None]
    if dg_valid:
        print(f"    -> Median Deepgram EOS->Final: {statistics.median(dg_valid):.1f} ms")

    print("  [B] Direct 16kHz PCM -> gemini-4-live (end-of-speech -> tool call):")
    pcm_res = await bench_direct_pcm_live(client, jb_ref, pcm_map)
    for r in pcm_res:
        print(
            f"    {r['task']:<31} | TTFA={r['ttfa_ms'] if r['ttfa_ms'] else -1:6.1f}ms | "
            f"Total={r['total_ms']:6.1f}ms | {r['coord']}"
        )
    pcm_valid = [r["ttfa_ms"] for r in pcm_res if r["ttfa_ms"] is not None]
    if pcm_valid:
        print(f"    -> Median Direct PCM EOS->Click: {statistics.median(pcm_valid):.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
