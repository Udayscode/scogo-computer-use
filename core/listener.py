import asyncio
import json
import os
import time
from collections import deque

import numpy as np
import sounddevice as sd
import websockets

from core.state import AgentState


async def listen_loop(state: AgentState, vad_rms_threshold: float = 350.0, hangover_chunks: int = 3):
    if state.input_mode == "text":
        await _text_input_loop(state)
        return
    if state.input_mode == "deepgram":
        await _deepgram_loop(state)
        return
    await _direct_pcm_vad_loop(state, vad_rms_threshold=vad_rms_threshold, hangover_chunks=hangover_chunks)


async def _direct_pcm_vad_loop(state: AgentState, vad_rms_threshold: float = 350.0, hangover_chunks: int = 3):
    mic_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
    loop = asyncio.get_running_loop()
    pre_roll: deque[bytes] = deque(maxlen=2)  # 200 ms pre-roll avoids clipping speech onset
    silent_chunks = 0
    speaking = False

    def mic_callback(indata, frames, time_info, status):
        raw = bytes(indata)
        if not mic_q.full():
            loop.call_soon_threadsafe(mic_q.put_nowait, raw)

    print(f"[Listener] Direct 16kHz PCM -> Live API (VAD RMS > {vad_rms_threshold:.0f}, hangover={hangover_chunks*100}ms).")
    with sd.RawInputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        blocksize=1600,  # 100 ms chunks
        callback=mic_callback,
    ):
        while state.running:
            chunk = await mic_q.get()
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

            if rms > vad_rms_threshold:
                silent_chunks = 0
                if not speaking:
                    speaking = True
                    state.is_speaking = True
                    if state.in_flight_turn or not state.action_queue.empty():
                        print(f"[Listener] Barge-in detected (RMS={rms:.0f}) — flushing pending actions!")
                        state.trigger_barge_in()
                    for pre in pre_roll:
                        state.push_audio_chunk(pre)
                    pre_roll.clear()
                state.push_audio_chunk(chunk)
            elif speaking:
                silent_chunks += 1
                state.push_audio_chunk(chunk)
                if silent_chunks >= hangover_chunks:
                    speaking = False
                    state.is_speaking = False
                    silent_chunks = 0
                    state.push_audio_chunk(None)  # Triggers audio_stream_end=True
            else:
                pre_roll.append(chunk)


async def _deepgram_loop(state: AgentState):
    dg_key = os.getenv("DEEPGRAM_API_KEY")
    if not dg_key:
        print("[Listener] DEEPGRAM_API_KEY not set — falling back to text mode.")
        await _text_input_loop(state)
        return

    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2&encoding=linear16&sample_rate=16000&channels=1"
        "&interim_results=true&endpointing=300"
    )
    headers = {"Authorization": f"Token {dg_key}"}
    audio_q: asyncio.Queue[bytes] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def mic_callback(indata, frames, time_info, status):
        loop.call_soon_threadsafe(audio_q.put_nowait, bytes(indata))

    print("[Listener] Connected to Deepgram Nova-2 streaming STT. Speak anytime...")
    with sd.RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=1600, callback=mic_callback):
        async with websockets.connect(url, additional_headers=headers) as ws:
            last_speech_ts = 0.0

            async def sender():
                nonlocal last_speech_ts
                while state.running:
                    chunk = await audio_q.get()
                    samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                    if samples.size and float(np.sqrt(np.mean(samples * samples))) > 350.0:
                        last_speech_ts = time.perf_counter()
                    await ws.send(chunk)

            async def receiver():
                async for msg in ws:
                    data = json.loads(msg)
                    alts = data.get("channel", {}).get("alternatives", [])
                    if not alts:
                        continue
                    transcript = alts[0].get("transcript", "").strip()
                    if transcript and data.get("is_final", False):
                        stt_ms = (time.perf_counter() - last_speech_ts) * 1000 if last_speech_ts else 0.0
                        print(f"[Listener] FINAL ({stt_ms:.0f}ms): {transcript}")
                        state.update_intent(transcript, stt_ms=stt_ms)

            await asyncio.gather(sender(), receiver())


async def _text_input_loop(state: AgentState):
    loop = asyncio.get_running_loop()
    while state.running:
        cmd = await loop.run_in_executor(None, input, "\nInstruction > ")
        if cmd.strip().lower() in ("quit", "exit"):
            state.running = False
            break
        state.update_intent(cmd)
