# Real-Time Windows Computer-Use Agent

A concurrent Windows desktop agent that watches the screen at 30 FPS, streams mic audio straight into a persistent **Gemini Live WebSocket (`gemini-4-live`)**, and injects OS input via Win32 `SendInput`. Single-step commands land in **171–286 ms** end-to-end (and **562 ms** for a 3-step `click -> type -> press` chain), compared to **~3.2 s** for a traditional sequential REST agent.

---

## Benchmark Results

Measured with `time.perf_counter()` on native Windows Python 3.13 (`1920×1080`, `768px` JPEG `q=50` ≈ `38.3 KB`). All timings are Time-to-First-Action (TTFA) from end of utterance; `benchmark.py` runs with `dry_run=True` for desktop safety while timing real `user32.SendInput` syscalls.

| Task | Type | Seq REST | Live Text | Live Direct PCM | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `click the Windows start button` | Single | 3,186 ms | 509 ms | **171 ms** | **18.7x** |
| `click the search bar` | Single | 3,070 ms | 451 ms | **206 ms** | **14.9x** |
| `click the middle of the taskbar` | Single | 3,590 ms | 419 ms | **286 ms** | **12.6x** |
| `click the search bar, type notepad, and press enter` | Multi | 3,291 ms | 489 ms | **562 ms** | **5.9x** |

### Per-Stage Breakdown

| Pipeline | Capture | Encode | STT | TTFT | Decode | Stale Check | Exec | Total TTFA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seq REST (`gemini-3.5-flash-lite`) | 4–6 ms | 27–77 ms | — | 2,939–3,457 ms | — | — | 100.3 ms | 3,071–3,590 ms |
| Live Text (`gemini-4-live`) | 0.0 ms* | 0.0 ms* | — | 418.5–508.5 ms | 0.0–1.5 ms | 0.18–0.24 ms | 0.09 ms | 418.8–508.9 ms |
| **Live Direct PCM (`gemini-4-live`)** | 0.0 ms* | 0.0 ms* | 0.0 ms† | 170.3–561.9 ms | 0.0–1.6 ms | 0.18–0.24 ms | 0.09 ms | **170.6–562.2 ms** |

\* Screen capture (`~4–6 ms` steady-state) and JPEG encode (`2.6 ms`) run continuously in the background observer loop, off the critical path.  
† Streaming raw 16 kHz PCM directly overlaps audio understanding with speech; Deepgram Nova-2 returned `11.7 ms` (multi-step WAV) and `92.1 ms` (search-bar WAV) after endpointing, while adding an extra WebSocket hop.

---

## Architecture

```mermaid
flowchart LR
    OBS["Observer (30 FPS dxcam)<br/>160×90 diff gate · 768px q=50"] -->|changed frames| BUF["AgentState<br/>single-slot buffer · intent_version"]
    MIC["Listener (16 kHz PCM)<br/>RMS VAD · 200 ms pre-roll"] -->|speech chunks only| WS["gemini-4-live WebSocket<br/>video ≤2 FPS · compact tools · SILENT ack"]
    MIC -.->|barge-in onset| BUF
    BUF -->|prefill| WS
    WS -->|tool calls| EXEC["Executor (Win32 SendInput)<br/>version + region diff check"]
    BUF -->|frame crop & version| EXEC
```

---

## What Actually Cut the Latency

- **Speculative WebSocket prefill (~2.5–3.0 s saved):** Stateless REST paid a cold PNG upload + vision encoder + KV-cache prefill (`2.9–3.5 s`) *after* every command. Pushing changed frames in the background over `send_realtime_input(video=...)` takes `2.8 ms` and keeps the KV cache warm before you speak.
- **Direct 16 kHz PCM over Deepgram STT (~200–300 ms saved):** Streaming mic audio straight into `gemini-4-live` drops the extra STT hop and overlaps speech encoding with speaking. Single-step commands dropped from `419–509 ms` (text) to `171–286 ms` (PCM).
- **`SILENT` tool scheduling + short tool names (~1 ms drain):** Gemini Live audio models reject `response_modalities=["TEXT"]`, so we use `AUDIO` + compact tool calls (`c`, `dc`, `t`, `p`, `s`) and `FunctionResponseScheduling.SILENT` to suppress post-click speech (`Total - TTFA ≈ 1 ms`).
- **Win32 `SendInput` (~100 ms saved):** Replacing `pyautogui` (default `PAUSE=0.1` = `100.3 ms`) with direct `ctypes.windll.user32.SendInput` cut input injection to `0.088 ms`.
- **Model & resolution choices:** `gemini-4-live` was the only tested Live model that accurately grounded on our left-aligned Windows 11 taskbar (`(115,966)` Start, `(220,966)` Search vs `136–177 px` misses on `2.5`, `3.1`, and `3.8`), though small-icon grounding still varies across captures (e.g., `c(325,966)` in the latest benchmark vs `c(113,966)` in the earlier sweep). `768px q=50` (~37 KB, `2.9 ms` encode) beat `512px`/`640px`/`q=40` on icon legibility with no latency penalty.

---

## Edge Cases Handled

| Edge Case | Mechanism | Verified Result |
| :--- | :--- | :---: |
| 30 FPS → 2 FPS backpressure | Single-slot `latest_frame` overwrite + 20-frame ring dict | 30 pushed → latest `#30`, history=20 |
| Mid-inference UI change | `cv2.absdiff` on 64×64 crop around `(x, y)` before `SendInput` | Stale click dropped (`0.18–0.24 ms`) |
| Mid-sentence barge-in | `intent_version` bump + `action_queue` flush on speech onset / `interrupted` | Pending action flushed |
| Idle screen / silence | 160×90 grayscale diff gate + RMS VAD gate | 0 B sent when idle (`diff=0`, `rms=0`) |

---

## Files

- [agent.py](agent.py) — Entry point running the 4 concurrent `asyncio` loops (`--mode pcm|deepgram|text`)
- [core/state.py](core/state.py) — Single-slot frame buffer, bounded history, `intent_version`, staleness check
- [core/observer.py](core/observer.py) — 30 FPS `dxcam` capture, 160×90 diff gate, 768px JPEG q=50 encoder
- [core/listener.py](core/listener.py) — Direct 16 kHz PCM + RMS VAD (default), Deepgram Nova-2 fallback, text mode
- [core/inferencer.py](core/inferencer.py) — Persistent `gemini-4-live` WebSocket, background `video=` push, compact tools
- [core/win_input.py](core/win_input.py) — Win32 `SendInput` wrapper (`click`, `double_click`, `type_text`, `press_key`, `scroll`)
- [core/executor.py](core/executor.py) — Barge-in check, region diff check, and `SendInput` dispatch
- [baseline.py](baseline.py) — Sequential blocking REST baseline (`gemini-3.5-flash-lite`, PNG, `pyautogui`)
- [benchmark.py](benchmark.py) — Single-step + multi-step benchmark harness and edge-case checks
- [test_live_latency.py](test_live_latency.py) — Live WebSocket model & modality latency probe
- [sweep.py](sweep.py) — Resolution × quality and Deepgram vs direct PCM sweep

---

## Quick Start

Requires Windows 10/11 and Python 3.13.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env  # add GEMINI_API_KEY (DEEPGRAM_API_KEY optional)

# Run the agent (add --dry-run to log actions without clicking)
python agent.py --mode pcm --dry-run
python agent.py --mode pcm

# Reproduce benchmarks & sweeps
python test_live_latency.py --models gemini-3.1-flash-live-preview gemini-3.8-live gemini-4-live gemini-2.5-flash-native-audio-latest
python sweep.py
python benchmark.py
```
