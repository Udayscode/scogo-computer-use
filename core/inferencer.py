import asyncio
import time
from typing import Any

from google import genai
from google.genai import types

from core.state import ActionCommand, AgentState

MODEL_ID = "gemini-4-live"

SYSTEM_PROMPT = (
    "You are a real-time Windows UI agent. "
    "Screen coordinates are normalized 0-1000 (0,0 top-left, 1000,1000 bottom-right). "
    "Immediately invoke the minimal tool call(s) to fulfill the user command. "
    "For multi-step commands (e.g., click search bar then type then press enter), emit tool calls in order. "
    "Do not speak or explain."
)

# Short tool names minimize output tokens so TTFT ~= TTFA
LIVE_TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="c",
                description="Left click at normalized (x, y) 0-1000 coords.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "x": types.Schema(type=types.Type.INTEGER),
                        "y": types.Schema(type=types.Type.INTEGER),
                    },
                    required=["x", "y"],
                ),
            ),
            types.FunctionDeclaration(
                name="dc",
                description="Double click at normalized (x, y) 0-1000 coords.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "x": types.Schema(type=types.Type.INTEGER),
                        "y": types.Schema(type=types.Type.INTEGER),
                    },
                    required=["x", "y"],
                ),
            ),
            types.FunctionDeclaration(
                name="t",
                description="Type text into the focused field.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"text": types.Schema(type=types.Type.STRING)},
                    required=["text"],
                ),
            ),
            types.FunctionDeclaration(
                name="p",
                description="Press key or combo (e.g. enter, esc, tab, ctrl+l).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"key": types.Schema(type=types.Type.STRING)},
                    required=["key"],
                ),
            ),
            types.FunctionDeclaration(
                name="s",
                description="Scroll mouse wheel (positive=up, negative=down).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"amount": types.Schema(type=types.Type.INTEGER)},
                    required=["amount"],
                ),
            ),
        ]
    )
]


def _fc_to_command(
    fc_name: str,
    fc_args: dict[str, Any],
    frame_id: int,
    intent_version: int,
    t_turn_start: float,
    ttft_ms: float,
    stt_ms: float,
    capture_ms: float,
    encode_ms: float,
) -> ActionCommand | None:
    if fc_name == "c" and "x" in fc_args and "y" in fc_args:
        return ActionCommand(
            action="CLICK",
            args=[str(fc_args["x"]), str(fc_args["y"])],
            frame_id=frame_id,
            intent_version=intent_version,
            created_at=t_turn_start,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
            stt_ms=stt_ms,
            ttft_ms=ttft_ms,
        )
    if fc_name == "dc" and "x" in fc_args and "y" in fc_args:
        return ActionCommand(
            action="DOUBLE_CLICK",
            args=[str(fc_args["x"]), str(fc_args["y"])],
            frame_id=frame_id,
            intent_version=intent_version,
            created_at=t_turn_start,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
            stt_ms=stt_ms,
            ttft_ms=ttft_ms,
        )
    if fc_name == "t" and "text" in fc_args:
        return ActionCommand(
            action="TYPE",
            args=[str(fc_args["text"])],
            frame_id=frame_id,
            intent_version=intent_version,
            created_at=t_turn_start,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
            stt_ms=stt_ms,
            ttft_ms=ttft_ms,
        )
    if fc_name == "p" and "key" in fc_args:
        return ActionCommand(
            action="PRESS",
            args=[str(fc_args["key"])],
            frame_id=frame_id,
            intent_version=intent_version,
            created_at=t_turn_start,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
            stt_ms=stt_ms,
            ttft_ms=ttft_ms,
        )
    if fc_name == "s" and "amount" in fc_args:
        return ActionCommand(
            action="SCROLL",
            args=[str(fc_args["amount"])],
            frame_id=frame_id,
            intent_version=intent_version,
            created_at=t_turn_start,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
            stt_ms=stt_ms,
            ttft_ms=ttft_ms,
        )
    return None


def build_live_config() -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=types.Content(parts=[types.Part.from_text(text=SYSTEM_PROMPT)]),
        tools=LIVE_TOOLS,
        temperature=0.0,
    )


async def _frame_pusher(session, state: AgentState):
    min_interval = 1.0 / max(state.stream_fps, 0.2)
    last_push_time = 0.0

    while state.running:
        await state.frame_available.wait()
        state.frame_available.clear()

        pkt = state.latest_frame
        if pkt is None or pkt.frame_id <= state.last_pushed_frame_id:
            continue

        elapsed = time.perf_counter() - last_push_time
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
            pkt = state.latest_frame
            if pkt is None or pkt.frame_id <= state.last_pushed_frame_id:
                continue

        t0 = time.perf_counter()
        await session.send_realtime_input(
            video=types.Blob(data=pkt.jpeg_bytes, mime_type="image/jpeg")
        )
        push_ms = (time.perf_counter() - t0) * 1000
        state.last_pushed_frame_id = pkt.frame_id
        state.frames_pushed += 1
        last_push_time = time.perf_counter()
        if state.frames_pushed == 1:
            print(f"[Infer] Initial frame #{pkt.frame_id} prefilled ({len(pkt.jpeg_bytes)/1024:.1f} KB, push={push_ms:.1f} ms)")


async def _input_sender(session, state: AgentState):
    if state.input_mode == "pcm":
        while state.running:
            chunk = await state.audio_out_queue.get()
            if chunk is None:
                state.turn_started_at = time.perf_counter()
                state.in_flight_turn = True
                await session.send_realtime_input(audio_stream_end=True)
            else:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )
    else:
        last_sent_version = -1
        while state.running:
            await state.state_changed.wait()
            state.state_changed.clear()
            text = state.intent_text.strip()
            if not text or state.intent_version == last_sent_version:
                continue
            last_sent_version = state.intent_version
            state.turn_started_at = time.perf_counter()
            state.in_flight_turn = True
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
                turn_complete=True,
            )


async def _response_receiver(session, state: AgentState):
    while state.running:
        turn_first_action_ms: float | None = None
        async for resp in session.receive():
            if not state.running:
                return

            sc = resp.server_content
            if sc and sc.interrupted:
                print("[Infer] Server signaled barge-in / interrupted.")
                state.trigger_barge_in()
                state.in_flight_turn = False
                continue

            if resp.tool_call and resp.tool_call.function_calls:
                now = time.perf_counter()
                t_start = state.turn_started_at or now
                elapsed_ms = (now - t_start) * 1000
                if turn_first_action_ms is None:
                    turn_first_action_ms = elapsed_ms

                pkt = state.latest_frame
                ref_frame_id = state.last_pushed_frame_id or (pkt.frame_id if pkt else 0)
                cap_ms = pkt.capture_ms if pkt else 0.0
                enc_ms = pkt.encode_ms if pkt else 0.0
                version = state.intent_version

                acks: list[types.FunctionResponse] = []
                for fc in resp.tool_call.function_calls:
                    args = dict(fc.args or {})
                    cmd = _fc_to_command(
                        fc.name,
                        args,
                        frame_id=ref_frame_id,
                        intent_version=version,
                        t_turn_start=t_start,
                        ttft_ms=turn_first_action_ms,
                        stt_ms=state.last_stt_ms,
                        capture_ms=cap_ms,
                        encode_ms=enc_ms,
                    )
                    if cmd is not None:
                        cmd.decode_ms = max(0.0, elapsed_ms - turn_first_action_ms)
                        state.action_queue.put_nowait(cmd)
                        print(f"[Infer] Tool {fc.name}({args}) -> {cmd.action} | TTFA={turn_first_action_ms:.1f} ms")
                    acks.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response={"ok": 1},
                            # SILENT suppresses post-click audio replies so turn drain stays ~1 ms
                            scheduling=types.FunctionResponseScheduling.SILENT,
                        )
                    )

                if acks:
                    await session.send_tool_response(function_responses=acks)

            if sc and sc.turn_complete:
                state.in_flight_turn = False
                break


async def infer_loop(state: AgentState):
    client = genai.Client(http_options={"api_version": "v1alpha"})
    config = build_live_config()

    while state.running:
        t_conn = time.perf_counter()
        try:
            async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
                conn_ms = (time.perf_counter() - t_conn) * 1000
                print(
                    f"[Infer] Connected to {MODEL_ID} Live WebSocket in {conn_ms:.0f} ms "
                    f"(mode={state.input_mode}, stream_fps={state.stream_fps})."
                )
                state.last_pushed_frame_id = 0
                if state.latest_frame is not None:
                    state.frame_available.set()

                await asyncio.gather(
                    _frame_pusher(session, state),
                    _input_sender(session, state),
                    _response_receiver(session, state),
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not state.running:
                break
            print(f"[Infer] Live session error ({type(e).__name__}: {e}) — reconnecting in 1s...")
            await asyncio.sleep(1.0)
