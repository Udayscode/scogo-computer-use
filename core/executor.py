import asyncio
import time
from core import win_input
from core.state import ActionCommand, AgentState


async def execute_loop(state: AgentState, dry_run: bool = False):
    print(f"[Executor] Ready (Win32 SendInput, dry_run={dry_run}).")
    while state.running:
        cmd: ActionCommand = await state.action_queue.get()

        if cmd.intent_version != state.intent_version:
            print(f"[Executor] DROPPED {cmd.action} (stale intent v{cmd.intent_version} != v{state.intent_version})")
            continue

        frame = state.latest_frame
        if frame is None:
            continue

        if cmd.action in ("CLICK", "DOUBLE_CLICK") and len(cmd.args) >= 2:
            x = int(float(cmd.args[0]) / 1000.0 * frame.width)
            y = int(float(cmd.args[1]) / 1000.0 * frame.height)

            is_stale, stale_ms = state.check_region_stale(cmd.frame_id, x, y)
            cmd.staleness_check_ms = stale_ms
            if is_stale:
                state.stale_clicks_dropped += 1
                print(
                    f"[Executor] DROPPED STALE CLICK at ({x}, {y}) — UI changed since "
                    f"frame #{cmd.frame_id} (check={stale_ms:.2f} ms)"
                )
                continue

            t_exec = time.perf_counter()
            if not dry_run:
                if cmd.action == "CLICK":
                    win_input.click(x, y, frame.width, frame.height)
                else:
                    win_input.double_click(x, y, frame.width, frame.height)
            cmd.exec_ms = (time.perf_counter() - t_exec) * 1000
            total_ms = (time.perf_counter() - cmd.created_at) * 1000
            print(
                f"[Executor] {cmd.action} ({x}, {y}) | "
                f"TTFA={cmd.ttft_ms:.1f}ms | stale={stale_ms:.2f}ms | "
                f"exec={cmd.exec_ms:.2f}ms | E2E={total_ms:.1f}ms"
            )

        elif cmd.action == "TYPE" and cmd.args:
            t_exec = time.perf_counter()
            if not dry_run:
                win_input.type_text(cmd.args[0])
            cmd.exec_ms = (time.perf_counter() - t_exec) * 1000
            total_ms = (time.perf_counter() - cmd.created_at) * 1000
            print(f"[Executor] TYPE '{cmd.args[0]}' | exec={cmd.exec_ms:.2f}ms | E2E={total_ms:.1f}ms")

        elif cmd.action == "PRESS" and cmd.args:
            t_exec = time.perf_counter()
            if not dry_run:
                win_input.press_key(cmd.args[0])
            cmd.exec_ms = (time.perf_counter() - t_exec) * 1000
            total_ms = (time.perf_counter() - cmd.created_at) * 1000
            print(f"[Executor] PRESS '{cmd.args[0]}' | exec={cmd.exec_ms:.2f}ms | E2E={total_ms:.1f}ms")

        elif cmd.action == "SCROLL" and cmd.args:
            t_exec = time.perf_counter()
            if not dry_run:
                win_input.scroll(int(float(cmd.args[0])))
            cmd.exec_ms = (time.perf_counter() - t_exec) * 1000
            total_ms = (time.perf_counter() - cmd.created_at) * 1000
            print(f"[Executor] SCROLL {cmd.args[0]} | exec={cmd.exec_ms:.2f}ms | E2E={total_ms:.1f}ms")
