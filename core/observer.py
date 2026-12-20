import asyncio
import time
import cv2
import dxcam
import numpy as np
from core.state import FRAME_QUALITY, FRAME_WIDTH, AgentState


async def observe_loop(
    state: AgentState,
    target_fps: int = 30,
    diff_threshold: float = 2.5,
    width: int = FRAME_WIDTH,
    quality: int = FRAME_QUALITY,
):
    camera = dxcam.create(output_color="BGR")
    prev_thumb: np.ndarray | None = None
    interval = 1.0 / target_fps

    print(f"[Observer] Started {target_fps} FPS screen stream ({width}px JPEG q={quality}, diff>{diff_threshold}).")
    while state.running:
        t0 = time.perf_counter()
        frame = camera.grab()
        if frame is not None:
            t_cap = time.perf_counter()
            orig_h, orig_w = frame.shape[:2]

            # Diff gate on a 160x90 grayscale thumb (<0.5 ms) so idle screens skip JPEG encode/upload
            thumb = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            changed = prev_thumb is None or float(np.mean(cv2.absdiff(prev_thumb, thumb))) > diff_threshold

            if changed:
                prev_thumb = thumb
                scale = width / orig_w
                resized = cv2.resize(frame, (width, int(orig_h * scale)))
                ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
                t_enc = time.perf_counter()
                if ok:
                    state.update_frame(
                        raw_bgr=resized,
                        jpeg_bytes=buf.tobytes(),
                        orig_w=orig_w,
                        orig_h=orig_h,
                        capture_ms=(t_cap - t0) * 1000,
                        encode_ms=(t_enc - t_cap) * 1000,
                    )
            else:
                state.frames_skipped_idle += 1

        await asyncio.sleep(interval)
