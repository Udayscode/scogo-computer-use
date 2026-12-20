import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np

# 768px q=50 keeps taskbar icons legible at ~37 KB / ~3 ms encode (see sweep.py)
FRAME_WIDTH = 768
FRAME_QUALITY = 50


@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    raw_bgr: np.ndarray        # Resized BGR frame (768px wide) for staleness diff check
    jpeg_bytes: bytes          # Compressed JPEG payload ready for Live WebSocket
    width: int                 # Original screen width (e.g. 1920)
    height: int                # Original screen height (e.g. 1080)
    capture_ms: float = 0.0
    encode_ms: float = 0.0


@dataclass
class ActionCommand:
    action: str                # CLICK, DOUBLE_CLICK, TYPE, PRESS, SCROLL
    args: list[str]
    frame_id: int
    intent_version: int
    created_at: float = field(default_factory=time.perf_counter)
    capture_ms: float = 0.0
    encode_ms: float = 0.0
    stt_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    staleness_check_ms: float = 0.0
    exec_ms: float = 0.0


class AgentState:
    def __init__(self, input_mode: str = "pcm", stream_fps: float = 2.0):
        # Single-slot buffer drops intermediate frames between 30 FPS capture and 2 FPS upload
        self.latest_frame: Optional[FramePacket] = None
        self.frame_history: dict[int, np.ndarray] = {}
        self.frame_counter: int = 0
        self.last_pushed_frame_id: int = 0
        self.frame_available = asyncio.Event()

        self.input_mode: str = input_mode      # "pcm", "deepgram", or "text"
        self.stream_fps: float = stream_fps

        self.intent_text: str = ""
        self.intent_version: int = 0
        self.turn_started_at: float = 0.0
        self.last_stt_ms: float = 0.0
        self.is_speaking: bool = False
        self.in_flight_turn: bool = False

        self.state_changed = asyncio.Event()
        self.action_queue: asyncio.Queue[ActionCommand] = asyncio.Queue()
        self.audio_out_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=64)
        self.running: bool = True

        self.frames_captured: int = 0
        self.frames_skipped_idle: int = 0
        self.frames_pushed: int = 0
        self.stale_clicks_dropped: int = 0
        self.barge_ins: int = 0

    def update_frame(
        self,
        raw_bgr: np.ndarray,
        jpeg_bytes: bytes,
        orig_w: int,
        orig_h: int,
        capture_ms: float = 0.0,
        encode_ms: float = 0.0,
    ):
        self.frame_counter += 1
        self.frames_captured += 1
        pkt = FramePacket(
            frame_id=self.frame_counter,
            timestamp=time.perf_counter(),
            raw_bgr=raw_bgr,
            jpeg_bytes=jpeg_bytes,
            width=orig_w,
            height=orig_h,
            capture_ms=capture_ms,
            encode_ms=encode_ms,
        )
        self.latest_frame = pkt
        self.frame_history[pkt.frame_id] = raw_bgr

        if len(self.frame_history) > 20:
            oldest = min(self.frame_history.keys())
            del self.frame_history[oldest]

        self.frame_available.set()

    def update_intent(self, new_text: str, stt_ms: float = 0.0):
        cleaned = new_text.strip()
        if not cleaned:
            return
        self.intent_text = cleaned
        self.intent_version += 1
        self.turn_started_at = time.perf_counter()
        self.last_stt_ms = stt_ms
        self.flush_actions()
        self.state_changed.set()

    def trigger_barge_in(self):
        self.intent_version += 1
        self.barge_ins += 1
        self.flush_actions()

    def flush_actions(self):
        while not self.action_queue.empty():
            try:
                self.action_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def push_audio_chunk(self, pcm_bytes: Optional[bytes]):
        """Queue 16 kHz mono int16 PCM; None signals end of speech."""
        if self.audio_out_queue.full():
            try:
                self.audio_out_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.audio_out_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            pass

    def check_region_stale(
        self,
        frame_id: int,
        x: int,
        y: int,
        box_radius: int = 32,
        threshold: float = 18.0,
    ) -> tuple[bool, float]:
        """Return (is_stale, check_ms) if pixels near (x, y) changed since frame_id."""
        t0 = time.perf_counter()
        if self.latest_frame is None or frame_id not in self.frame_history:
            return False, (time.perf_counter() - t0) * 1000

        old_img = self.frame_history[frame_id]
        curr_img = self.latest_frame.raw_bgr
        h, w = curr_img.shape[:2]

        sx = int(x * (w / self.latest_frame.width))
        sy = int(y * (h / self.latest_frame.height))

        x1, x2 = max(0, sx - box_radius), min(w, sx + box_radius)
        y1, y2 = max(0, sy - box_radius), min(h, sy + box_radius)

        if x2 <= x1 or y2 <= y1:
            return False, (time.perf_counter() - t0) * 1000

        diff = cv2.absdiff(old_img[y1:y2, x1:x2], curr_img[y1:y2, x1:x2])
        is_stale = float(np.mean(diff)) > threshold
        return is_stale, (time.perf_counter() - t0) * 1000

    def is_region_stale(
        self,
        frame_id: int,
        x: int,
        y: int,
        box_radius: int = 32,
        threshold: float = 18.0,
    ) -> bool:
        stale, _ = self.check_region_stale(frame_id, x, y, box_radius=box_radius, threshold=threshold)
        return stale
