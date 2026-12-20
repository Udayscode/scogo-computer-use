import time
import cv2
import dxcam
import pyautogui
from google import genai
from google.genai import types

REST_MODEL_ID = "gemini-3.5-flash-lite"

REST_SYSTEM_PROMPT = """You are a real-time Windows computer-use agent.
Screen coordinates are normalized to a 1000x1000 grid (0,0 is top-left, 1000,1000 is bottom-right).
Output ONLY executable commands, one per line. NO explanations, NO markdown.
If the requested action is already completed on screen, output ONLY: DONE

Allowed commands:
CLICK x y
DOUBLE_CLICK x y
TYPE text
PRESS key_name
SCROLL amount
DONE
"""


def run_sequential_step(
    client: genai.Client,
    camera,
    instruction: str,
    dry_run: bool = False,
) -> dict:
    """Sequential baseline: blocking PNG capture -> blocking REST call -> pyautogui (PAUSE=0.1)."""
    t0 = time.perf_counter()

    frame = None
    while frame is None:
        frame = camera.grab()
    t_cap = time.perf_counter()

    orig_h, orig_w = frame.shape[:2]
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("PNG encode failed")
    t_enc = time.perf_counter()

    resp = client.models.generate_content(
        model=REST_MODEL_ID,
        contents=[
            types.Part.from_bytes(data=buf.tobytes(), mime_type="image/png"),
            f"User instruction: {instruction}",
        ],
        config=types.GenerateContentConfig(
            system_instruction=REST_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=64,
        ),
    )
    t_llm = time.perf_counter()

    pyautogui.PAUSE = 0.1
    lines = [ln.strip() for ln in (resp.text or "").strip().splitlines() if ln.strip()]
    first_cmd = lines[0] if lines else ""
    parts = first_cmd.split(" ", 1)
    action = parts[0].upper() if parts else "NONE"

    if action == "CLICK" and len(parts) > 1 and not dry_run:
        coords = parts[1].split()
        x = int(float(coords[0]) / 1000.0 * orig_w)
        y = int(float(coords[1]) / 1000.0 * orig_h)
        pyautogui.click(x, y)
    elif action == "CLICK" and dry_run:
        # Simulate default pyautogui.PAUSE overhead without hijacking user desktop
        time.sleep(0.1)
    t_exec = time.perf_counter()

    return {
        "capture_ms": (t_cap - t0) * 1000,
        "encode_ms": (t_enc - t_cap) * 1000,
        "stt_ms": 0.0,
        "ttft_ms": (t_llm - t_enc) * 1000,
        "decode_ms": 0.0,
        "staleness_check_ms": 0.0,
        "exec_ms": (t_exec - t_llm) * 1000,
        "total_ms": (t_exec - t0) * 1000,
        "cmd": " | ".join(lines),
        "actions": len(lines),
    }


if __name__ == "__main__":
    client = genai.Client()
    camera = dxcam.create(output_color="BGR")
    res = run_sequential_step(client, camera, "click the search bar", dry_run=True)
    print(f"[Baseline] {res}")
