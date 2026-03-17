#!/usr/bin/env python3
import time
import json
from typing import Optional, List
from multiprocessing import shared_memory

import numpy as np
import cv2
from test_sot import  _360Tracker
from utils import  Bfov
REQ_SIZE = 4096
RESP_SIZE = 4096


def bfov_to_bbox_simple(bfov, W, H):
    """
    bfov: dict with clon, clat, fov_h, fov_v (degrees)
    W, H: image size
    return: [x1, y1, x2, y2]
    """
    clon = bfov["clon"]
    clat = bfov["clat"]
    fov_h = bfov["fov_h"]
    fov_v = bfov["fov_v"]

    # equirectangular projection
    cx = (clon + 180.0) / 360.0 * W
    cy = (90.0 - clat) / 180.0 * H

    bw = fov_h / 360.0 * W
    bh = fov_v / 180.0 * H

    x1 = int(cx - bw / 2)
    y1 = int(cy - bh / 2)
    x2 = int(cx + bw / 2)
    y2 = int(cy + bh / 2)

    # clamp
    x1 = max(0, min(W-1, x1))
    y1 = max(0, min(H-1, y1))
    x2 = max(x1+1, min(W, x2))
    y2 = max(y1+1, min(H, y2))

    return [x1, y1, x2, y2]
def now_ms() -> int:
    return int(time.time() * 1000)

def json_read(shm: shared_memory.SharedMemory, size: int) -> dict:
    raw = bytes(shm.buf[:size])
    s = raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
    if not s:
        return {}
    try:
        return json.loads(s)
    except Exception:
        return {}

def json_write(shm: shared_memory.SharedMemory, size: int, obj: dict):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(data) >= size:
        raise RuntimeError(f"JSON too large: {len(data)} >= {size}")
    shm.buf[:size] = b"\x00" * size
    shm.buf[:len(data)] = data

def clamp_bbox_xyxy(b, w, h) -> List[int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w))
    y2 = max(0, min(int(y2), h))
    if x2 <= x1: x2 = min(w, x1 + 1)
    if y2 <= y1: y2 = min(h, y1 + 1)
    return [x1, y1, x2, y2]

class MockTracker:
    """
    Replace this with real tracker wrapper.
    Keep interface:
      init(frame_bgr, roi_xyxy) -> (ok, bbox_xyxy)
      track(frame_bgr) -> (ok, bbox_xyxy)
    """
    def __init__(self):
        self.inited = False
        self.bbox = None
        self.t = 0

    def init(self, frame, roi):
        h, w = frame.shape[:2]
        self.bbox = clamp_bbox_xyxy(roi, w, h)
        self.inited = True
        self.t = 0
        return True, self.bbox

    def track(self, frame):
        if not self.inited or self.bbox is None:
            return False, None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bbox
        dx = 2 if (self.t % 20) < 10 else -2
        dy = 1 if (self.t % 30) < 15 else -1
        self.t += 1
        self.bbox = clamp_bbox_xyxy([x1 + dx, y1 + dy, x2 + dx, y2 + dy], w, h)
        return True, self.bbox

def main(req_name: str, resp_name: str, frame_name: str, frame_mb: int, sleep_ms: int):
    req_shm = shared_memory.SharedMemory(name=req_name, create=False)
    resp_shm = shared_memory.SharedMemory(name=resp_name, create=False)
    frame_shm = shared_memory.SharedMemory(name=frame_name, create=False)
    frame_cap = frame_mb * 1024 * 1024

    #tracker = MockTracker()
    tracker = _360Tracker()
    last_req_id = 0

    print(f"[SOT] attached req={req_name} resp={resp_name} frame={frame_name} cap={frame_cap}")
    try:
        while True:
            req = json_read(req_shm, REQ_SIZE)
            if not req:
                time.sleep(0.005)
                continue

            has_req = bool(req.get("has_req", False))
            req_id = int(req.get("req_id", 0))
            req_type = req.get("req_type", "")
            frame_len = int(req.get("frame_len", 0) or 0)
            roi = req.get("roi", None)

            if not has_req or req_id == 0 or req_id == last_req_id:
                time.sleep(0.001)
                continue

            # consume request: set has_req False quickly to avoid re-processing
            # (base is the only writer; we only touch has_req here)
            req["has_req"] = False
            json_write(req_shm, REQ_SIZE, req)

            # read frame bytes
            if frame_len <= 0 or frame_len > frame_cap:
                resp = {"resp_id": req_id, "resp_ok": False, "bbox": None,
                        "resp_ts": now_ms(), "error": f"bad frame_len={frame_len}"}
                json_write(resp_shm, RESP_SIZE, resp)
                last_req_id = req_id
                continue

            jpeg = bytes(frame_shm.buf[:frame_len])
            arr = np.frombuffer(jpeg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            ok = False
            bbox = None
            err = ""

            try:
                if frame is None:
                    raise RuntimeError("cv2.imdecode failed")

                if sleep_ms > 0:
                    time.sleep(sleep_ms / 1000.0)

                ok = True
                if req_type == "INIT":
                    print("initializing...")
                    if roi is None:
                        raise RuntimeError("INIT requires roi")
                    #ok, bbox = tracker.init(frame, roi)
                    tracker.init_first_frame_bbox(frame, roi)
                    bbox = roi
                elif req_type == "TRACK":
                    print("tracking...")
                    #ok, bbox = tracker.track(frame)
                    _,_,_,bfov = tracker.track_step(frame)
                    bbox = bfov_to_bbox_simple(bfov.todict(),frame.shape[1],frame.shape[0])
                else:
                    raise RuntimeError(f"unknown req_type={req_type}")

            except Exception as e:
                ok = False
                bbox = None
                err = str(e)

            resp = {"resp_id": req_id, "resp_ok": bool(ok), "bbox": bbox, "resp_ts": now_ms(), "error": err}
            json_write(resp_shm, RESP_SIZE, resp)

            # debug print
            print("sot resp", req_id, req_type, bool(ok), bbox)

            last_req_id = req_id

    finally:
        req_shm.close()
        resp_shm.close()
        frame_shm.close()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--req", default="trk_req_v2")
    ap.add_argument("--resp", default="trk_resp_v2")
    ap.add_argument("--frame", default="trk_frame_v2")
    ap.add_argument("--frame_mb", type=int, default=8)
    ap.add_argument("--sleep_ms", type=int, default=20)
    args = ap.parse_args()

    main(args.req, args.resp, args.frame, args.frame_mb, args.sleep_ms)
