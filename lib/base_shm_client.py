#!/usr/bin/env python3
import time
import json
import threading
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np

import rospy
from sensor_msgs.msg import CompressedImage

from multiprocessing import shared_memory

REQ_SIZE = 4096
RESP_SIZE = 4096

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

@dataclass
class DragState:
    dragging: bool = False
    x0: int = 0
    y0: int = 0
    x1: int = 0
    y1: int = 0

class BaseClientV2:
    """
    req_shm: base -> sot (base only write)
    resp_shm: sot -> base (base only read)
    frame_shm: base write JPEG bytes, sot read bytes
    """
    def __init__(self, req_name: str, resp_name: str, frame_name: str, frame_mb: int = 8, timeout_ms: int = 800):
        self.req_name = req_name
        self.resp_name = resp_name
        self.frame_name = frame_name
        self.frame_cap = frame_mb * 1024 * 1024
        self.timeout_ms = timeout_ms

        # owners: base creates + unlinks
        self.req_owner = False
        self.resp_owner = False
        self.frame_owner = False

        # create/attach shm
        self.req_shm = self._create_or_attach(req_name, REQ_SIZE, "req")
        self.resp_shm = self._create_or_attach(resp_name, RESP_SIZE, "resp")
        self.frame_shm = self._create_or_attach(frame_name, self.frame_cap, "frame")

        # initialize req/resp content (safe even if existed)
        init_req = {"req_id": 0, "req_type": "", "frame_len": 0, "roi": None, "has_req": False, "req_ts": 0}
        init_resp = {"resp_id": 0, "resp_ok": False, "bbox": None, "resp_ts": 0, "error": ""}
        json_write(self.req_shm, REQ_SIZE, init_req)
        json_write(self.resp_shm, RESP_SIZE, init_resp)

        # ROS frame cache
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_stamp: int = 0
        self._pending_jpeg: Optional[bytes] = None

        # UI + state machine
        self.window = "base_ui_v2"
        self.drag = DragState()
        self.user_roi: Optional[List[int]] = None

        self.req_id = 0
        self.init_done = False
        self.last_bbox: Optional[List[int]] = None

        self.inflight_req_id: Optional[int] = None
        self.inflight_type: Optional[str] = None
        self.inflight_send_ts: int = 0

    def _create_or_attach(self, name: str, size: int, kind: str) -> shared_memory.SharedMemory:
        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            if kind == "req": self.req_owner = True
            if kind == "resp": self.resp_owner = True
            if kind == "frame": self.frame_owner = True
            return shm
        except FileExistsError:
            return shared_memory.SharedMemory(name=name, create=False)

    def close(self):
        try:
            self.req_shm.close()
            self.resp_shm.close()
            self.frame_shm.close()
        finally:
            # base is the "owner of lifecycle" in this demo
            for (owner, shm, name) in [
                (self.req_owner, self.req_shm, self.req_name),
                (self.resp_owner, self.resp_shm, self.resp_name),
                (self.frame_owner, self.frame_shm, self.frame_name),
            ]:
                if owner:
                    try:
                        shm.unlink()
                    except Exception:
                        pass

    # ---------- ROS ----------
    def ros_cb(self, msg: CompressedImage):
        b = bytes(msg.data)
        with self._lock:
            self._latest_jpeg = b
            self._latest_stamp = now_ms()

    # ---------- UI ----------
    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag.dragging = True
            self.drag.x0, self.drag.y0 = x, y
            self.drag.x1, self.drag.y1 = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.drag.dragging:
            self.drag.x1, self.drag.y1 = x, y
        elif event == cv2.EVENT_LBUTTONUP and self.drag.dragging:
            self.drag.dragging = False
            self.drag.x1, self.drag.y1 = x, y

            x1 = min(self.drag.x0, self.drag.x1)
            y1 = min(self.drag.y0, self.drag.y1)
            x2 = max(self.drag.x0, self.drag.x1)
            y2 = max(self.drag.y0, self.drag.y1)
            self.user_roi = [x1, y1, x2, y2]

            # new roi => restart INIT phase
            self.init_done = False
            self.last_bbox = None
            self._pending_jpeg = None
            self._clear_inflight()

    def _clear_inflight(self):
        self.inflight_req_id = None
        self.inflight_type = None
        self.inflight_send_ts = 0

    # ---------- Request/Response ----------
    def _send_request(self, req_type: str, roi: Optional[List[int]], jpeg_bytes: bytes) -> bool:
        # base-side guard: only one inflight at a time
        if self.inflight_req_id is not None:
            return False

        self.req_id += 1
        rid = self.req_id

        # write frame bytes
        if len(jpeg_bytes) > self.frame_cap:
            raise RuntimeError(f"JPEG too large: {len(jpeg_bytes)} > cap {self.frame_cap}")
        self.frame_shm.buf[:len(jpeg_bytes)] = jpeg_bytes

        # write req_shm (base only write)
        req = {
            "req_id": rid,
            "req_type": req_type,
            "frame_len": len(jpeg_bytes),
            "roi": roi,
            "has_req": True,
            "req_ts": now_ms(),
        }
        json_write(self.req_shm, REQ_SIZE, req)

        # record inflight locally
        self.inflight_req_id = rid
        self.inflight_type = req_type
        self.inflight_send_ts = req["req_ts"]
        return True

    def _poll_response(self):
        # base only reads resp_shm
        if self.inflight_req_id is None:
            return

        resp = json_read(self.resp_shm, RESP_SIZE)
        if not resp:
            return

        resp_id = int(resp.get("resp_id", 0))
        if resp_id != self.inflight_req_id:
            return  # unrelated/old

        ok = bool(resp.get("resp_ok", False))
        bbox = resp.get("bbox", None)

        if bbox is not None:
            self.last_bbox = [int(v) for v in bbox]

        if self.inflight_type == "INIT":
            self.init_done = ok

        # clear inflight (request completed)
        self._clear_inflight()

    def _timeout_recover(self):
        if self.inflight_req_id is None:
            return
        if now_ms() - self.inflight_send_ts > self.timeout_ms:
            # Recover: abandon inflight; do not auto-reset ROI
            # Next loop will re-send INIT if init_done False, or TRACK if already init_done.
            print(f"[BASE] timeout inflight req_id={self.inflight_req_id} type={self.inflight_type}, recover")
            self._clear_inflight()

    # ---------- Main loop ----------
    def run(self, topic: str):
        rospy.init_node("base_shm_client_v2", anonymous=True)
        rospy.Subscriber(topic, CompressedImage, self.ros_cb, queue_size=1, buff_size=2**24)

        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self._mouse_cb)

        print(f"[BASE] listening: {topic}")
        print(f"[BASE] shm req={self.req_name} resp={self.resp_name} frame={self.frame_name} cap={self.frame_cap} bytes")

        last_frame = None
        last_wh: Tuple[int, int] = (0, 0)

        while not rospy.is_shutdown():
            # ----- read latest jpeg -----
            with self._lock:
                jpeg = self._latest_jpeg

            if jpeg is not None:
                # decode for display (non-blocking request path)
                arr = np.frombuffer(jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    last_frame = frame
                    h, w = frame.shape[:2]
                    last_wh = (w, h)

                    # pending policy: if inflight, just keep newest pending
                    if self.inflight_req_id is not None:
                        with self._lock:
                            self._pending_jpeg = jpeg
                    else:
                        # choose to send: prefer pending (latest) if exists
                        with self._lock:
                            if self._pending_jpeg is not None:
                                jpeg_to_send = self._pending_jpeg
                                self._pending_jpeg = None
                            else:
                                jpeg_to_send = jpeg

                        # request policy
                        if self.user_roi is not None and not self.init_done:
                            roi = clamp_bbox_xyxy(self.user_roi, w, h)
                            self._send_request("INIT", roi, jpeg_to_send)
                        elif self.init_done:
                            self._send_request("TRACK", None, jpeg_to_send)

            # ----- poll response / timeout -----
            self._poll_response()
            self._timeout_recover()

            # ----- render -----
            if last_frame is None:
                cv2.waitKey(1)
                continue

            disp = last_frame.copy()
            w, h = last_wh

            # dragging ROI (red)
            if self.drag.dragging:
                x1 = min(self.drag.x0, self.drag.x1)
                y1 = min(self.drag.y0, self.drag.y1)
                x2 = max(self.drag.x0, self.drag.x1)
                y2 = max(self.drag.y0, self.drag.y1)
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # selected ROI / status
            if self.user_roi is not None and not self.init_done:
                roi = clamp_bbox_xyxy(self.user_roi, w, h)
                cv2.rectangle(disp, (roi[0], roi[1]), (roi[2], roi[3]), (0, 0, 255), 2)
                cv2.putText(disp, "INIT pending...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            elif self.init_done and self.last_bbox is not None:
                bb = clamp_bbox_xyxy(self.last_bbox, w, h)
                cv2.rectangle(disp, (bb[0], bb[1]), (bb[2], bb[3]), (0, 255, 0), 2)
                cv2.putText(disp, "TRACK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            elif self.init_done and self.user_roi is not None and self.last_bbox is None:
                roi = clamp_bbox_xyxy(self.user_roi, w, h)
                cv2.rectangle(disp, (roi[0], roi[1]), (roi[2], roi[3]), (0, 255, 0), 2)
                cv2.putText(disp, "INIT ok", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # show inflight indicator
            if self.inflight_req_id is not None:
                cv2.putText(disp, f"inflight {self.inflight_type} #{self.inflight_req_id}",
                            (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow(self.window, disp)
            k = cv2.waitKey(1) & 0xFF
            if k == 27 or k == ord('q'):
                break
            if k == ord('r'):
                # reset state (do NOT write resp_shm; do NOT unlink here)
                self.user_roi = None
                self.init_done = False
                self.last_bbox = None
                with self._lock:
                    self._pending_jpeg = None
                self._clear_inflight()
                # clear req slot to avoid stale has_req
                req = {"req_id": self.req_id, "req_type": "", "frame_len": 0, "roi": None, "has_req": False, "req_ts": now_ms()}
                json_write(self.req_shm, REQ_SIZE, req)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/concat_undistort_node/image_compressed/compressed")
    ap.add_argument("--req", default="trk_req_v2")
    ap.add_argument("--resp", default="trk_resp_v2")
    ap.add_argument("--frame", default="trk_frame_v2")
    ap.add_argument("--frame_mb", type=int, default=8)
    ap.add_argument("--timeout_ms", type=int, default=8000)
    args = ap.parse_args()

    cli = BaseClientV2(req_name=args.req, resp_name=args.resp, frame_name=args.frame,
                       frame_mb=args.frame_mb, timeout_ms=args.timeout_ms)
    try:
        cli.run(args.topic)
    finally:
        cli.close()
