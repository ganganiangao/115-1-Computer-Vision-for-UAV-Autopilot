"""非同步飛行除錯錄影與遙測記錄模組 (DebugRecorder)

用途：
- 將無人機渲染後的 HUD 畫面（左）與二值化遮罩 Mask（右）並排輸出成 .mp4 影片
- 同步將每一幀的狀態、RC 指令、高度、ToF、Yaw、誤差、參數寫成 .csv 檔
- 所有磁碟寫入都在背景執行緒進行，主控制迴圈不會因錄影掉幀或延遲
- 結束或按 ESC/Ctrl+C 時自動 flush 並安全釋放檔案，避免 mp4 損毀
"""

import atexit
import csv
import datetime
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np


class _TeeStream:
    """Thread-safe stream wrapper that mirrors writes to both console and log file."""
    def __init__(self, orig_stream, log_file, lock):
        self._orig = orig_stream
        self._log = log_file
        self._lock = lock
        self.encoding = getattr(orig_stream, "encoding", "utf-8")

    def write(self, data):
        if not data:
            return 0
        with self._lock:
            try:
                self._orig.write(data)
            except Exception:
                pass
            try:
                if not self._log.closed:
                    self._log.write(data)
                    if "\n" in data:
                        self._log.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        with self._lock:
            try:
                self._orig.flush()
            except Exception:
                pass
            try:
                if not self._log.closed:
                    self._log.flush()
            except Exception:
                pass

    def isatty(self):
        return getattr(self._orig, "isatty", lambda: False)()

    def __getattr__(self, name):
        return getattr(self._orig, name)


class DebugRecorder:
    def __init__(
        self,
        tag="lab11",
        out_dir=None,
        panel_w=640,
        panel_h=480,
        fps=25.0,
        max_queue=120,
        capture_terminal=True,
    ):
        base_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_logs")
        os.makedirs(base_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"run_{tag}_{ts}"

        self.panel_w = panel_w
        self.panel_h = panel_h
        self.out_w = panel_w * 2
        self.out_h = panel_h
        self.fps = fps

        self.video_path = os.path.join(base_dir, f"{stem}.mp4")
        self.csv_path = os.path.join(base_dir, f"{stem}.csv")
        self.log_path = os.path.join(base_dir, f"{stem}_terminal.log")

        # 同步擷取 stdout / stderr 到同時間戳記的 terminal.log
        self._log_lock = threading.Lock()
        self._log_file = None
        self._orig_stdout = None
        self._orig_stderr = None
        if capture_terminal:
            self._log_file = open(self.log_path, "w", encoding="utf-8", buffering=1)
            self._orig_stdout = sys.stdout
            self._orig_stderr = sys.stderr
            sys.stdout = _TeeStream(self._orig_stdout, self._log_file, self._log_lock)
            sys.stderr = _TeeStream(self._orig_stderr, self._log_file, self._log_lock)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (self.out_w, self.out_h))
        if not self._writer.isOpened():
            # 若環境缺少 mp4v 編碼器，自動備援改寫 avi (MJPG)
            self.video_path = os.path.join(base_dir, f"{stem}.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self._writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (self.out_w, self.out_h))

        self.enabled = self._writer.isOpened()
        self.start_time = time.time()
        self.frame_idx = 0
        self.dropped_frames = 0
        self._closed = False

        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_fields = [
            "frame_idx", "elapsed_s", "mode", "state", "status",
            "tracks_n", "ids_seen", "lr", "fb", "ud", "yaw",
            "height_cm", "tof_cm", "curr_yaw", "wall_yaw",
            "cross_err", "corr", "anchor_x", "anchor_y", "offset_px",
            "locked_fork", "thresh", "morph", "cruise_spd", "slow_spd",
            "offset_tol", "aruco_pad_pct",
        ]
        self._csv_writer.writerow(self._csv_fields)

        self._q = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        atexit.register(self.close)

        if self.enabled:
            print(f"[REC] 開始錄製除錯影片: {self.video_path}")
            print(f"[REC] 同步寫入遙測資料: {self.csv_path}")
        else:
            print("[REC][WARN] VideoWriter 初始化失敗，僅寫入 CSV 遙測資料！")
        if capture_terminal:
            print(f"[REC] 同步記錄終端機日誌: {self.log_path}")

    def _compose_frame(self, hud_bgr, mask_gray, frame_idx, elapsed_s):
        left = cv2.resize(hud_bgr, (self.panel_w, self.panel_h), interpolation=cv2.INTER_AREA)

        if mask_gray is None:
            right = np.zeros((self.panel_h, self.panel_w, 3), dtype=np.uint8)
        else:
            if mask_gray.ndim == 2:
                mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
            else:
                mask_bgr = mask_gray
            right = cv2.resize(mask_bgr, (self.panel_w, self.panel_h), interpolation=cv2.INTER_NEAREST)

        # 在右側 Mask 標題列標註同步幀號與時間，方便後續逐幀對照 CSV
        cv2.rectangle(right, (0, 0), (self.panel_w, 32), (25, 25, 25), -1)
        cv2.putText(
            right,
            f"MASK | F:{frame_idx:05d} | T:{elapsed_s:6.2f}s",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
        )
        # 在左側畫面右下角標示 REC 與同步幀號
        cv2.rectangle(left, (self.panel_w - 205, self.panel_h - 28), (self.panel_w, self.panel_h), (20, 20, 20), -1)
        cv2.circle(left, (self.panel_w - 190, self.panel_h - 14), 5, (0, 0, 255), -1)
        cv2.putText(
            left,
            f"REC F:{frame_idx:05d} {elapsed_s:5.1f}s",
            (self.panel_w - 178, self.panel_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1,
        )
        return np.hstack((left, right))

    def _worker_loop(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            hud_bgr, mask_gray, frame_idx, elapsed_s, row = item
            try:
                if self.enabled:
                    canvas = self._compose_frame(hud_bgr, mask_gray, frame_idx, elapsed_s)
                    self._writer.write(canvas)
                self._csv_writer.writerow(row)
                if frame_idx % 25 == 0:
                    self._csv_file.flush()
            except Exception as e:
                print(f"[REC][WARN] 寫入影格失敗: {e}")
            finally:
                self._q.task_done()

    def record(self, hud_bgr, mask_gray, telemetry: dict):
        """非阻塞提交一幀畫面與對應遙測字典。"""
        if self._closed:
            return
        self.frame_idx += 1
        elapsed_s = time.time() - self.start_time
        row = [
            self.frame_idx,
            f"{elapsed_s:.3f}",
            telemetry.get("mode", ""),
            telemetry.get("state", ""),
            telemetry.get("status", ""),
            telemetry.get("tracks_n", 0),
            telemetry.get("ids_seen", ""),
            telemetry.get("lr", 0),
            telemetry.get("fb", 0),
            telemetry.get("ud", 0),
            telemetry.get("yaw", 0),
            telemetry.get("height_cm", 0),
            telemetry.get("tof_cm", 0),
            telemetry.get("curr_yaw", 0),
            f"{telemetry.get('wall_yaw', 0.0):.1f}",
            f"{telemetry.get('cross_err', 0.0):.2f}",
            f"{telemetry.get('corr', 0.0):.2f}",
            telemetry.get("anchor_x", ""),
            telemetry.get("anchor_y", ""),
            telemetry.get("offset_px", ""),
            telemetry.get("locked_fork", ""),
            telemetry.get("thresh", ""),
            telemetry.get("morph", ""),
            telemetry.get("cruise_spd", ""),
            telemetry.get("slow_spd", ""),
            telemetry.get("offset_tol", ""),
            telemetry.get("aruco_pad_pct", ""),
        ]
        try:
            # 複製當下畫面避免主迴圈下一幀覆蓋內容
            hud_copy = hud_bgr.copy()
            mask_copy = mask_gray.copy() if mask_gray is not None else None
            self._q.put_nowait((hud_copy, mask_copy, self.frame_idx, elapsed_s, row))
        except queue.Full:
            self.dropped_frames += 1

    def close(self):
        """安全結束錄影並確保 .mp4 與 .csv 完整寫入磁碟。"""
        if self._closed:
            return
        self._closed = True
        try:
            # 清掉多餘的待處理項目若已排隊太長，確保關閉不卡住，但保留正常結束時的尾幀
            self._q.put(None, timeout=1.0)
        except Exception:
            pass
        self._thread.join(timeout=4.0)
        try:
            if self._writer is not None:
                self._writer.release()
        except Exception:
            pass
        try:
            if self._csv_file is not None:
                self._csv_file.flush()
                self._csv_file.close()
        except Exception:
            pass
        print("=" * 78)
        print(f"[REC] 錄製完成！共記錄 {self.frame_idx} 幀 (掉幀: {self.dropped_frames})")
        print(f"[REC] 影片檔: {self.video_path}")
        print(f"[REC] 遙測檔: {self.csv_path}")
        if self._log_file is not None:
            print(f"[REC] 終端機: {self.log_path}")
        print("=" * 78)

        # 還原 stdout/stderr 並關閉終端機 log 檔
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
            self._orig_stdout = None
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
            self._orig_stderr = None
        try:
            if self._log_file is not None and not self._log_file.closed:
                self._log_file.flush()
                self._log_file.close()
        except Exception:
            pass
