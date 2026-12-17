"""非同步 Final 飛行除錯錄影、遙測 CSV、終端機 Log 與 fix.md 生成模組。

輸出目錄規範：
- 一律建立於 results/YYYY-MM-DD-HHMM_<exp_name>/（時間取自第一個輸出檔產生的當下，等同 date +%F-%H%M）
- 每次實驗資料夾至少包含：
  1. <stem>.mp4          （左：HUD + 偵測框 + 骨架；右：Binary Mask 或階段狀態面板）
  2. <stem>.csv          （逐幀完整遙測）
  3. <stem>_terminal.log （同步擷取 stdout / stderr）
  4. fix.md              （自動產生本次實驗摘要與問題分析模板，供賽後補完除錯）
"""

import atexit
import csv
import datetime
import os
import queue
import re
import sys
import threading
import time

import cv2
import numpy as np

try:
    from . import config as cfg
except ImportError:
    import config as cfg


class _TeeStream:
    """Thread-safe stream wrapper mirroring console output to terminal log file."""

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


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return clean or "final_run"


class FinalDebugRecorder:
    def __init__(
        self,
        exp_name: str = "final_v1",
        results_root: str = cfg.RESULTS_ROOT,
        panel_w: int = 640,
        panel_h: int = 480,
        fps: float = 25.0,
        max_queue: int = 120,
        capture_terminal: bool = True,
    ):
        os.makedirs(results_root, exist_ok=True)
        now_dt = datetime.datetime.now()
        folder_ts = now_dt.strftime("%Y-%m-%d-%H%M")
        file_ts = now_dt.strftime("%Y%m%d_%H%M%S")
        safe_exp = _sanitize_name(exp_name)

        # 建立 results/YYYY-MM-DD-HHMM_<exp_name>（同分鐘重跑自動加序號避免覆蓋）
        exp_dir = os.path.join(results_root, f"{folder_ts}_{safe_exp}")
        if os.path.exists(exp_dir):
            idx = 2
            while os.path.exists(f"{exp_dir}_{idx}"):
                idx += 1
            exp_dir = f"{exp_dir}_{idx}"
        os.makedirs(exp_dir, exist_ok=True)

        self.exp_name = safe_exp
        self.exp_dir = exp_dir
        self.created_at = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        stem = f"run_{safe_exp}_{file_ts}"

        self.panel_w = panel_w
        self.panel_h = panel_h
        self.out_w = panel_w * 2
        self.out_h = panel_h
        self.fps = fps

        self.video_path = os.path.join(exp_dir, f"{stem}.mp4")
        self.csv_path = os.path.join(exp_dir, f"{stem}.csv")
        self.log_path = os.path.join(exp_dir, f"{stem}_terminal.log")
        self.fix_md_path = os.path.join(exp_dir, "fix.md")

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
            self.video_path = os.path.join(exp_dir, f"{stem}.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self._writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (self.out_w, self.out_h))

        self.enabled = self._writer.isOpened()
        self.start_time = time.time()
        self.frame_idx = 0
        self.dropped_frames = 0
        self._closed = False

        # 記錄狀態切換摘要與手動介入事件，關閉時寫進實驗資料夾的 fix.md
        self._state_transitions = []
        self._last_recorded_state = None
        self._last_wall_route = ""
        self._last_s4_doll = ""
        self.manual_events = []

        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_fields = [
            "frame_idx", "elapsed_s", "mode", "stage", "state", "status",
            "wall_route", "stage4_doll", "face_dist_cm", "doll_top", "doll_conf",
            "tracks_n", "ids_seen", "lr", "fb", "ud", "yaw",
            "height_cm", "tof_cm", "curr_yaw", "wall_yaw",
            "cross_err", "corr", "anchor_x", "anchor_y", "offset_px",
            "locked_fork", "line_w", "ref_line_w",
            "thresh", "morph", "cruise_spd", "slow_spd", "offset_tol", "aruco_pad_pct",
            "key", "rc_src", "sent_lr", "sent_fb", "sent_ud", "sent_yaw",
        ]
        self._csv_writer.writerow(self._csv_fields)

        self._q = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        atexit.register(self.close)

        print(f"[REC] 實驗資料夾: {self.exp_dir}")
        if self.enabled:
            print(f"[REC] 錄製影片檔: {self.video_path}")
        else:
            print("[REC][WARN] VideoWriter 初始化失敗，僅寫入 CSV 與 terminal log！")
        print(f"[REC] 寫入遙測檔: {self.csv_path}")
        if capture_terminal:
            print(f"[REC] 終端機日誌: {self.log_path}")

    def _compose_frame(self, hud_bgr, right_panel, frame_idx, elapsed_s, right_title="AUX"):
        left = cv2.resize(hud_bgr, (self.panel_w, self.panel_h), interpolation=cv2.INTER_AREA)

        if right_panel is None:
            right = np.zeros((self.panel_h, self.panel_w, 3), dtype=np.uint8)
        else:
            if right_panel.ndim == 2:
                right_bgr = cv2.cvtColor(right_panel, cv2.COLOR_GRAY2BGR)
            else:
                right_bgr = right_panel
            interp = cv2.INTER_NEAREST if right_panel.ndim == 2 else cv2.INTER_AREA
            right = cv2.resize(right_bgr, (self.panel_w, self.panel_h), interpolation=interp)

        cv2.rectangle(right, (0, 0), (self.panel_w, 32), (25, 25, 25), -1)
        cv2.putText(
            right,
            f"{right_title} | F:{frame_idx:05d} | T:{elapsed_s:6.2f}s",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2,
        )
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
            hud_bgr, right_panel, right_title, frame_idx, elapsed_s, row = item
            try:
                if self.enabled:
                    canvas = self._compose_frame(hud_bgr, right_panel, frame_idx, elapsed_s, right_title)
                    self._writer.write(canvas)
                self._csv_writer.writerow(row)
                if frame_idx % 25 == 0:
                    self._csv_file.flush()
            except Exception as e:
                print(f"[REC][WARN] 寫入影格失敗: {e}")
            finally:
                self._q.task_done()

    def record(self, hud_bgr, right_panel, telemetry: dict, right_title: str = "MASK"):
        if self._closed:
            return
        self.frame_idx += 1
        elapsed_s = time.time() - self.start_time

        state_val = telemetry.get("state", "")
        if state_val != self._last_recorded_state:
            self._state_transitions.append(
                (self.frame_idx, elapsed_s, telemetry.get("mode", ""), state_val, telemetry.get("status", ""))
            )
            self._last_recorded_state = state_val
        if telemetry.get("wall_route"):
            self._last_wall_route = telemetry["wall_route"]
        if telemetry.get("stage4_doll"):
            self._last_s4_doll = telemetry["stage4_doll"]

        row = [
            self.frame_idx,
            f"{elapsed_s:.3f}",
            telemetry.get("mode", ""),
            telemetry.get("stage", ""),
            state_val,
            telemetry.get("status", ""),
            telemetry.get("wall_route", ""),
            telemetry.get("stage4_doll", ""),
            telemetry.get("face_dist_cm", ""),
            telemetry.get("doll_top", ""),
            telemetry.get("doll_conf", ""),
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
            telemetry.get("line_w", ""),
            telemetry.get("ref_line_w", ""),
            telemetry.get("thresh", ""),
            telemetry.get("morph", ""),
            telemetry.get("cruise_spd", ""),
            telemetry.get("slow_spd", ""),
            telemetry.get("offset_tol", ""),
            telemetry.get("aruco_pad_pct", ""),
            telemetry.get("key", ""),
            telemetry.get("rc_src", ""),
            telemetry.get("sent_lr", 0),
            telemetry.get("sent_fb", 0),
            telemetry.get("sent_ud", 0),
            telemetry.get("sent_yaw", 0),
        ]
        try:
            hud_copy = hud_bgr.copy()
            panel_copy = right_panel.copy() if right_panel is not None else None
            self._q.put_nowait((hud_copy, panel_copy, right_title, self.frame_idx, elapsed_s, row))
        except queue.Full:
            self.dropped_frames += 1

    def _write_fix_md_summary(self, total_s: float):
        if os.path.exists(self.fix_md_path):
            return
        lines = [
            f"# Final 飛行實驗記錄與除錯報告 (`{os.path.basename(self.exp_dir)}`)",
            "",
            f"- **建立時間**：`{self.created_at}`",
            f"- **實驗名稱**：`{self.exp_name}`",
            f"- **總影格數**：`{self.frame_idx}` 幀（掉幀：`{self.dropped_frames}`，時長：`{total_s:.1f}s`）",
            f"- **牆面路線 (Stage 2)**：`{self._last_wall_route or '未鎖定'}`",
            f"- **降落娃娃 (Stage 4)**：`{self._last_s4_doll or '未鎖定'}`",
            f"- **錄影檔**：`{os.path.basename(self.video_path)}`",
            f"- **遙測檔**：`{os.path.basename(self.csv_path)}`",
            f"- **終端日誌**：`{os.path.basename(self.log_path)}`",
            "",
            "---",
            "",
            "## 一、自動記錄之狀態切換時間軸",
            "",
            "| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |",
            "|---|---|---|---|---|",
        ]
        for fidx, ts, mode, st, status in self._state_transitions:
            safe_status = str(status).replace("|", "/")
            lines.append(f"| `F:{fidx}` | `{ts:.2f}s` | `{mode}` | `{st}` | {safe_status} |")
        lines += ["", "### 手動操作", "", "| 幀號 | 按鍵 | 動作 | 當時狀態 |", "|---|---|---|---|"]
        lines += [f"| `F:{f}` | `{k}` | {n} | `{st}` |" for f, k, n, st in self.manual_events] or ["| - | - | 無 | - |"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 二、問題現象與影格證據（賽後除錯填寫）",
                "",
                "- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）",
                "- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）",
                "- [ ] Stage 3（後退飛越桌子、Marker 2 離牆 400cm 測距與人臉確認）",
                "- [ ] Stage 4（右轉 90°、對齊 Marker 3、ToF 53cm 鑽板下、辨識娃娃、雙 Marker 4 選擇與桌中降落）",
                "",
                "## 三、修正方案（下一版調整項）",
                "",
                "- （待依本次錄影與 CSV 分析後填入）",
                "",
            ]
        )
        with open(self.fix_md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def close(self):
        if self._closed:
            return
        self._closed = True
        total_s = time.time() - self.start_time
        try:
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
        try:
            self._write_fix_md_summary(total_s)
        except Exception as e:
            print(f"[REC][WARN] 產生 fix.md 失敗: {e}")

        print("=" * 78)
        print(f"[REC] 實驗記錄完成！共 {self.frame_idx} 幀 (掉幀: {self.dropped_frames}, 時長: {total_s:.1f}s)")
        print(f"[REC] 資料夾: {self.exp_dir}")
        print(f"[REC] 影片檔: {self.video_path}")
        print(f"[REC] 遙測檔: {self.csv_path}")
        if self._log_file is not None:
            print(f"[REC] 終端機: {self.log_path}")
        print(f"[REC] 除錯檔: {self.fix_md_path}")
        print("=" * 78)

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
