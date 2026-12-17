"""每次執行的紀錄：results/YYYY-MM-DD-HHMM_<名稱>/

    flight.log      終端機的所有輸出，每行加上飛行時間
    telemetry.csv   每一幀一列
    record.mp4      左：無人機原始畫面   右：處理後畫面   下：飛行資訊
    frames/         狀態切換、偵測到目標、發生異常時的完整解析度影格
"""
import csv
import os
import queue
import re
import sys
import threading
import time

import cv2
import numpy as np

import config as cfg

FIELDS = ["t", "frame", "mode", "state", "state_t", "fps", "marker_ids", "target_id", "lat", "fwd", "above",
          "marker_yaw", "face", "face_conf", "face_dist", "doll", "doll_conf", "doll_votes", "err_x", "err_y",
          "lr", "fb", "ud", "yaw", "busy", "z", "h", "tof", "over_obstacle", "imu_yaw", "heading", "pitch", "roll",
          "vgx", "vgy", "vgz", "baro", "bat", "wall_est", "leg", "route", "side", "thresh", "status"]

VIDEO_FPS = 15
PANEL = (640, 480)
INFO_H = 96


class _Tee:
    """把 print 同時寫進 flight.log。"""

    def __init__(self, stream, rec):
        self.stream, self.rec, self.buf = stream, rec, ""

    def write(self, s):
        self.stream.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.rec.write_log(line)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


class Recorder:
    def __init__(self, name, clock, root=cfg.RESULTS_DIR):
        stamp = time.strftime("%Y-%m-%d-%H%M")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "flight"   # OpenCV 在 Windows 不支援中文路徑
        base = os.path.join(root, f"{stamp}_{safe}")
        path, i = base, 2
        while True:
            try:
                os.makedirs(path)               # 同一分鐘內重複執行時自動加編號，不覆蓋舊紀錄
                break
            except FileExistsError:
                path, i = f"{base}_{i}", i + 1
        self.dir = path
        os.makedirs(os.path.join(path, "frames"))
        self.clock, self.t0 = clock, clock()
        self._log = open(os.path.join(path, "flight.log"), "w", encoding="utf-8")
        self._log_lock = threading.Lock()
        self._csv_file = open(os.path.join(path, "telemetry.csv"), "w", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._csv_file, FIELDS, extrasaction="ignore", restval="")
        self._csv.writeheader()
        self._stdout, self._stderr = sys.stdout, sys.stderr
        for s in (sys.stdout, sys.stderr):
            if hasattr(s, "reconfigure"):
                s.reconfigure(errors="replace")         # Windows 終端機的編碼印不出某些字
        sys.stdout, sys.stderr = _Tee(sys.stdout, self), _Tee(sys.stderr, self)
        size = (PANEL[0] * 2, PANEL[1] + INFO_H)
        self._video = cv2.VideoWriter(os.path.join(path, "record.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                      VIDEO_FPS, size)
        if not self._video.isOpened():
            print("[REC] 警告：無法建立 record.mp4，只會保留 csv、log 與 frames")
        self._written, self.dropped, self.saved, self._last_save = 0, 0, 0, {}
        self._q = queue.Queue(maxsize=60)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[REC] 紀錄資料夾: {path}")

    def t(self):
        return self.clock() - self.t0

    def write_log(self, line):
        with self._log_lock:
            if not self._log.closed:
                self._log.write(f"[{self.t():7.2f}] {line}\n")
                self._log.flush()

    def add(self, row, raw, view, info):
        """view 為右側處理後畫面；info 為下方文字 [(字串, 顏色), ...]。"""
        self._csv.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in row.items()})
        # 影片以實際時間取樣，播放速度才會和飛行一致
        due = int(self.t() * VIDEO_FPS) + 1 - self._written
        if due > 0:
            try:
                self._q.put_nowait(("video", (raw, view, info, due)))
                self._written += due
            except queue.Full:
                self.dropped += 1

    def snapshot(self, tag, raw, view, info, min_gap=0.0):
        """另存關鍵影格。min_gap 避免同一種事件狂存。"""
        now = self.t()
        if now - self._last_save.get(tag, -1e9) < min_gap or self.saved >= 400:
            return
        self._last_save[tag] = now
        self.saved += 1
        name = f"{now:07.2f}_{re.sub(r'[^A-Za-z0-9_-]+', '_', tag)}.jpg"
        try:
            self._q.put_nowait(("jpg", (raw, view, info, os.path.join(self.dir, "frames", name))))
        except queue.Full:
            self.dropped += 1

    @staticmethod
    def compose(raw, view, info, panel):
        w, h = panel
        img = np.zeros((h + INFO_H, w * 2, 3), np.uint8)
        img[:h, :w] = cv2.resize(raw, panel, interpolation=cv2.INTER_AREA)
        img[:h, w:] = cv2.resize(view, panel, interpolation=cv2.INTER_AREA)
        for i, (text, color) in enumerate(info[:4]):
            cv2.putText(img, text, (8, h + 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        return img

    def _loop(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, data = item
            try:
                if kind == "video":
                    raw, view, info, n = data
                    if self._video.isOpened():
                        img = self.compose(raw, view, info, PANEL)
                        for _ in range(min(n, VIDEO_FPS * 5)):
                            self._video.write(img)
                else:
                    raw, view, info, path = data
                    ok, buf = cv2.imencode(".jpg", self.compose(raw, view, info, (960, 720)),
                                           [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if ok:
                        buf.tofile(path)
            except Exception as e:                  # 紀錄失敗不能影響飛行
                self.write_log(f"[REC] 寫入失敗: {e}")

    def close(self):
        print(f"[REC] 結束，關鍵影格 {self.saved} 張，來不及寫入 {self.dropped} 筆: {self.dir}")
        self._q.put(None)
        self._thread.join(timeout=30)
        self._video.release()
        self._csv_file.close()
        sys.stdout, sys.stderr = self._stdout, self._stderr
        with self._log_lock:
            self._log.close()
