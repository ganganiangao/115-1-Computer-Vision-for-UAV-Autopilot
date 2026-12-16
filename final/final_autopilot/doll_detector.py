"""非同步 CPU 版 Lab9 YOLOv7 娃娃偵測模組（卡比獸 Snorlax / 薑餅人 gingerbread man）。

設計要點：
- 使用 lab9/runs/train/yolov7-lab09/weights/best.pt
- 專為無 CUDA 筆電設計：在背景執行緒以 CPU 推論，主飛控迴圈完全不阻塞 (維持 30~35Hz)
- 只在需要看娃娃的階段 (Stage 1 Marker 1 / Stage 4 過板子後) 呼叫 submit()，追線時 0% CPU 負擔
- 沿用 lab9_video.py 的 BGR -> RGB 前處理（訓練時為 RGB），並相容 PyTorch >= 2.6 weights_only 變更
"""

from dataclasses import dataclass
import importlib
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config as cfg
except ImportError:
    import config as cfg


@dataclass
class DollDetection:
    kind: str                          # "snorlax" or "gingerbread"
    raw_name: str                      # 模型原始類別名 ("Snorlax" / "gingerbread man")
    conf: float
    xyxy: Tuple[int, int, int, int]    # (x1, y1, x2, y2)


def normalize_doll_kind(raw_name: str) -> Optional[str]:
    low = raw_name.strip().lower()
    if "snorlax" in low or "卡比" in low:
        return "snorlax"
    if "ginger" in low or "薑餅" in low:
        return "gingerbread"
    return None


class AsyncDollDetector:
    """背景執行緒執行 YOLOv7 CPU 推論，並提供投票鎖定機制避免單幀誤判。"""

    def __init__(
        self,
        weights_path: str = cfg.YOLO_WEIGHTS,
        yolo_repo_dir: str = cfg.YOLO_REPO_DIR,
        img_size: int = cfg.YOLO_IMG_SIZE,
        conf_thres: float = cfg.YOLO_CONF_THRES,
        iou_thres: float = cfg.YOLO_IOU_THRES,
        enabled: bool = True,
    ):
        self.weights_path = weights_path
        self.yolo_repo_dir = yolo_repo_dir
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.available = False
        self.load_error: Optional[str] = None
        self.device = "cpu"
        self.model: Any = None
        self.names: List[str] = []
        self._letterbox: Any = None
        self._nms: Any = None
        self._scale_coords: Any = None
        self._torch: Any = None

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending_frame: Optional[np.ndarray] = None
        self._latest_dets: List[DollDetection] = []
        self._latest_ts: float = 0.0
        self._last_infer_ms: float = 0.0
        self._votes: Dict[str, int] = {"snorlax": 0, "gingerbread": 0}
        self._last_vote_ts: float = 0.0

        self._thread: Optional[threading.Thread] = None

        if enabled:
            self._load_model()
            if self.available:
                self._thread = threading.Thread(target=self._worker_loop, daemon=True)
                self._thread.start()

    def _load_model(self) -> None:
        if not os.path.exists(self.weights_path):
            self.load_error = f"找不到 YOLOv7 權重檔: {self.weights_path}"
            print(f"[YOLO][WARN] {self.load_error}")
            return
        if not os.path.isdir(self.yolo_repo_dir):
            self.load_error = f"找不到 lab9 目錄: {self.yolo_repo_dir}"
            print(f"[YOLO][WARN] {self.load_error}")
            return

        if self.yolo_repo_dir not in sys.path:
            sys.path.insert(0, self.yolo_repo_dir)

        try:
            torch = importlib.import_module("torch")
            datasets_mod = importlib.import_module("utils.datasets")
            general_mod = importlib.import_module("utils.general")
            # 確保 models.* 模組在反序列化 best.pt 前可被匯入
            importlib.import_module("models.experimental")
            importlib.import_module("models.yolo")
            letterbox = getattr(datasets_mod, "letterbox")
            non_max_suppression = getattr(general_mod, "non_max_suppression")
            scale_coords = getattr(general_mod, "scale_coords")
        except Exception as e:
            self.load_error = f"缺少 YOLOv7 套件或匯入失敗: {e}"
            print(f"[YOLO][ERROR] {self.load_error}")
            print("[YOLO][HINT] 請先執行 python final_autopilot/check_env.py 檢查 uav 環境缺少的 CPU 套件。")
            return

        # utils.general 匯入時會執行 cv2.setNumThreads(0)，這裡還原 OpenCV 預設多執行緒
        try:
            cv2.setNumThreads(-1)
        except Exception:
            pass

        try:
            torch.set_num_threads(min(cfg.YOLO_CPU_THREADS, os.cpu_count() or 4))
            self.device = "cpu"
            # 相容 PyTorch 2.6+ 預設 weights_only=True
            try:
                ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
            except TypeError:
                ckpt = torch.load(self.weights_path, map_location=self.device)

            raw_model = ckpt["ema" if ckpt.get("ema") else "model"]
            model = raw_model.float().fuse().eval()
            for m in model.modules():
                cls_name = type(m).__name__
                if cls_name in ("Hardswish", "LeakyReLU", "ReLU", "ReLU6", "SiLU"):
                    m.inplace = True
                elif cls_name == "Upsample":
                    m.recompute_scale_factor = None
                elif cls_name == "Conv":
                    m._non_persistent_buffers_set = set()

            self._torch = torch
            self.model = model
            self.names = list(model.module.names if hasattr(model, "module") else model.names)
            self._letterbox = letterbox
            self._nms = non_max_suppression
            self._scale_coords = scale_coords

            # 暖機推論一次，避免實飛首次辨識卡頓
            dummy = torch.zeros((1, 3, self.img_size, self.img_size), dtype=torch.float32)
            t0 = time.time()
            with torch.no_grad():
                _ = self.model(dummy)
            warmup_ms = (time.time() - t0) * 1000.0
            self.available = True
            print(
                f"[YOLO] Loaded {os.path.basename(self.weights_path)} on CPU | "
                f"classes={self.names} | img={self.img_size} | warmup={warmup_ms:.0f}ms"
            )
        except Exception as e:
            self.load_error = f"載入 best.pt 失敗: {e}"
            print(f"[YOLO][ERROR] {self.load_error}")

    def reset_votes(self) -> None:
        with self._lock:
            self._votes = {"snorlax": 0, "gingerbread": 0}
            self._latest_dets = []
            self._latest_ts = 0.0
            self._last_vote_ts = 0.0

    def submit(self, bgr_frame: np.ndarray) -> None:
        """非阻塞送入最新一幀 BGR 影像；若推論忙碌則覆蓋待推論幀，永遠推論最新畫面。"""
        if not self.available or self._stop:
            return
        with self._lock:
            self._pending_frame = bgr_frame.copy()
        self._event.set()

    def _infer_one(self, frame_bgr: np.ndarray) -> Tuple[List[DollDetection], float]:
        if (
            self._torch is None
            or self.model is None
            or self._letterbox is None
            or self._nms is None
            or self._scale_coords is None
        ):
            return [], 0.0
        t0 = time.time()
        img = self._letterbox(frame_bgr, (self.img_size, self.img_size), stride=64, auto=True)[0]
        # 訓練時使用 RGB（同 lab9_video.py）
        img = np.ascontiguousarray(img[:, :, ::-1])
        tensor = (
            self._torch.from_numpy(img)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div(255.0)
            .unsqueeze(0)
        )
        with self._torch.no_grad():
            pred = self.model(tensor)[0]
        det_list = self._nms(pred, self.conf_thres, self.iou_thres)
        det = det_list[0] if det_list else None

        results: List[DollDetection] = []
        if det is not None and len(det):
            det[:, :4] = self._scale_coords(tensor.shape[2:], det[:, :4], frame_bgr.shape).round()
            for row in det.cpu().numpy():
                x1, y1, x2, y2, conf, cls_idx = row
                idx = int(cls_idx)
                raw_name = self.names[idx] if 0 <= idx < len(self.names) else str(idx)
                kind = normalize_doll_kind(raw_name)
                if kind is None:
                    continue
                results.append(
                    DollDetection(
                        kind=kind,
                        raw_name=raw_name,
                        conf=float(conf),
                        xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    )
                )
        results.sort(key=lambda d: d.conf, reverse=True)
        infer_ms = (time.time() - t0) * 1000.0
        return results, infer_ms

    def _worker_loop(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.2)
            self._event.clear()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            try:
                dets, infer_ms = self._infer_one(frame)
                now = time.time()
                with self._lock:
                    self._latest_dets = dets
                    self._latest_ts = now
                    self._last_infer_ms = infer_ms
                    if dets:
                        top = dets[0]
                        self._votes[top.kind] = self._votes.get(top.kind, 0) + 1
                        other = "gingerbread" if top.kind == "snorlax" else "snorlax"
                        self._votes[other] = max(0, self._votes.get(other, 0) - 1)
                        self._last_vote_ts = now
            except Exception as e:
                print(f"[YOLO][WARN] 推論異常: {e}")

    def get_state(self) -> Tuple[List[DollDetection], Dict[str, int], Optional[str], float]:
        """回傳 (最新偵測框, 票數字典, 是否已達鎖定門檻的類別, 最近推論耗時 ms)。"""
        now = time.time()
        with self._lock:
            fresh = (now - self._latest_ts) <= cfg.DOLL_STALE_SEC
            dets = list(self._latest_dets) if fresh else []
            votes = dict(self._votes)
            infer_ms = self._last_infer_ms

        winner = None
        for k, cnt in votes.items():
            if cnt >= cfg.DOLL_CONFIRM_HITS:
                winner = k
                break
        return dets, votes, winner, infer_ms

    def close(self) -> None:
        self._stop = True
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    @staticmethod
    def draw(frame: np.ndarray, detections: List[DollDetection]) -> None:
        color_map = {
            "snorlax": (255, 160, 0),      # 藍青色系
            "gingerbread": (0, 140, 255),  # 橘色系
        }
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            color = color_map.get(det.kind, (255, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det.raw_name} {det.conf:.2f}"
            org = (x1, max(22, y1 - 8))
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
