"""非同步跳幀版 Lab9 YOLOv7 娃娃偵測模組（整合新版 lab9/lab9_video.py）。

整合自新版 lab9/lab9_video.py 之重點：
- 使用 lab9/runs/train/yolov7-lab09/weights/best.pt（類別 0=Snorlax, 1=gingerbread man）
- 支援 Snorlax 與 gingerbread man 分類獨立信心門檻（conf_snorlax / conf_ginger）
- 使用 non_max_suppression_kpt + iou_thres=0.65，先以 min(cls_conf) 跑 NMS 再依類別門檻過濾
- 沿用 BGR -> RGB 前處理與 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1（相容 PyTorch 2.6+）
- 自動偵測裝置（有 CUDA 用 FP16、無 CUDA 用 CPU FP32）

效能節流設計（針對 ~11 FPS 推論速度）：
- 絕不每個 frame 都推論！submit() 內建跳幀計數 (every_n_frames) + 最小時間間隔 (min_interval_s) + 忙碌略過 (_busy)
- 推論在獨立背景執行緒進行，未輪到推論的影格 0 拷貝、0 阻塞，主飛控迴圈穩定維持 25~35 Hz
- 只在需要看娃娃的階段（Stage 1 Marker 1 / Stage 4 過板後）呼叫 submit()，牆面追線階段 0% CPU 負擔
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
    """背景執行緒跳幀執行新版 Lab9 YOLOv7 推論，並以投票鎖定機制避免單幀誤判。"""

    def __init__(
        self,
        weights_path: str = cfg.YOLO_WEIGHTS,
        yolo_repo_dir: str = cfg.YOLO_REPO_DIR,
        img_size: int = cfg.YOLO_IMG_SIZE,
        conf_thres: float = cfg.YOLO_CONF_THRES,
        conf_snorlax: Optional[float] = cfg.YOLO_CONF_SNORLAX,
        conf_ginger: Optional[float] = cfg.YOLO_CONF_GINGER,
        iou_thres: float = cfg.YOLO_IOU_THRES,
        every_n_frames: int = cfg.YOLO_EVERY_N_FRAMES,
        min_interval_s: float = cfg.YOLO_MIN_INTERVAL_S,
        enabled: bool = True,
    ):
        self.weights_path = weights_path
        self.yolo_repo_dir = yolo_repo_dir
        self.img_size = int(img_size)
        self.conf_thres = float(conf_thres)
        self.conf_snorlax = float(conf_snorlax) if conf_snorlax is not None else self.conf_thres
        self.conf_ginger = float(conf_ginger) if conf_ginger is not None else self.conf_thres
        self.iou_thres = float(iou_thres)
        self.every_n_frames = max(1, int(every_n_frames))
        self.min_interval_s = max(0.0, float(min_interval_s))

        self.available = False
        self.load_error: Optional[str] = None
        self.device = "cpu"
        self.use_half = False
        self.model: Any = None
        self.names: List[str] = []
        self.cls_conf: List[float] = [self.conf_snorlax, self.conf_ginger]
        self._letterbox: Any = None
        self._nms_kpt: Any = None
        self._scale_coords: Any = None
        self._torch: Any = None

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._busy = False
        self._submit_counter = 0
        self._last_submit_ts: float = 0.0
        self._generation: int = 0
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_close_up: bool = False
        self._pending_generation: int = 0
        self._latest_dets: List[DollDetection] = []
        self._latest_ts: float = 0.0
        self._last_infer_ms: float = 0.0
        self._infer_count: int = 0
        self._votes: Dict[str, int] = {"snorlax": 0, "gingerbread": 0}
        self._last_vote_ts: float = 0.0

        self._thread: Optional[threading.Thread] = None

        if enabled:
            self._load_model()
            if self.available:
                self._thread = threading.Thread(target=self._worker_loop, daemon=True)
                self._thread.start()

    def _build_class_thresholds(self) -> List[float]:
        """依模型類別名稱對應各類門檻（0=Snorlax, 1=gingerbread man，同新版 lab9_video.py）。"""
        if not self.names:
            return [self.conf_snorlax, self.conf_ginger]
        thrs: List[float] = []
        for name in self.names:
            kind = normalize_doll_kind(name)
            if kind == "snorlax":
                thrs.append(self.conf_snorlax)
            elif kind == "gingerbread":
                thrs.append(self.conf_ginger)
            else:
                thrs.append(self.conf_thres)
        return thrs

    def _load_model(self) -> None:
        if not os.path.exists(self.weights_path):
            self.load_error = f"找不到 YOLOv7 權重檔: {self.weights_path}"
            print(f"[YOLO][WARN] {self.load_error}")
            return
        if not os.path.isdir(self.yolo_repo_dir):
            self.load_error = f"找不到 lab9 目錄: {self.yolo_repo_dir}"
            print(f"[YOLO][WARN] {self.load_error}")
            return

        # 對齊新版 lab9/environment.yml：避免 PyTorch 2.6+ weights_only=True 擋掉 YOLOv7 checkpoint
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        if self.yolo_repo_dir not in sys.path:
            sys.path.insert(0, self.yolo_repo_dir)

        try:
            torch = importlib.import_module("torch")
            datasets_mod = importlib.import_module("utils.datasets")
            general_mod = importlib.import_module("utils.general")
            exp_mod = importlib.import_module("models.experimental")
            importlib.import_module("models.yolo")
            letterbox = getattr(datasets_mod, "letterbox")
            nms_kpt = getattr(general_mod, "non_max_suppression_kpt", None) or getattr(
                general_mod, "non_max_suppression"
            )
            scale_coords = getattr(general_mod, "scale_coords")
            attempt_load = getattr(exp_mod, "attempt_load")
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
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.use_half = self.device == "cuda"
            if self.device == "cpu":
                torch.set_num_threads(min(cfg.YOLO_CPU_THREADS, os.cpu_count() or 4))

            # 優先沿用新版 lab9_video.py 的 attempt_load；若遇 weights_only 相容問題則自動 fallback
            try:
                model = attempt_load(self.weights_path, map_location=self.device)
            except Exception:
                ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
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

            model = model.half().to(self.device) if self.use_half else model.float().to(self.device)
            model.eval()

            self._torch = torch
            self.model = model
            self.names = list(model.module.names if hasattr(model, "module") else model.names)
            self.cls_conf = self._build_class_thresholds()
            self._letterbox = letterbox
            self._nms_kpt = nms_kpt
            self._scale_coords = scale_coords

            # 暖機推論一次，避免實飛首次辨識卡頓
            dummy = torch.zeros((1, 3, self.img_size, self.img_size), device=self.device)
            dummy = dummy.half() if self.use_half else dummy.float()
            t0 = time.time()
            with torch.no_grad():
                _ = self.model(dummy)
            warmup_ms = (time.time() - t0) * 1000.0
            self.available = True
            print(
                f"[YOLO] Loaded {os.path.basename(self.weights_path)} on {self.device.upper()} | "
                f"classes={self.names} | cls_conf={self.cls_conf} | iou={self.iou_thres} | "
                f"img={self.img_size} | every={self.every_n_frames}f/{self.min_interval_s:.2f}s | "
                f"warmup={warmup_ms:.0f}ms"
            )
        except Exception as e:
            self.load_error = f"載入 best.pt 失敗: {e}"
            print(f"[YOLO][ERROR] {self.load_error}")

    def reset_votes(self) -> None:
        with self._lock:
            self._generation += 1
            self._pending_frame = None
            self._pending_close_up = False
            self._votes = {"snorlax": 0, "gingerbread": 0}
            self._latest_dets = []
            self._latest_ts = 0.0
            self._last_vote_ts = 0.0
            self._submit_counter = 0

    def submit(
        self,
        bgr_frame: np.ndarray,
        force: bool = False,
        close_up: bool = False,
        fast: bool = False,
    ) -> bool:
        """跳幀節流送入最新 BGR 影像：
        - 未達 every_n_frames、未達 min_interval_s、或背景執行緒正在推論中時直接略過（0 拷貝、0 阻塞）。
        - close_up=True（Stage 4 穿板/椅前近距）：放寬大框比例上限，保留近拍清晰娃娃框。
        - fast=True（S4_UNDER_BOARD 過板期間無 ArUco/追線負擔）：使用較高取樣頻率把握中距視窗。
        回傳 True 代表本幀已排入推論，False 代表略過。
        """
        if not self.available or self._stop:
            return False

        every_n = min(self.every_n_frames, cfg.YOLO_S4_FAST_EVERY_N) if fast else self.every_n_frames
        min_interval = min(self.min_interval_s, cfg.YOLO_S4_FAST_INTERVAL_S) if fast else self.min_interval_s

        now = time.time()
        with self._lock:
            self._submit_counter += 1
            if not force:
                due_frame = (self._submit_counter == 1) or (self._submit_counter % every_n == 0)
                due_time = (now - self._last_submit_ts) >= min_interval
                if self._busy or not (due_frame and due_time):
                    return False
            self._pending_frame = bgr_frame.copy()
            self._pending_close_up = bool(close_up)
            self._pending_generation = self._generation
            self._last_submit_ts = now
        self._event.set()
        return True

    def infer_sync(self, frame_bgr: np.ndarray, close_up: bool = False) -> Tuple[List[DollDetection], float]:
        """同步單張推論（供離線測試 / check_env 使用）。"""
        return self._infer_one(frame_bgr, close_up=close_up)

    def _infer_one(self, frame_bgr: np.ndarray, close_up: bool = False) -> Tuple[List[DollDetection], float]:
        if (
            self._torch is None
            or self.model is None
            or self._letterbox is None
            or self._nms_kpt is None
            or self._scale_coords is None
        ):
            return [], 0.0

        t0 = time.time()
        img = self._letterbox(frame_bgr, (self.img_size, self.img_size), stride=64, auto=True)[0]
        # 訓練時使用 RGB（同新版 lab9_video.py）
        img = np.ascontiguousarray(img[:, :, ::-1])
        tensor = (
            self._torch.from_numpy(img)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.device)
            .float()
            .div(255.0)
            .unsqueeze(0)
        )
        if self.use_half:
            tensor = tensor.half()

        with self._torch.no_grad():
            pred = self.model(tensor)[0]

        # 對齊新版 lab9_video.py：先以最低分類門檻跑 NMS，再依各類別獨立門檻過濾
        min_conf = min(self.cls_conf) if self.cls_conf else self.conf_thres
        det_list = self._nms_kpt(pred, min_conf, self.iou_thres)
        det = det_list[0] if det_list else None

        if det is not None and len(det):
            thr_vec = self._torch.tensor(self.cls_conf, device=det.device, dtype=det.dtype)
            cls_indices = det[:, 5].long().clamp(0, len(self.cls_conf) - 1)
            det = det[det[:, 4] >= thr_vec[cls_indices]]

        results: List[DollDetection] = []
        fh, fw = frame_bgr.shape[:2]
        frame_area = float(max(1, fh * fw))
        if det is not None and len(det):
            det[:, :4] = self._scale_coords(tensor.shape[2:], det[:, :4], frame_bgr.shape).round()
            for row in det.cpu().numpy():
                x1, y1, x2, y2, conf, cls_idx = row[:6]
                idx = int(cls_idx)
                raw_name = self.names[idx] if 0 <= idx < len(self.names) else str(idx)
                kind = normalize_doll_kind(raw_name)
                if kind is None:
                    continue
                bx1 = max(0, min(fw, int(x1)))
                by1 = max(0, min(fh, int(y1)))
                bx2 = max(0, min(fw, int(x2)))
                by2 = max(0, min(fh, int(y2)))
                bw, bh = bx2 - bx1, by2 - by1
                if bw <= 0 or bh <= 0:
                    continue
                area_ratio = (bw * bh) / frame_area
                w_ratio = bw / float(fw)
                h_ratio = bh / float(fh)
                # Stage 1 維持嚴格上限剔除木牆全畫面誤報；Stage 4 近距 (close_up=True) 放寬以保留椅前近拍真娃娃
                max_area = cfg.YOLO_S4_MAX_BOX_AREA_RATIO if close_up else cfg.YOLO_MAX_BOX_AREA_RATIO
                max_w = cfg.YOLO_S4_MAX_BOX_W_RATIO if close_up else cfg.YOLO_MAX_BOX_W_RATIO
                max_h = cfg.YOLO_S4_MAX_BOX_H_RATIO if close_up else cfg.YOLO_MAX_BOX_H_RATIO
                if (
                    area_ratio > max_area
                    or w_ratio > max_w
                    or h_ratio > max_h
                    or area_ratio < cfg.YOLO_MIN_BOX_AREA_RATIO
                ):
                    continue
                results.append(
                    DollDetection(
                        kind=kind,
                        raw_name=raw_name,
                        conf=float(conf),
                        xyxy=(bx1, by1, bx2, by2),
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
                close_up = self._pending_close_up
                gen = self._pending_generation
                self._pending_frame = None
                if frame is not None:
                    self._busy = True
            if frame is None:
                continue
            try:
                dets, infer_ms = self._infer_one(frame, close_up=close_up)
                now = time.time()
                with self._lock:
                    if gen == self._generation:
                        self._latest_dets = dets
                        self._latest_ts = now
                        self._last_infer_ms = infer_ms
                        self._infer_count += 1
                        if dets:
                            top = dets[0]
                            self._votes[top.kind] = self._votes.get(top.kind, 0) + 1
                            other = "gingerbread" if top.kind == "snorlax" else "snorlax"
                            self._votes[other] = max(0, self._votes.get(other, 0) - 1)
                            self._last_vote_ts = now
            except Exception as e:
                print(f"[YOLO][WARN] 推論異常: {e}")
            finally:
                with self._lock:
                    self._busy = False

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
